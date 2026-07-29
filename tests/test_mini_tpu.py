"""Correctness and accounting tests.

Two classes of assertion here, and the second is the interesting one:

* **numerics** -- the array computes the same thing numpy does.
* **accounting** -- the array performs *exactly* ``M*K*N`` MACs, no more and
  no fewer.  A schedule bug that double-feeds an operand or lets an unloaded
  PE multiply against an implicit zero still produces the right answer for
  well-behaved inputs; it just quietly reports fake utilization.  Checking the
  MAC count is what catches that.
"""

from __future__ import annotations

import numpy as np
import pytest

from mini_tpu import (
    BF16, FP32, INT8, Dataflow, HostController, MemoryConfig, PEConfig,
    SystolicArray, TPUConfig,
)
from mini_tpu.dataflow import run_is_tile, run_os_tile, run_ws_tile
from mini_tpu.datatypes import bf16_round
from mini_tpu.memory import Scratchpad
from mini_tpu.metrics import aggregate
from mini_tpu.workloads import attention_head, conv2d, gemm, mlp

ALL_DATAFLOWS = list(Dataflow)


def rng(seed=0):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# single tiles
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("R,C,K", [(4, 4, 4), (8, 8, 3), (4, 6, 9), (3, 2, 1),
                                   (1, 1, 5), (5, 5, 5)])
def test_os_tile(R, C, K):
    arr = SystolicArray(R, C, FP32, Dataflow.OUTPUT_STATIONARY)
    A = rng().standard_normal((R, K)).astype(np.float32)
    B = rng(1).standard_normal((K, C)).astype(np.float32)
    res = run_os_tile(arr, A, B)
    assert np.allclose(res.values, A @ B, atol=1e-4)
    assert arr.totals()["mac_ops"] == R * K * C


@pytest.mark.parametrize("R,C,M", [(4, 4, 4), (8, 8, 5), (4, 6, 9), (2, 3, 1)])
def test_ws_tile(R, C, M):
    arr = SystolicArray(R, C, FP32, Dataflow.WEIGHT_STATIONARY)
    S = rng().standard_normal((M, R)).astype(np.float32)
    W = rng(1).standard_normal((R, C)).astype(np.float32)
    res = run_ws_tile(arr, S, W)
    assert np.allclose(res.values, S @ W, atol=1e-4)
    assert arr.totals()["mac_ops"] == M * R * C
    assert res.load_cycles == R


def test_ws_tile_smaller_than_array():
    """A K-slice shorter than the array must still walk psums to the edge."""
    arr = SystolicArray(8, 8, FP32, Dataflow.WEIGHT_STATIONARY)
    S = rng().standard_normal((6, 3)).astype(np.float32)
    W = rng(1).standard_normal((3, 5)).astype(np.float32)
    res = run_ws_tile(arr, S, W)
    assert np.allclose(res.values, S @ W, atol=1e-4)
    # PEs outside the loaded tile must not fake MACs against a zero weight.
    assert arr.totals()["mac_ops"] == 6 * 3 * 5


def test_ws_psum_seed_chains_in_array():
    """Seeding the north psum port accumulates K-tiles without host adds."""
    arr = SystolicArray(4, 4, FP32, Dataflow.WEIGHT_STATIONARY)
    S = rng().standard_normal((6, 4)).astype(np.float32)
    W = rng(1).standard_normal((4, 4)).astype(np.float32)
    seed = rng(2).standard_normal((6, 4)).astype(np.float32)
    res = run_ws_tile(arr, S, W, psum_seed=seed)
    assert np.allclose(res.values, S @ W + seed, atol=1e-4)


@pytest.mark.parametrize("M,K,N", [(4, 4, 4), (3, 5, 6), (1, 4, 8)])
def test_is_tile(M, K, N):
    arr = SystolicArray(8, 8, FP32, Dataflow.INPUT_STATIONARY)
    A = rng().standard_normal((M, K)).astype(np.float32)
    B = rng(1).standard_normal((K, N)).astype(np.float32)
    res = run_is_tile(arr, A, B)
    assert np.allclose(res.values, A @ B, atol=1e-4)
    assert arr.totals()["mac_ops"] == M * K * N


def test_os_accumulates_across_k_tiles_in_place():
    arr = SystolicArray(4, 4, FP32, Dataflow.OUTPUT_STATIONARY)
    A = rng().standard_normal((4, 8)).astype(np.float32)
    B = rng(1).standard_normal((8, 4)).astype(np.float32)
    run_os_tile(arr, A[:, :4], B[:4], drain=False)
    res = run_os_tile(arr, A[:, 4:], B[4:], accumulate=True)
    assert np.allclose(res.values, A @ B, atol=1e-4)


def test_drain_costs_cycles_and_clears_the_array():
    arr = SystolicArray(4, 4, FP32, Dataflow.OUTPUT_STATIONARY)
    A = rng().standard_normal((4, 4)).astype(np.float32)
    B = rng(1).standard_normal((4, 4)).astype(np.float32)
    res = run_os_tile(arr, A, B, drain=True)
    assert res.drain_cycles == 4
    assert np.allclose(arr.read_psums(), 0.0)   # shifted out, not copied


def test_narrow_tile_does_not_leak_into_the_next_load():
    """Regression: a tile narrower than the array leaves activations still
    crossing the unused right-hand columns when its stream ends.  If the next
    weight load does not squash them, they MAC against the new weights --
    corrupting results and inflating utilization with work nobody asked for."""
    arr = SystolicArray(4, 16, FP32, Dataflow.WEIGHT_STATIONARY)
    narrow = rng().standard_normal((4, 4)).astype(np.float32)
    wide = rng(1).standard_normal((4, 16)).astype(np.float32)
    stream = rng(2).standard_normal((9, 4)).astype(np.float32)

    run_ws_tile(arr, stream, narrow)
    before = arr.totals()["mac_ops"]
    res = run_ws_tile(arr, stream, wide)

    assert np.allclose(res.values, stream @ wide, atol=1e-4)
    assert arr.totals()["mac_ops"] - before == 9 * 4 * 16


def test_tile_too_big_is_rejected():
    arr = SystolicArray(4, 4, FP32)
    with pytest.raises(ValueError):
        run_os_tile(arr, np.zeros((8, 4)), np.zeros((4, 4)))


# ---------------------------------------------------------------------------
# full matmul through the host
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("df", ALL_DATAFLOWS)
@pytest.mark.parametrize("M,K,N", [(8, 8, 8), (16, 12, 20), (5, 7, 3),
                                   (32, 32, 32), (1, 16, 1), (17, 1, 19)])
def test_host_matmul(df, M, K, N):
    A = rng().standard_normal((M, K))
    B = rng(1).standard_normal((K, N))
    host = HostController(TPUConfig(rows=8, cols=8, dataflow=df))
    C, st = host.matmul(A, B)
    assert np.allclose(C, A @ B, atol=1e-3)
    assert st.mac_ops == M * K * N, "array did more or less work than the GEMM needs"
    assert st.notes == []
    assert 0.0 < st.utilization <= 1.0


@pytest.mark.parametrize("df", ALL_DATAFLOWS)
def test_non_square_array(df):
    A = rng().standard_normal((20, 14))
    B = rng(1).standard_normal((14, 9))
    host = HostController(TPUConfig(rows=4, cols=16, dataflow=df))
    C, st = host.matmul(A, B)
    assert np.allclose(C, A @ B, atol=1e-3)
    assert st.mac_ops == 20 * 14 * 9


@pytest.mark.parametrize("k_tile", [1, 3, 8, 64])
def test_os_k_tiling_is_transparent(k_tile):
    A = rng().standard_normal((12, 16))
    B = rng(1).standard_normal((16, 12))
    host = HostController(TPUConfig(rows=8, cols=8, k_tile=k_tile))
    C, st = host.matmul(A, B)
    assert np.allclose(C, A @ B, atol=1e-3)
    assert st.mac_ops == 12 * 16 * 12


@pytest.mark.parametrize("stream_tile", [1, 5, 32])
def test_ws_stream_tiling_is_transparent(stream_tile):
    A = rng().standard_normal((16, 12))
    B = rng(1).standard_normal((12, 10))
    host = HostController(TPUConfig(rows=8, cols=8, stream_tile=stream_tile,
                                    dataflow=Dataflow.WEIGHT_STATIONARY))
    C, st = host.matmul(A, B)
    assert np.allclose(C, A @ B, atol=1e-3)
    assert st.mac_ops == 16 * 12 * 10


def test_no_drain_matches_drain():
    A = rng().standard_normal((16, 16))
    B = rng(1).standard_normal((16, 16))
    a, sa = HostController(TPUConfig(rows=8, cols=8)).matmul(A, B)
    b, sb = HostController(TPUConfig(rows=8, cols=8,
                                     explicit_drain=False)).matmul(A, B)
    assert np.allclose(a, b)
    assert sb.total_cycles < sa.total_cycles      # peeking is free, and a lie
    assert sb.drain_cycles == 0


def test_dataflows_agree_with_each_other():
    A = rng().standard_normal((24, 20))
    B = rng(1).standard_normal((20, 18))
    outs = []
    for df in ALL_DATAFLOWS:
        C, _ = HostController(TPUConfig(rows=8, cols=8, dataflow=df)).matmul(A, B)
        outs.append(C)
    for other in outs[1:]:
        assert np.allclose(outs[0], other, atol=1e-3)


def test_shape_mismatch_rejected():
    host = HostController(TPUConfig(rows=4, cols=4))
    with pytest.raises(ValueError):
        host.matmul(np.zeros((4, 5)), np.zeros((6, 4)))


# ---------------------------------------------------------------------------
# numeric formats
# ---------------------------------------------------------------------------

def test_bf16_round_keeps_8_mantissa_bits():
    x = np.float32(1.0 + 2 ** -9)          # needs 9 bits, must round away
    assert bf16_round(np.array([x]))[0] == np.float32(1.0)
    exact = np.float32(1.5)                 # representable, must survive
    assert bf16_round(np.array([exact]))[0] == exact


def test_int8_gemm_is_exact_in_the_integer_domain():
    A = rng().integers(-127, 128, (8, 8)).astype(np.int8)
    B = rng(1).integers(-127, 128, (8, 8)).astype(np.int8)
    arr = SystolicArray(8, 8, INT8, Dataflow.OUTPUT_STATIONARY)
    res = run_os_tile(arr, A, B)
    ref = A.astype(np.int64) @ B.astype(np.int64)
    assert np.array_equal(res.values.astype(np.int64), ref)


def test_format_precision_ordering():
    """fp32 should beat bf16 should beat int8 on the same problem."""
    A = rng().standard_normal((16, 16))
    B = rng(1).standard_normal((16, 16))
    errs = {}
    for fmt in (FP32, BF16, INT8):
        _, st = HostController(TPUConfig(rows=8, cols=8, fmt=fmt)).matmul(A, B)
        errs[fmt.name] = st.rel_err
    assert errs["fp32"] < errs["bf16"] < errs["int8"]


# ---------------------------------------------------------------------------
# PE features
# ---------------------------------------------------------------------------

def test_zero_skip_saves_macs_but_not_cycles():
    A = rng().standard_normal((16, 16))
    A[rng(5).random(A.shape) < 0.6] = 0.0
    B = rng(1).standard_normal((16, 16))

    dense, sd = HostController(TPUConfig(rows=8, cols=8)).matmul(A, B)
    sparse, ss = HostController(
        TPUConfig(rows=8, cols=8, pe=PEConfig(zero_skip=True))).matmul(A, B)

    assert np.allclose(dense, sparse, atol=1e-6)
    assert ss.mac_skipped > 0
    assert ss.mac_ops + ss.mac_skipped == sd.mac_ops
    # The lesson: unstructured sparsity buys energy, not time.
    assert ss.total_cycles == sd.total_cycles


def test_double_buffered_weights_hide_the_load():
    A = rng().standard_normal((64, 32))
    B = rng(1).standard_normal((32, 32))
    base = TPUConfig(rows=8, cols=8, dataflow=Dataflow.WEIGHT_STATIONARY)
    _, plain = HostController(base).matmul(A, B)
    _, dbuf = HostController(TPUConfig(
        rows=8, cols=8, dataflow=Dataflow.WEIGHT_STATIONARY,
        pe=PEConfig(double_buffer_weights=True))).matmul(A, B)

    assert dbuf.load_cycles < plain.load_cycles
    assert dbuf.total_cycles < plain.total_cycles
    assert dbuf.mac_ops == plain.mac_ops


def test_mac_latency_above_one_is_refused():
    with pytest.raises(NotImplementedError):
        PEConfig(mac_latency=2)


# ---------------------------------------------------------------------------
# memory model
# ---------------------------------------------------------------------------

def test_scratchpad_lru():
    pad = Scratchpad(100)
    assert pad.fetch("a", 60) == 60
    assert pad.fetch("a", 60) == 0            # hit
    assert pad.fetch("b", 60) == 60           # evicts a
    assert pad.fetch("a", 60) == 60           # a is gone
    assert pad.evictions >= 2
    assert pad.fetch("huge", 1000) == 1000    # bypasses, never resident


def test_lower_bandwidth_means_more_stalls():
    A = rng().standard_normal((32, 32))
    B = rng(1).standard_normal((32, 32))
    prev = None
    for bw in (256.0, 32.0, 8.0, 2.0):
        host = HostController(TPUConfig(
            rows=8, cols=8,
            memory=MemoryConfig(dram_bw_bytes_per_cycle=bw,
                                scratchpad_bytes=8192, enabled=True)))
        C, st = host.matmul(A, B)
        assert np.allclose(C, A @ B, atol=1e-3)
        if prev is not None:
            assert st.stall_cycles > prev.stall_cycles
            assert st.utilization < prev.utilization
        prev = st


def test_prefetch_helps():
    A = rng().standard_normal((32, 32))
    B = rng(1).standard_normal((32, 32))
    outs = []
    for double in (False, True):
        host = HostController(TPUConfig(
            rows=8, cols=8,
            memory=MemoryConfig(dram_bw_bytes_per_cycle=8.0,
                                scratchpad_bytes=8192,
                                double_buffer=double, enabled=True)))
        outs.append(host.matmul(A, B)[1])
    assert outs[1].stall_cycles < outs[0].stall_cycles


def test_bigger_scratchpad_cuts_dram_traffic():
    A = rng().standard_normal((48, 48))
    B = rng(1).standard_normal((48, 48))
    small = HostController(TPUConfig(rows=8, cols=8, memory=MemoryConfig(
        dram_bw_bytes_per_cycle=16.0, scratchpad_bytes=1024,
        enabled=True))).matmul(A, B)[1]
    big = HostController(TPUConfig(rows=8, cols=8, memory=MemoryConfig(
        dram_bw_bytes_per_cycle=16.0, scratchpad_bytes=256 * 1024,
        enabled=True))).matmul(A, B)[1]
    assert big.dram_bytes < small.dram_bytes
    assert big.sram_hits > small.sram_hits


def test_memory_disabled_never_stalls():
    A = rng().standard_normal((16, 16))
    _, st = HostController(TPUConfig(rows=8, cols=8)).matmul(A, A)
    assert st.stall_cycles == 0
    assert st.dram_bytes == 0


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def test_utilization_is_bounded_and_consistent():
    A = rng().standard_normal((32, 32))
    B = rng(1).standard_normal((32, 32))
    _, st = HostController(TPUConfig(rows=8, cols=8)).matmul(A, B)
    assert st.mac_slots == st.total_cycles * 64
    assert st.utilization == st.mac_ops / st.mac_slots
    assert st.macs_per_cycle <= st.peak_macs_per_cycle
    assert sum(st.time_breakdown().values()) == st.total_cycles
    assert "utilization" in st.report()


def test_aggregate_sums_counters():
    A = rng().standard_normal((16, 16))
    host = HostController(TPUConfig(rows=8, cols=8))
    runs = [host.matmul(A, A)[1] for _ in range(3)]
    total = aggregate(runs, label="three runs")
    assert total.total_cycles == sum(r.total_cycles for r in runs)
    assert total.useful_macs == sum(r.useful_macs for r in runs)
    assert "three runs" in total.report()


# ---------------------------------------------------------------------------
# workloads
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("df", ALL_DATAFLOWS)
def test_workloads_match_reference(df):
    host = HostController(TPUConfig(rows=8, cols=8, dataflow=df))
    for res in (
        gemm(host, 24, 16, 24),
        mlp(host, batch=8, dims=(16, 32, 10)),
        attention_head(host, seq=16, dim=8),
        conv2d(host, h=8, w=8, cin=4, cout=8, k=3),
    ):
        assert res.max_abs_err < 1e-3, res.name
        assert res.stats.mac_ops == res.stats.useful_macs, res.name


# ---------------------------------------------------------------------------
# tracing / viz plumbing
# ---------------------------------------------------------------------------

def test_recording_produces_one_frame_per_cycle():
    A = rng().standard_normal((8, 8))
    host = HostController(TPUConfig(rows=8, cols=8, record=True))
    _, st = host.matmul(A, A)
    assert len(host.frames) == st.total_cycles - st.stall_cycles
    f = host.frames[len(host.frames) // 2]
    assert f.active.shape == (8, 8)
    assert f.psum.shape == (8, 8)
    assert {fr.phase for fr in host.frames} <= {"load", "compute", "drain"}


def test_frame_cap_is_reported():
    A = rng().standard_normal((32, 32))
    host = HostController(TPUConfig(rows=8, cols=8, record=True, max_frames=50))
    _, st = host.matmul(A, A)
    # Cap is a hard upper bound; online decimation keeps the *whole* schedule
    # sampled, so the final count may sit below max_frames after a thin-out.
    assert 8 <= len(host.frames) <= 50
    assert host.frames[-1].cycle >= 0.5 * st.total_cycles
    assert any("recorded" in n for n in st.notes)


def test_dashboard_builds_headlessly(tmp_path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    from mini_tpu.viz import Dashboard

    A = rng().standard_normal((8, 8))
    host = HostController(TPUConfig(rows=8, cols=8, record=True))
    _, st = host.matmul(A, A)
    out = Dashboard(host.frames, st).save_still(str(tmp_path / "f.png"))
    assert (tmp_path / "f.png").exists()
    assert out.endswith("f.png")


def test_dashboard_needs_frames():
    from mini_tpu.viz import Dashboard
    A = rng().standard_normal((4, 4))
    host = HostController(TPUConfig(rows=4, cols=4))
    _, st = host.matmul(A, A)
    with pytest.raises(ValueError):
        Dashboard(host.frames, st)


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("argv", [
    ["run", "-M", "8", "-K", "8", "-N", "8", "--rows", "4", "--cols", "4"],
    ["compare", "-M", "8", "-K", "8", "-N", "8", "--rows", "4", "--cols", "4"],
    ["roofline", "-M", "8", "-K", "8", "-N", "8", "--sweep", "4", "64"],
    ["workload", "attention", "--seq", "8", "--dim", "8"],
    ["workload", "mlp", "--batch", "4", "--dims", "8", "8"],
])
def test_cli_smoke(argv, capsys):
    from mini_tpu.cli import main
    assert main(argv) == 0
    assert capsys.readouterr().out
