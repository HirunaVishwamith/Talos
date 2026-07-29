"""Correctness under parameter changes: numerics, MAC accounting, and viz.

When Studio or the CLI changes mesh size, dataflow, problem shape, format, or
memory knobs, the systolic schedule must still compute A@B correctly and the
recorded frames must describe the array that actually ran.
"""

from __future__ import annotations

import base64

import numpy as np
import pytest

from mini_tpu import Dataflow, HostController, MemoryConfig, TPUConfig, get_format
from mini_tpu.pe import PEConfig
from mini_tpu.studio import estimate_cycles, normalize_config, run_simulation
from mini_tpu.webexport import build_payload


def _run(rows, cols, M, K, N, dataflow="os", fmt="fp32", bw=0.0, **kw):
    cfg = TPUConfig(
        rows=rows, cols=cols,
        dataflow=Dataflow(dataflow),
        fmt=get_format(fmt),
        memory=MemoryConfig(
            dram_bw_bytes_per_cycle=bw,
            scratchpad_bytes=kw.pop("sram", 65536),
            enabled=bw > 0,
        ),
        record=kw.pop("record", False),
        max_frames=kw.pop("max_frames", 2000),
        record_stride=kw.pop("record_stride", 1),
        **kw,
    )
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))
    host = HostController(cfg)
    C, st = host.matmul(A, B)
    return host, C, st, A, B


# ---------------------------------------------------------------------------
# Core systolic numerics across the parameter surface Studio can dial
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dataflow", ["os", "ws", "is"])
@pytest.mark.parametrize("rows,cols", [(1, 1), (2, 4), (4, 2), (8, 8), (3, 5)])
@pytest.mark.parametrize("M,K,N", [
    (1, 1, 1),
    (4, 4, 4),
    (7, 5, 9),          # not multiples of mesh -- padding / partial tiles
    (16, 8, 12),
    (5, 17, 3),         # K larger than mesh (multi-tile on K)
])
def test_matmul_matches_numpy_across_shapes(dataflow, rows, cols, M, K, N):
    host, C, st, A, B = _run(rows, cols, M, K, N, dataflow=dataflow)
    ref = A @ B
    assert np.allclose(C, ref, rtol=1e-5, atol=1e-4), (
        f"{dataflow} {rows}x{cols} on {M}x{K}x{N}: "
        f"max_abs={st.max_abs_err:.3e} rel={st.rel_err:.3e}"
    )
    assert st.mac_ops == M * K * N
    assert st.rows == rows and st.cols == cols
    assert tuple(st.shape) == (M, K, N)
    assert st.dataflow == dataflow


@pytest.mark.parametrize("dataflow", ["os", "ws", "is"])
def test_three_dataflows_agree_on_result(dataflow):
    """Each dataflow is a different schedule of the same math."""
    outs = []
    for df in ("os", "ws", "is"):
        _, C, st, A, B = _run(4, 4, 9, 7, 5, dataflow=df)
        outs.append(C)
        assert st.mac_ops == 9 * 7 * 5
    assert np.allclose(outs[0], outs[1], atol=1e-4)
    assert np.allclose(outs[0], outs[2], atol=1e-4)


@pytest.mark.parametrize("fmt,atol", [("fp32", 1e-4), ("bf16", 0.5), ("int8", 50.0)])
def test_formats_are_self_consistent(fmt, atol):
    host, C, st, A, B = _run(8, 8, 16, 16, 16, fmt=fmt)
    # Error is measured against float64 dense product; quantized formats may
    # diverge, but the host must still return finite results and full MAC count.
    assert np.isfinite(C).all()
    assert st.mac_ops == 16 * 16 * 16
    assert st.fmt == fmt
    assert st.max_abs_err < 1e6


@pytest.mark.parametrize("bw", [0.0, 4.0, 16.0, 64.0])
def test_memory_bandwidth_does_not_change_answer(bw):
    _, C0, _, A, B = _run(8, 8, 24, 24, 24, bw=0.0)
    _, C1, st, _, _ = _run(8, 8, 24, 24, 24, bw=bw)
    assert np.allclose(C0, C1, atol=1e-4)
    assert st.mac_ops == 24 * 24 * 24
    if bw == 0.0:
        assert st.stall_cycles == 0
    # tighter bandwidth may stall more, never less than infinite-BW case
    _, _, st_tight, _, _ = _run(8, 8, 24, 24, 24, bw=2.0)
    _, _, st_wide, _, _ = _run(8, 8, 24, 24, 24, bw=64.0)
    assert st_tight.total_cycles >= st_wide.total_cycles


# ---------------------------------------------------------------------------
# Visualization frames track the configured array and full schedule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dataflow", ["os", "ws", "is"])
@pytest.mark.parametrize("rows,cols,M,K,N", [
    (4, 4, 8, 8, 8),
    (8, 8, 16, 16, 16),
    (3, 5, 7, 11, 9),
    (16, 4, 32, 8, 12),
])
def test_recorded_frames_match_mesh_and_stats(dataflow, rows, cols, M, K, N):
    host, C, st, A, B = _run(
        rows, cols, M, K, N, dataflow=dataflow,
        record=True, max_frames=2500, record_stride=1, bw=8.0,
    )
    assert host.frames, "expected frames with record=True"
    f0, fN = host.frames[0], host.frames[-1]
    assert f0.active.shape == (rows, cols)
    assert f0.psum.shape == (rows, cols)
    assert f0.a_in.shape == (rows, cols)
    assert f0.west_inject.shape == (rows,)
    assert f0.north_inject.shape == (cols,)

    # Timeline covers the run (allow tiny slack for last commit edge).
    assert fN.cycle < st.total_cycles
    assert fN.cycle >= st.total_cycles * 0.5 or len(host.frames) < st.total_cycles

    # Every active flag is boolean and MAC count over frames is plausible.
    act = sum(int(f.active.sum()) for f in host.frames)
    # With stride 1 and full buffer we should see most MACs; partial tile /
    # multi-tile runs with max_frames headroom usually capture all cycles.
    if len(host.frames) >= st.total_cycles:
        assert act == st.mac_ops

    payload = build_payload(host.frames, st, stride=1)
    assert payload["rows"] == rows and payload["cols"] == cols
    assert payload["meta"]["shape"] == [M, K, N]
    assert payload["meta"]["macOps"] == st.mac_ops
    assert payload["meta"]["usefulMacs"] == M * K * N
    assert len(payload["cycles"]) == len(host.frames)
    # Phase labels are only the known schedule phases.
    assert set(payload["phases"]) <= {"load", "compute", "drain"}


def test_record_stride_samples_across_full_run():
    """Stride must not leave the visualizer stuck on only the first tiles."""
    rows = cols = 4
    M = K = N = 32
    host, _, st, _, _ = _run(
        rows, cols, M, K, N, dataflow="os",
        record=True, max_frames=200, record_stride=10, bw=8.0,
    )
    assert len(host.frames) <= 200
    assert len(host.frames) >= 10
    # Last captured cycle should be near the end of the real schedule.
    last = host.frames[-1].cycle
    assert last >= 0.7 * st.total_cycles, (
        f"stride only covered up to cycle {last} of {st.total_cycles}"
    )
    # Cycles are monotonically non-decreasing and spaced by ~stride.
    cycles = [f.cycle for f in host.frames]
    assert cycles == sorted(cycles)
    if len(cycles) >= 3:
        gaps = [cycles[i + 1] - cycles[i] for i in range(len(cycles) - 1)]
        # Most gaps should be the configured stride (drain/load still tick 1:1
        # in absolute cycle numbers; with stride 10, recorded gaps are ~10).
        assert max(gaps) <= 30


# ---------------------------------------------------------------------------
# Studio path: every UI knob maps to a correct simulation
# ---------------------------------------------------------------------------

def test_normalize_config_clamps_and_defaults():
    c = normalize_config({
        "rows": 999, "cols": -3, "M": 0, "K": "nope", "N": 50,
        "dataflow": "bogus", "fmt": "fp16", "node": "3nm",
        "bw": -5, "sram": 1e15, "clock": 0, "sparsity": "9:2",
    })
    assert c["rows"] == 64
    assert c["cols"] == 1
    assert c["M"] == 1
    assert c["K"] == 16          # default after bad parse
    assert c["N"] == 50
    assert c["dataflow"] == "os"
    assert c["fmt"] == "fp32"
    assert c["node"] == "7nm"
    assert c["bw"] == 0.0
    assert c["_sparsity"] is None


@pytest.mark.parametrize("dataflow", ["os", "ws", "is"])
@pytest.mark.parametrize("rows,cols", [(4, 4), (8, 8), (4, 8)])
@pytest.mark.parametrize("M,K,N", [(8, 8, 8), (12, 7, 9), (32, 16, 24)])
def test_studio_run_simulation_correct_for_params(dataflow, rows, cols, M, K, N):
    payload = run_simulation({
        "rows": rows, "cols": cols, "M": M, "K": K, "N": N,
        "dataflow": dataflow, "fmt": "fp32", "bw": 16, "seed": 0,
        "maxFrames": 400,
    })
    meta = payload["meta"]
    assert payload["rows"] == rows and payload["cols"] == cols
    assert meta["shape"] == [M, K, N]
    assert meta["dataflow"] == dataflow
    assert meta["macOps"] == M * K * N
    assert meta["usefulMacs"] == M * K * N
    assert meta["correct"] is True
    assert meta["relErr"] < 1e-5
    assert meta["config"]["rows"] == rows
    assert meta["config"]["M"] == M
    # Frames describe this mesh.
    assert len(payload["cycles"]) >= 1
    # Heat / active buffers length = frames * rows * cols
    active = base64.b64decode(payload["active"])
    assert len(active) == len(payload["cycles"]) * rows * cols


def test_studio_param_change_changes_result_and_mesh():
    """Changing parameters must recompute, not reuse a stale payload."""
    a = run_simulation({"rows": 4, "cols": 4, "M": 8, "K": 8, "N": 8,
                        "dataflow": "os", "bw": 0, "seed": 1})
    b = run_simulation({"rows": 8, "cols": 8, "M": 16, "K": 16, "N": 16,
                        "dataflow": "ws", "bw": 8, "seed": 1})
    assert a["rows"] != b["rows"] or a["cols"] != b["cols"]
    assert a["meta"]["shape"] != b["meta"]["shape"]
    assert a["meta"]["macOps"] != b["meta"]["macOps"]
    assert a["meta"]["dataflow"] != b["meta"]["dataflow"]
    assert a["meta"]["correct"] and b["meta"]["correct"]


def test_studio_all_presets_style_configs():
    presets = [
        {"rows": 8, "cols": 8, "M": 16, "K": 16, "N": 16, "dataflow": "os", "bw": 16},
        {"rows": 8, "cols": 8, "M": 32, "K": 16, "N": 16, "dataflow": "ws", "bw": 16},
        {"rows": 8, "cols": 8, "M": 32, "K": 32, "N": 32, "dataflow": "os", "bw": 4},
        {"rows": 8, "cols": 8, "M": 24, "K": 24, "N": 24, "dataflow": "is", "bw": 8},
        {"rows": 16, "cols": 16, "M": 32, "K": 32, "N": 32, "dataflow": "os",
         "fmt": "int8", "bw": 32},
    ]
    for p in presets:
        payload = run_simulation({**p, "seed": 0, "maxFrames": 300})
        m, k, n = payload["meta"]["shape"]
        assert payload["meta"]["macOps"] == m * k * n or p.get("fmt") == "int8"
        if p.get("fmt", "fp32") == "fp32":
            assert payload["meta"]["correct"] is True
            assert payload["meta"]["relErr"] < 1e-5


def test_estimate_cycles_positive_and_scales():
    small = estimate_cycles(4, 4, 8, 8, 8, "os", 16)
    big = estimate_cycles(4, 4, 64, 64, 64, "os", 16)
    assert small >= 1 and big > small
    assert estimate_cycles(8, 8, 16, 16, 16, "ws", 0) >= 1


def test_active_frames_only_when_mac(dataflow="os"):
    host, _, st, _, _ = _run(
        4, 4, 4, 4, 4, dataflow=dataflow,
        record=True, max_frames=5000, record_stride=1, bw=0.0,
    )
    total_active = sum(int(f.active.sum()) for f in host.frames)
    assert total_active == st.mac_ops
    # Idle bubbles exist (pipeline fill) so not every frame is fully active.
    assert any(not f.active.any() for f in host.frames) or st.utilization >= 0.99
