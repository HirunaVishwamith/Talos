"""Tests for the analysis layer: energy, area, silicon, sparsity, advisor,
exploration, plots and export.

The load-bearing tests here are the *physical consistency* ones. A model can
report plausible-looking numbers while quietly violating something that cannot
happen in silicon -- traffic exceeding bandwidth, an operating point above its
own roofline, peak efficiency computed from idle power. Those are the bugs that
survive review, so they get explicit tests.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from mini_tpu import (
    BF16, FP32, INT8, Dataflow, HostController, MemoryConfig, PEConfig,
    SparsityConfig, TPUConfig,
)
from mini_tpu.advisor import diagnose
from mini_tpu.explore import DesignSpace, ExploreResult, explore, pareto_front
from mini_tpu.power import NODES, AreaModel, EnergyModel, get_node
from mini_tpu.silicon import CHIPS, DesignPoint, compare, get_chip, scale_to_match
from mini_tpu.sparsity import compress_along_k, structured_prune


def rng(seed=0):
    return np.random.default_rng(seed)


def run(**kw):
    cfg_kw = dict(rows=8, cols=8)
    cfg_kw.update(kw)
    shape = cfg_kw.pop("shape", (32, 32, 32))
    A = rng().standard_normal(shape[:2])
    B = rng(1).standard_normal(shape[1:])
    host = HostController(TPUConfig(**cfg_kw))
    C, st = host.matmul(A, B)
    return host, C, st, A @ B


MEM = dict(memory=MemoryConfig(dram_bw_bytes_per_cycle=8,
                               scratchpad_bytes=4096, enabled=True))


# ---------------------------------------------------------------------------
# physical consistency  -- the tests that catch silent model corruption
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("df", list(Dataflow))
@pytest.mark.parametrize("bw", [2.0, 8.0, 64.0])
def test_dram_traffic_cannot_exceed_bandwidth(df, bw):
    """Regression: writebacks used to consume bytes but no time.

    If total DRAM bytes exceed ``bandwidth x cycles`` the design is moving data
    it had no bus to move it on, and the roofline plot puts the operating point
    above its own ceiling.
    """
    _, _, st, _ = run(dataflow=df, memory=MemoryConfig(
        dram_bw_bytes_per_cycle=bw, scratchpad_bytes=4096, enabled=True))
    assert st.dram_bytes <= bw * st.total_cycles + 1e-9
    assert 0.0 <= st.bandwidth_utilization <= 1.0


@pytest.mark.parametrize("df", list(Dataflow))
def test_operating_point_sits_under_its_roofline(df):
    _, _, st, _ = run(dataflow=df, **MEM)
    perf = 2 * st.macs_per_cycle
    attainable = min(2 * st.num_pes, 8.0 * st.arithmetic_intensity)
    assert perf <= attainable * 1.001, f"{perf} > {attainable}"


def test_one_prefetch_window_is_not_spent_twice():
    """Two fetches before the same tile share one overlap window."""
    from mini_tpu.memory import MemoryConfig as MC, MemoryModel
    mm = MemoryModel(MC(dram_bw_bytes_per_cycle=1.0, scratchpad_bytes=10**9,
                        double_buffer=True, enabled=True))
    mm.grant_overlap(10)
    mm.request(("a", 8))
    mm.request(("b", 8))
    stall = mm.settle()
    assert stall == 6, "16 cycles of load against a 10-cycle window"


def test_waterfall_reconstructs_the_cycle_count():
    for df in Dataflow:
        _, _, st, _ = run(dataflow=df, **MEM)
        assert sum(c for _, c, _ in st.waterfall()) == st.total_cycles
        assert st.ideal_cycles <= st.total_cycles
        assert "EFFICIENCY WATERFALL" in st.waterfall_report()


def test_peak_efficiency_uses_peak_power_not_idle_power():
    """Regression: peak TOPS/W divided by a mostly-idle run's power.

    A badly-utilized array has low average power, so the bug flattered exactly
    the designs that deserved it least.
    """
    # tiny problem on a big array -> very low utilization
    A = rng().standard_normal((8, 8))
    host = HostController(TPUConfig(rows=32, cols=32))
    _, st = host.matmul(A, A)
    assert st.utilization < 0.10
    assert st.peak_power_w > st.average_power_w
    assert st.peak_tops_per_w < 12.0, "implausible efficiency"
    assert st.achieved_tops_per_w < st.peak_tops_per_w


# ---------------------------------------------------------------------------
# energy and area
# ---------------------------------------------------------------------------

def test_energy_components_sum_to_total():
    _, _, st, _ = run(**MEM)
    e = st.energy
    assert e is not None
    assert abs(sum(e.components().values()) - e.total) < 1e-6
    assert e.dynamic + e.leakage == pytest.approx(e.total)
    assert all(v >= 0 for v in e.components().values())


def test_newer_nodes_cost_less_energy_and_area():
    prev = None
    for node in ["45nm", "28nm", "16nm", "7nm", "5nm"]:
        _, _, st, _ = run(node=node, **MEM)
        if prev is not None:
            assert st.energy.mac < prev.energy.mac
            assert st.area.total_mm2 < prev.area.total_mm2
        prev = st


def test_dram_energy_scales_far_worse_than_logic():
    """The single most important trend in the whole model."""
    old, new = get_node("45nm"), get_node("5nm")
    logic_gain = old.logic_energy / new.logic_energy
    dram_gain = old.dram_energy / new.dram_energy
    assert logic_gain > 10
    assert dram_gain < 2
    assert new.leakage_w_per_mm2 > old.leakage_w_per_mm2


def test_int8_is_far_cheaper_per_mac_than_fp32():
    em = EnergyModel(node=get_node("7nm"))
    assert em.mac_pj("int8") < em.mac_pj("bf16") < em.mac_pj("fp32")
    assert em.mac_pj("fp32") / em.mac_pj("int8") > 10


def test_bigger_sram_costs_more_per_access():
    em = EnergyModel()
    small = em.sram_pj_per_byte(8 * 1024)
    big = em.sram_pj_per_byte(1024 * 1024)
    assert big > small * 5


def test_area_scales_with_pe_count_and_format():
    am = AreaModel(node=get_node("7nm"))
    a1 = am.evaluate(fmt_name="int8", num_pes=64, scratchpad_bytes=0)
    a2 = am.evaluate(fmt_name="int8", num_pes=256, scratchpad_bytes=0)
    a3 = am.evaluate(fmt_name="fp32", num_pes=64, scratchpad_bytes=0)
    assert a2.pe_array_mm2 == pytest.approx(4 * a1.pe_array_mm2)
    assert a3.pe_array_mm2 > 5 * a1.pe_array_mm2
    assert a1.total_mm2 > a1.pe_array_mm2   # overhead is charged


def test_leakage_grows_with_a_longer_run():
    fast = run(**MEM)[2]
    slow = run(memory=MemoryConfig(dram_bw_bytes_per_cycle=1,
                                   scratchpad_bytes=4096, enabled=True))[2]
    assert slow.total_cycles > fast.total_cycles
    assert slow.energy.leakage > fast.energy.leakage


def test_unknown_node_is_rejected():
    with pytest.raises(ValueError):
        get_node("3nm")


# ---------------------------------------------------------------------------
# silicon comparison
# ---------------------------------------------------------------------------

def test_chip_table_is_self_consistent():
    for c in CHIPS.values():
        assert c.peak_tops > 0 and c.power_w > 0
        assert c.tops_per_w == pytest.approx(c.peak_tops / c.power_w)
        assert c.node in NODES, f"{c.name} uses an unmodelled node"


def test_reproducing_tpuv1_geometry_reproduces_its_peak_tops():
    """256x256 int8 at 700 MHz should land on TPUv1's published 92 TOPS.

    Not a coincidence -- it is the arithmetic -- but it is a real end-to-end
    check that the throughput model is wired up correctly.
    """
    host = HostController(TPUConfig(rows=256, cols=256, fmt=INT8,
                                    clock_hz=700e6, node="28nm"))
    _, st = host.matmul(rng().standard_normal((8, 8)),
                        rng(1).standard_normal((8, 8)))
    assert st.peak_tops == pytest.approx(get_chip("tpuv1").peak_tops, rel=0.01)


def test_modelled_efficiency_is_in_the_right_ballpark():
    """Same geometry, node and precision as TPUv1 should give TOPS/W within
    a small factor of the real thing -- the model claims +/-2x, so hold it to
    that rather than to a number it cannot support."""
    A = rng().standard_normal((64, 64))
    host = HostController(TPUConfig(rows=256, cols=256, fmt=INT8,
                                    clock_hz=700e6, node="28nm"))
    _, st = host.matmul(A, A)
    ratio = st.peak_tops_per_w / get_chip("tpuv1").tops_per_w
    # Optimistic is expected: buffers, I/O pads, DVFS margin and clock skew
    # are all absent here.  Wrong by more than ~3x would mean a modelling bug.
    assert 0.3 < ratio < 3.0, f"{st.peak_tops_per_w:.2f} TOPS/W is off by {ratio:.1f}x"


def test_compare_and_scale_render():
    A = rng().standard_normal((32, 32))
    host = HostController(TPUConfig(rows=16, cols=16, fmt=INT8, node="7nm"))
    _, st = host.matmul(A, A)
    dp = DesignPoint("test", get_node("7nm"), "int8", st.peak_tops,
                     st.achieved_tops, st.peak_power_w,
                     st.area.total_mm2, st.utilization)
    text = compare(dp, normalize_to="28nm")
    assert "TPUv1" in text and "norm@28nm" in text
    assert ">> test" in text
    scaled = scale_to_match(dp, get_chip("a100 sxm"), rows=16, cols=16,
                            clock_hz=1e9)
    assert "to match A100" in scaled


def test_unknown_chip_is_rejected():
    with pytest.raises(ValueError):
        get_chip("definitely not a chip")


# ---------------------------------------------------------------------------
# structured sparsity
# ---------------------------------------------------------------------------

def test_prune_keeps_exactly_the_allowed_fraction():
    B = rng().standard_normal((16, 8))
    pruned, idx = structured_prune(B, SparsityConfig(2, 4))
    nonzero_rows = np.count_nonzero(np.linalg.norm(pruned, axis=1))
    assert nonzero_rows == 8            # 2 of every 4
    assert idx.shape == (4, 2)


def test_compress_halves_k():
    A = rng().standard_normal((6, 16))
    B = rng(1).standard_normal((16, 5))
    Ac, Bc, kept = compress_along_k(A, B, SparsityConfig(2, 4))
    assert Ac.shape == (6, 8) and Bc.shape == (8, 5)
    assert len(np.unique(kept)) == len(kept), "indices must not repeat"
    # multiplying the compressed pair equals multiplying by the pruned dense B
    pruned, _ = structured_prune(B, SparsityConfig(2, 4))
    assert np.allclose(Ac @ Bc, A @ pruned)


def test_structured_sparsity_halves_cycles_and_macs():
    A = rng().standard_normal((32, 64))
    B = rng(1).standard_normal((64, 32))
    base = HostController(TPUConfig(rows=8, cols=8)).matmul(A, B)[1]
    sparse = HostController(TPUConfig(rows=8, cols=8,
                                      sparsity=SparsityConfig(2, 4))
                            ).matmul(A, B)[1]
    assert sparse.mac_ops == base.mac_ops // 2
    assert sparse.total_cycles < base.total_cycles
    assert sparse.energy.total < base.energy.total
    assert sparse.structured_sparsity == "2:4"
    assert any("2:4" in n for n in sparse.notes)


def test_structured_sparsity_is_accurate_only_when_weights_are_prunable():
    """The whole lesson: identical hardware, opposite outcomes."""
    A = rng().standard_normal((16, 32))
    dense = rng(1).standard_normal((32, 16))
    prunable = rng(2).standard_normal((32, 16))
    mask = np.zeros(32)
    for g in range(0, 32, 4):
        mask[g + rng(g).choice(4, size=2, replace=False)] = 1.0
    prunable *= (mask[:, None] * 0.99 + 0.01)

    cfg = dict(rows=8, cols=8, sparsity=SparsityConfig(2, 4))
    err_dense = HostController(TPUConfig(**cfg)).matmul(A, dense)[1].rel_err
    err_prun = HostController(TPUConfig(**cfg)).matmul(A, prunable)[1].rel_err
    assert err_prun < err_dense / 5


def test_zero_skip_and_structured_sparsity_differ_in_kind():
    A = rng().standard_normal((16, 32))
    A[rng(3).random(A.shape) < 0.6] = 0.0
    B = rng(1).standard_normal((32, 16))
    base = HostController(TPUConfig(rows=8, cols=8)).matmul(A, B)[1]
    zs = HostController(TPUConfig(rows=8, cols=8, pe=PEConfig(zero_skip=True))
                        ).matmul(A, B)[1]
    ss = HostController(TPUConfig(rows=8, cols=8,
                                  sparsity=SparsityConfig(2, 4))).matmul(A, B)[1]
    assert zs.total_cycles == base.total_cycles      # energy only
    assert zs.mac_ops < base.mac_ops
    assert ss.total_cycles < base.total_cycles       # actually faster


@pytest.mark.parametrize("bad", [(4, 4), (5, 4), (0, 4)])
def test_invalid_sparsity_patterns_rejected(bad):
    with pytest.raises(ValueError):
        SparsityConfig(*bad)


# ---------------------------------------------------------------------------
# advisor
# ---------------------------------------------------------------------------

def test_advisor_flags_a_starved_array():
    _, _, st, _ = run(memory=MemoryConfig(dram_bw_bytes_per_cycle=1,
                                          scratchpad_bytes=1024, enabled=True))
    ins = diagnose(st)
    titles = " ".join(i.title for i in ins)
    assert "DRAM stalls" in titles
    assert any(i.severity == "critical" for i in ins)
    assert all(i.fix for i in ins if i.severity in ("critical", "warning"))


def test_advisor_flags_an_underfilled_array():
    A = rng().standard_normal((3, 8))
    B = rng(1).standard_normal((8, 3))
    _, st = HostController(TPUConfig(rows=32, cols=32)).matmul(A, B)
    assert st.mean_occupancy < 0.5
    assert any("fill only" in i.title for i in diagnose(st))


def test_advisor_credits_a_good_configuration():
    A = rng().standard_normal((256, 64))
    B = rng(1).standard_normal((64, 64))
    _, st = HostController(TPUConfig(rows=8, cols=8,
                                     dataflow=Dataflow.WEIGHT_STATIONARY)
                           ).matmul(A, B)
    assert st.utilization > 0.70
    assert any(i.severity == "good" for i in diagnose(st))


def test_advisor_insights_are_ordered_by_severity():
    _, _, st, _ = run(memory=MemoryConfig(dram_bw_bytes_per_cycle=1,
                                          scratchpad_bytes=512, enabled=True))
    ins = diagnose(st)
    order = {"critical": 0, "warning": 1, "info": 2, "good": 3}
    keys = [order[i.severity] for i in ins]
    assert keys == sorted(keys)


def test_advisor_suggests_a_better_dataflow_for_a_skewed_shape():
    A = rng().standard_normal((8, 256))
    B = rng(1).standard_normal((256, 8))
    _, st = HostController(TPUConfig(rows=8, cols=8,
                                     dataflow=Dataflow.WEIGHT_STATIONARY)
                           ).matmul(A, B)
    assert any("output-stationary" in i.title for i in diagnose(st))


def test_advise_report_renders():
    from mini_tpu.advisor import advise_report
    _, _, st, _ = run(**MEM)
    text = advise_report(st)
    assert "BOTTLENECK ANALYSIS" in text and "WATERFALL" in text


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def test_industry_metrics_are_sane():
    _, _, st, _ = run(**MEM)
    assert 0 < st.mfu <= 1
    assert st.operand_reuse > 0
    assert st.dram_reuse > 0
    assert st.peak_tops > st.achieved_tops
    assert st.tops_per_mm2 > 0
    assert st.energy_per_mac_pj > st.mac_pj   # total always exceeds the MAC
    assert st.roofline_ridge > 0


def test_occupancy_is_one_when_tiles_fill_the_array():
    _, _, st, _ = run(shape=(32, 32, 32))
    assert st.mean_occupancy == pytest.approx(1.0)


def test_occupancy_falls_when_the_problem_is_smaller_than_the_array():
    A = rng().standard_normal((4, 8))
    B = rng(1).standard_normal((8, 4))
    _, st = HostController(TPUConfig(rows=16, cols=16)).matmul(A, B)
    assert st.mean_occupancy < 0.1


# ---------------------------------------------------------------------------
# exploration
# ---------------------------------------------------------------------------

def test_pareto_front_members_are_not_dominated():
    A = rng().standard_normal((16, 16))
    B = rng(1).standard_normal((16, 16))
    space = DesignSpace(array_shapes=((4, 4), (8, 8), (16, 16)),
                        dataflows=("os", "ws"), formats=("fp32", "int8"))
    results = explore(A, B, space, progress=False)
    assert len(results) == 12
    front = pareto_front(results, ("cycles", "energy", "area"))
    assert front
    for f in front:
        for other in results:
            if other is f:
                continue
            better_all = all(other.objective(o) <= f.objective(o)
                             for o in ("cycles", "energy", "area"))
            strictly = any(other.objective(o) < f.objective(o)
                           for o in ("cycles", "energy", "area"))
            assert not (better_all and strictly)


def test_explore_report_renders():
    from mini_tpu.explore import explore_report
    A = rng().standard_normal((16, 16))
    space = DesignSpace(array_shapes=((4, 4), (8, 8)), dataflows=("os",),
                        formats=("int8",))
    results = explore(A, A, space, progress=False)
    text = explore_report(results)
    assert "PARETO FRONT" in text and "SINGLE-OBJECTIVE WINNERS" in text


def test_more_pes_never_needs_more_cycles():
    A = rng().standard_normal((32, 32))
    B = rng(1).standard_normal((32, 32))
    prev = None
    for n in (4, 8, 16):
        _, st = HostController(TPUConfig(rows=n, cols=n)).matmul(A, B)
        if prev:
            assert st.total_cycles <= prev
        prev = st.total_cycles


# ---------------------------------------------------------------------------
# plots, export, cockpit
# ---------------------------------------------------------------------------

def test_all_plots_render(tmp_path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    from mini_tpu.plots import save_all

    host, _, st, _ = run(record=True, **MEM)
    written = save_all(st, host.frames, str(tmp_path))
    names = {p.split("/")[-1] for p in written}
    assert {"waterfall.png", "energy.png", "roofline.png", "spacetime.png",
            "timeline.png", "waveform.png"} <= names
    for p in written:
        assert (tmp_path / p.split("/")[-1]).stat().st_size > 3000


def test_comparison_plots_render(tmp_path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    from mini_tpu.plots import plot_dataflow_comparison, plot_pareto, plot_roofline

    runs = [run(dataflow=df, **MEM)[2] for df in Dataflow]
    plot_roofline(runs, str(tmp_path / "r.png"))
    plot_dataflow_comparison(runs, str(tmp_path / "d.png"))
    results = explore(rng().standard_normal((16, 16)),
                      rng(1).standard_normal((16, 16)),
                      DesignSpace(array_shapes=((4, 4), (8, 8)),
                                  dataflows=("os",), formats=("int8", "fp32")),
                      progress=False)
    plot_pareto(results, str(tmp_path / "p.png"))
    for n in ("r.png", "d.png", "p.png"):
        assert (tmp_path / n).stat().st_size > 3000


def test_roofline_requires_a_memory_model():
    from mini_tpu.plots import plot_roofline
    _, _, st, _ = run()          # perfect memory
    with pytest.raises(ValueError):
        plot_roofline([st])


def test_html_export_is_self_contained(tmp_path):
    from mini_tpu.webexport import export_html
    host, _, st, _ = run(record=True, **MEM)
    path = export_html(host.frames, st, str(tmp_path / "run.html"))
    doc = open(path, encoding="utf-8").read()

    assert doc.startswith("<!doctype html>")
    # no external resources of any kind
    assert "http://" not in doc and "https://" not in doc
    assert "<script src" not in doc and "<link" not in doc
    payload = json.loads(re.search(r"const D = (\{.*?\});\n", doc, re.S).group(1))
    assert len(payload["cycles"]) == len(host.frames)
    assert payload["rows"] == 8 and payload["cols"] == 8
    assert payload["meta"]["totalCycles"] == st.total_cycles
    assert payload["meta"]["waterfall"]


def test_html_export_respects_stride(tmp_path):
    from mini_tpu.webexport import export_html
    host, _, st, _ = run(record=True, **MEM)
    path = export_html(host.frames, st, str(tmp_path / "s.html"), stride=4)
    doc = open(path, encoding="utf-8").read()
    payload = json.loads(re.search(r"const D = (\{.*?\});\n", doc, re.S).group(1))
    assert len(payload["cycles"]) == len(host.frames[::4])


def test_html_export_needs_frames(tmp_path):
    from mini_tpu.webexport import export_html
    _, _, st, _ = run()
    with pytest.raises(ValueError):
        export_html([], st, str(tmp_path / "x.html"))


def test_cockpit_builds_with_every_panel(tmp_path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    from mini_tpu.viz import Dashboard

    host, _, st, _ = run(record=True, dataflow=Dataflow.WEIGHT_STATIONARY, **MEM)
    dash = Dashboard(host.frames, st, trail=0.7)
    assert dash.trails.shape == (len(dash.frames), 8, 8)
    assert dash.trails.max() <= 1.0
    out = dash.save_still(str(tmp_path / "cockpit.png"))
    assert (tmp_path / "cockpit.png").stat().st_size > 20000
    assert out.endswith("cockpit.png")


def test_trail_decays_monotonically_after_activity():
    from mini_tpu.viz import Dashboard
    host, _, st, _ = run(record=True)
    dash = Dashboard(host.frames, st, trail=0.5)
    # find a PE that was active then went idle, and check the wake fades
    for r in range(8):
        for c in range(8):
            series = dash.trails[:, r, c]
            actives = [i for i, f in enumerate(dash.frames) if f.active[r, c]]
            if actives and actives[-1] + 2 < len(series):
                i = actives[-1]
                assert series[i] == 1.0
                assert series[i + 1] < series[i]
                assert series[i + 2] < series[i + 1]
                return
    pytest.skip("no PE went idle after being active")


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("argv", [
    ["run", "-M", "8", "-K", "8", "-N", "8", "--rows", "4", "--cols", "4",
     "--advise"],
    ["run", "-M", "8", "-K", "8", "-N", "8", "--bw", "8", "--advise"],
    ["run", "-M", "16", "-K", "16", "-N", "16", "--sparsity", "2:4"],
    ["run", "-M", "8", "-K", "8", "-N", "8", "--node", "45nm"],
    ["sparsity", "-M", "16", "-K", "16", "-N", "16"],
    ["silicon", "-M", "16", "-K", "16", "-N", "16", "--normalize-to", "28nm"],
    ["silicon", "-M", "16", "-K", "16", "-N", "16", "--against", "Eyeriss"],
    ["explore", "-M", "16", "-K", "16", "-N", "16", "--formats", "int8",
     "--dataflows", "os"],
    ["compare", "-M", "16", "-K", "16", "-N", "16", "--bw", "16"],
    ["roofline", "-M", "16", "-K", "16", "-N", "16", "--sweep", "4", "64"],
])
def test_cli_smoke(argv, capsys):
    from mini_tpu.cli import main
    assert main(argv) == 0
    assert capsys.readouterr().out


def test_cli_writes_html_and_plots(tmp_path, capsys):
    from mini_tpu.cli import main
    assert main(["run", "-M", "16", "-K", "16", "-N", "16", "--bw", "8",
                 "--html", str(tmp_path / "o.html"),
                 "--plots", str(tmp_path)]) == 0
    assert (tmp_path / "o.html").exists()
    assert (tmp_path / "waterfall.png").exists()


def test_cli_rejects_a_malformed_sparsity_flag():
    from mini_tpu.cli import main
    with pytest.raises(SystemExit):
        main(["run", "--sparsity", "banana"])
