"""Static analysis plots -- the figures you would put in a design review.

Everything here takes finished ``RunStats`` (or recorded frames) and produces
one matplotlib figure.  They are deliberately separate from the live dashboard
in :mod:`mini_tpu.viz`: animations are for understanding *mechanism*, these are
for understanding *results*.

    from mini_tpu.plots import plot_roofline, plot_waterfall, save_all
    save_all(stats, frames, "docs/")
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

import numpy as np

from .array import Frame
from .metrics import RunStats

__all__ = [
    "THEME", "plot_roofline", "plot_waterfall", "plot_energy",
    "plot_spacetime", "plot_timeline", "plot_pareto", "plot_pe_waveform",
    "plot_dataflow_comparison", "save_all",
]


THEME = {
    "bg": "#0d1117",
    "panel": "#161b22",
    "grid": "#21262d",
    "edge": "#30363d",
    "fg": "#e6edf3",
    "muted": "#8b949e",
    "accent": "#58a6ff",
    "good": "#39d353",
    "warn": "#ffa657",
    "bad": "#f85149",
    "violet": "#bc8cff",
    "cyan": "#39c5cf",
}

SERIES = [THEME["accent"], THEME["good"], THEME["warn"], THEME["violet"],
          THEME["cyan"], THEME["bad"], "#d29922", "#6e7681"]


def _fig(w=11, h=6.5):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(w, h))
    fig.patch.set_facecolor(THEME["bg"])
    return fig


def _style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(THEME["bg"])
    ax.tick_params(colors=THEME["muted"], labelsize=8)
    for s in ax.spines.values():
        s.set_color(THEME["edge"])
    ax.grid(color=THEME["grid"], linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=THEME["fg"], fontsize=11, pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=THEME["muted"], fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=THEME["muted"], fontsize=9)
    return ax


def _save(fig, path: Optional[str]):
    if path:
        fig.savefig(path, dpi=130, facecolor=THEME["bg"], bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------

def plot_roofline(runs: Sequence[RunStats], path: Optional[str] = None,
                  title: str = "Roofline"):
    """The canonical roofline, with your operating points on it.

    Horizontal ceiling = what the array can retire if memory were free.
    Sloped ceiling = what the memory system can feed, regardless of the array.
    You get the *minimum* of the two, always. A point sitting on the slope is
    memory bound and no amount of extra PEs will move it; a point below both is
    losing to something else entirely -- pipeline, padding, or tiling -- and
    that gap is where this simulator earns its keep.
    """
    import matplotlib.pyplot as plt

    runs = [r for r in runs if r.dram_bytes > 0]
    if not runs:
        raise ValueError("roofline needs runs with the memory model enabled")

    fig = _fig(10.5, 6.5)
    ax = _style(fig.add_subplot(111), title,
                "arithmetic intensity (FLOP / DRAM byte)",
                "performance (FLOP / cycle)")

    peak = max(2 * r.num_pes for r in runs)
    bw = max(r.dram_bw_bytes_per_cycle for r in runs)
    x = np.logspace(-2, 3, 400)
    roof = np.minimum(peak, bw * x)

    ax.fill_between(x, 1e-3, roof, color=THEME["accent"], alpha=0.07, zorder=1)
    ax.plot(x, roof, color=THEME["accent"], linewidth=2.2, zorder=3,
            label=f"roofline ({peak:.0f} FLOP/cyc, {bw:g} B/cyc)")
    ax.axhline(peak, color=THEME["edge"], linestyle=":", linewidth=1)

    ridge = peak / bw
    ax.axvline(ridge, color=THEME["warn"], linestyle="--", linewidth=1.2,
               zorder=2)
    ax.annotate(f"ridge\n{ridge:.1f} FLOP/B", (ridge, peak * 0.13),
                color=THEME["warn"], fontsize=8, ha="center")
    ax.annotate("MEMORY BOUND", (ridge * 0.10, peak * 0.55),
                color=THEME["muted"], fontsize=9, ha="center", style="italic")
    ax.annotate("COMPUTE BOUND", (ridge * 9, peak * 0.55),
                color=THEME["muted"], fontsize=9, ha="center", style="italic")

    for i, r in enumerate(runs):
        ai = r.arithmetic_intensity
        perf = 2 * r.macs_per_cycle
        attainable = min(peak, bw * ai)
        c = SERIES[i % len(SERIES)]
        ax.plot([ai, ai], [perf, attainable], color=c, linewidth=1,
                alpha=0.45, linestyle="--", zorder=4)
        ax.scatter([ai], [perf], s=110, color=c, edgecolors=THEME["bg"],
                   linewidths=1.2, zorder=6,
                   label=f"{r.dataflow} {r.rows}x{r.cols} {r.fmt} "
                         f"({100 * perf / attainable:.0f}% of attainable)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-2, 1e3)
    ax.set_ylim(max(0.5, peak * 1e-4), peak * 3)
    leg = ax.legend(fontsize=8, loc="lower right", framealpha=0.15)
    for t in leg.get_texts():
        t.set_color(THEME["fg"])
    return _save(fig, path)


def plot_waterfall(stats: RunStats, path: Optional[str] = None):
    """Cascade from the theoretical cycle floor to what actually happened."""
    rows = stats.waterfall()
    labels = [r[0] for r in rows] + ["= actual"]
    values = [r[1] for r in rows]
    colors = [THEME["good"], THEME["accent"], THEME["violet"],
              THEME["cyan"], THEME["warn"], THEME["bad"]]

    fig = _fig(11, 5.6)
    ax = _style(fig.add_subplot(111),
                f"Efficiency waterfall  --  {stats.rows}x{stats.cols} "
                f"{stats.dataflow} {stats.fmt}", "", "cycles")

    bottoms, running = [], 0
    for v in values:
        bottoms.append(running)
        running += v
    y = np.arange(len(labels))

    for i, (v, b) in enumerate(zip(values, bottoms)):
        ax.barh(y[i], v, left=b, color=colors[i % len(colors)],
                edgecolor=THEME["bg"], height=0.62, zorder=3)
        if v > 0:
            ax.text(b + v + running * 0.008, y[i],
                    f"{v:,}  ({100 * v / max(running, 1):.0f}%)",
                    va="center", fontsize=8, color=THEME["fg"])
        if i:
            ax.plot([b, b], [y[i - 1] - 0.31, y[i] + 0.31],
                    color=THEME["edge"], linewidth=0.9, zorder=2)

    ax.barh(y[-1] if len(y) > len(values) else len(values), running,
            color=THEME["muted"], edgecolor=THEME["bg"], height=0.62, zorder=3)
    ax.text(running * 1.008, len(values), f"{running:,}", va="center",
            fontsize=8.5, color=THEME["fg"], fontweight="bold")

    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.5, color=THEME["fg"])
    ax.invert_yaxis()
    ax.set_xlim(0, running * 1.22)
    ax.text(0.99, 0.03,
            f"{running / max(stats.ideal_cycles, 1):.2f}x the theoretical floor",
            transform=ax.transAxes, ha="right", fontsize=9,
            color=THEME["muted"], style="italic")
    return _save(fig, path)


def plot_energy(stats: RunStats, path: Optional[str] = None):
    """Energy split, plus the per-operation costs that explain the split."""
    if stats.energy is None:
        raise ValueError("run has no energy model attached")
    import matplotlib.pyplot as plt

    fig = _fig(12.5, 5.4)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.28,
                          left=0.06, right=0.97, top=0.86, bottom=0.14)

    comps = {k: v for k, v in stats.energy.components().items() if v > 0}
    ax = _style(fig.add_subplot(gs[0]),
                f"Where the energy went  ({stats.node})", "", "")
    names = list(comps)
    vals = np.array([comps[n] for n in names]) / 1e6
    total = vals.sum()
    ypos = np.arange(len(names))
    ax.barh(ypos, vals, color=SERIES[:len(names)], height=0.66, zorder=3)
    for i, v in enumerate(vals):
        ax.text(v + total * 0.012, i, f"{v:.4f} uJ  ({100 * v / total:.1f}%)",
                va="center", fontsize=8, color=THEME["fg"])
    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=9, color=THEME["fg"])
    ax.invert_yaxis()
    ax.set_xlim(0, total * 1.38)
    ax.set_xlabel("uJ", color=THEME["muted"], fontsize=9)

    ax2 = _style(fig.add_subplot(gs[1]),
                 "Cost of one operation (log scale)", "pJ", "")
    ops = {
        f"{stats.fmt} MAC": stats.mac_pj,
        "PE->PE hop (1 B)": stats.mac_pj * 0 + _hop_pj(stats),
        "scratchpad byte": _sram_pj(stats),
        "DRAM byte": stats.dram_pj_per_byte,
    }
    ops = {k: v for k, v in ops.items() if v > 0}
    yy = np.arange(len(ops))
    cols = [THEME["good"], THEME["cyan"], THEME["warn"], THEME["bad"]]
    ax2.barh(yy, list(ops.values()), color=cols[:len(ops)], height=0.62,
             zorder=3)
    for i, (k, v) in enumerate(ops.items()):
        ax2.text(v * 1.15, i, f"{v:.3g}", va="center", fontsize=8,
                 color=THEME["fg"])
    ax2.set_yticks(yy)
    ax2.set_yticklabels(list(ops), fontsize=9, color=THEME["fg"])
    ax2.invert_yaxis()
    ax2.set_xscale("log")
    ratio = stats.dram_pj_per_byte / max(stats.mac_pj, 1e-12)
    ax2.text(0.5, -0.22, f"one DRAM byte = {ratio:.0f} MACs",
             transform=ax2.transAxes, ha="center", fontsize=10,
             color=THEME["warn"], style="italic")
    return _save(fig, path)


def _hop_pj(stats: RunStats) -> float:
    if stats.energy is None:
        return 0.0
    hops = stats.hops_a + stats.hops_b
    return (stats.energy.pe_wires / max(hops + stats.hops_psum, 1))


def _sram_pj(stats: RunStats) -> float:
    if stats.energy is None or not stats.sram_bytes:
        return 0.0
    return stats.energy.sram / stats.sram_bytes


def plot_spacetime(frames: Sequence[Frame], stats: RunStats,
                   path: Optional[str] = None):
    """PE index vs cycle -- the systolic wave, drawn flat.

    Each diagonal stripe is one operand sweeping across the mesh. The slope is
    literally the propagation delay; the width is the tile depth; the gaps are
    pipeline fill and drain. If you only ever look at one plot to understand
    what a systolic array *is*, look at this one.
    """
    if not frames:
        raise ValueError("no frames recorded")
    rows, cols = frames[0].active.shape
    act = np.array([f.active.reshape(-1) for f in frames], dtype=float).T
    cycles = [f.cycle for f in frames]

    fig = _fig(12.5, 6.2)
    ax = _style(fig.add_subplot(111),
                f"Space-time activity  --  {rows}x{cols} {stats.dataflow}",
                "cycle", "PE index  (row-major)")
    ax.imshow(act, aspect="auto", cmap="inferno", interpolation="nearest",
              origin="lower",
              extent=[cycles[0], cycles[-1] + 1, 0, rows * cols])
    for r in range(1, rows):
        ax.axhline(r * cols, color=THEME["bg"], linewidth=0.4, alpha=0.5)

    phases = [f.phase for f in frames]
    for ph, colour in (("load", THEME["violet"]), ("drain", THEME["cyan"])):
        spans = _spans(phases, ph)
        for a, b in spans:
            ax.axvspan(cycles[a], cycles[min(b, len(cycles) - 1)] + 1,
                       color=colour, alpha=0.18, zorder=4)
    ax.text(0.995, 1.02, "bright = PE performed a MAC that cycle",
            transform=ax.transAxes, ha="right", fontsize=8,
            color=THEME["muted"])
    return _save(fig, path)


def _spans(seq, value):
    out, start = [], None
    for i, v in enumerate(seq):
        if v == value and start is None:
            start = i
        elif v != value and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(seq) - 1))
    return out


def plot_timeline(frames: Sequence[Frame], stats: RunStats,
                  path: Optional[str] = None):
    """Profiler-style trace: phase bands plus the utilization signal."""
    if not frames:
        raise ValueError("no frames recorded")
    rows, cols = frames[0].active.shape
    cycles = np.array([f.cycle for f in frames], dtype=float)
    util = np.array([f.active.sum() for f in frames]) / (rows * cols) * 100
    phases = [f.phase for f in frames]

    fig = _fig(12.5, 5.4)
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 4], hspace=0.08,
                          left=0.07, right=0.97, top=0.88, bottom=0.12)

    axp = fig.add_subplot(gs[0])
    axp.set_facecolor(THEME["bg"])
    colours = {"load": THEME["violet"], "compute": THEME["good"],
               "drain": THEME["cyan"]}
    for ph, colour in colours.items():
        for a, b in _spans(phases, ph):
            axp.axvspan(cycles[a], cycles[min(b, len(cycles) - 1)] + 1,
                        color=colour, alpha=0.85)
    axp.set_yticks([])
    axp.set_xlim(cycles[0], cycles[-1] + 1)
    axp.set_xticks([])
    for s in axp.spines.values():
        s.set_color(THEME["edge"])
    axp.set_ylabel("phase", color=THEME["muted"], fontsize=8, rotation=0,
                   ha="right", va="center")
    handles = [__import__("matplotlib").patches.Patch(color=c, label=p)
               for p, c in colours.items()]
    leg = axp.legend(handles=handles, ncol=3, fontsize=8, loc="upper right",
                     framealpha=0.15, bbox_to_anchor=(1.0, 2.1))
    for t in leg.get_texts():
        t.set_color(THEME["fg"])

    ax = _style(fig.add_subplot(gs[1]), "", "cycle", "PEs active (%)")
    ax.fill_between(cycles, 0, util, color=THEME["good"], alpha=0.25, zorder=3)
    ax.plot(cycles, util, color=THEME["good"], linewidth=1.3, zorder=4)
    ax.axhline(util.mean(), color=THEME["bad"], linestyle="--", linewidth=1,
               zorder=5)
    ax.text(cycles[-1], util.mean(), f"  mean {util.mean():.1f}%",
            color=THEME["bad"], fontsize=8, va="center")
    ax.set_xlim(cycles[0], cycles[-1] + 1)
    ax.set_ylim(0, 105)
    fig.suptitle(f"Execution timeline  --  {stats.rows}x{stats.cols} "
                 f"{stats.dataflow} {stats.fmt}",
                 color=THEME["fg"], fontsize=11, y=0.965)
    return _save(fig, path)


def plot_pe_waveform(frames: Sequence[Frame], row: int = 0, col: int = 0,
                     path: Optional[str] = None, max_cycles: int = 120):
    """A waveform viewer for one PE, the way you would read it in GTKWave.

    Four traces: the activation arriving from the west, the value arriving from
    the north, the accumulator, and the MAC enable. Line them up and the skew
    stops being algebra -- you can see the operands arrive together.
    """
    frames = list(frames)[:max_cycles]
    if not frames:
        raise ValueError("no frames recorded")
    cyc = np.array([f.cycle for f in frames], dtype=float)
    a_in = np.array([f.a_in[row, col] for f in frames])
    b_in = np.array([f.b_in[row, col] for f in frames])
    psum = np.array([f.psum[row, col] for f in frames])
    act = np.array([f.active[row, col] for f in frames], dtype=float)

    fig = _fig(12.5, 6.0)
    gs = fig.add_gridspec(4, 1, hspace=0.16, left=0.09, right=0.97,
                          top=0.88, bottom=0.10)
    traces = [
        ("in_a (west)", a_in, THEME["accent"], False),
        ("in_b / psum (north)", b_in, THEME["warn"], False),
        ("accumulator", psum, THEME["violet"], False),
        ("mac_enable", act, THEME["good"], True),
    ]
    for i, (name, sig, colour, digital) in enumerate(traces):
        ax = _style(fig.add_subplot(gs[i]), "", "cycle" if i == 3 else "", "")
        if digital:
            ax.step(cyc, sig, where="post", color=colour, linewidth=1.6)
            ax.fill_between(cyc, 0, sig, step="post", color=colour, alpha=0.3)
            ax.set_ylim(-0.2, 1.3)
            ax.set_yticks([0, 1])
        else:
            valid = np.isfinite(sig)
            ax.step(cyc, np.nan_to_num(sig), where="post", color=colour,
                    linewidth=1.4)
            ax.scatter(cyc[valid], sig[valid], s=14, color=colour, zorder=5)
            for x, v in zip(cyc[valid], sig[valid]):
                if len(cyc) <= 40:
                    ax.annotate(f"{v:.1f}", (x, v), fontsize=6.5,
                                color=THEME["muted"], xytext=(0, 4),
                                textcoords="offset points", ha="center")
        ax.set_ylabel(name, color=THEME["fg"], fontsize=8.5, rotation=0,
                      ha="right", va="center", labelpad=8)
        ax.set_xlim(cyc[0], cyc[-1])
        if i < 3:
            ax.set_xticklabels([])
    fig.suptitle(f"PE({row},{col}) waveform  --  operands meeting in time",
                 color=THEME["fg"], fontsize=11, y=0.955)
    return _save(fig, path)


def plot_pareto(results, path: Optional[str] = None,
                x: str = "energy", y: str = "cycles"):
    """Design space scatter with the non-dominated front joined up."""
    from .explore import pareto_front

    front = pareto_front(results, (y, x))
    front_ids = {id(r) for r in front}

    fig = _fig(10.5, 6.5)
    labels = {"cycles": "cycles (lower is better)",
              "energy": "energy uJ (lower is better)",
              "area": "area mm2 (lower is better)",
              "error": "relative error"}
    ax = _style(fig.add_subplot(111), "Design space", labels.get(x, x),
                labels.get(y, y))

    xs = [r.objective(x) for r in results]
    ys = [r.objective(y) for r in results]
    sizes = [30 + 900 * r.area_mm2 / max(1e-9, max(r2.area_mm2 for r2 in results))
             for r in results]
    ax.scatter(xs, ys, s=sizes, c=THEME["muted"], alpha=0.35,
               edgecolors="none", zorder=3, label="dominated")

    fx = [r.objective(x) for r in front]
    fy = [r.objective(y) for r in front]
    order = np.argsort(fx)
    ax.plot(np.array(fx)[order], np.array(fy)[order], color=THEME["good"],
            linewidth=1.4, alpha=0.7, zorder=4)
    ax.scatter(fx, fy, s=[sizes[results.index(r)] for r in front],
               c=THEME["good"], edgecolors=THEME["bg"], linewidths=1.2,
               zorder=6, label="Pareto front")
    for r in front:
        ax.annotate(r.label, (r.objective(x), r.objective(y)), fontsize=7.5,
                    color=THEME["fg"], xytext=(6, 6),
                    textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    leg = ax.legend(fontsize=8, framealpha=0.15, loc="upper right")
    for t in leg.get_texts():
        t.set_color(THEME["fg"])
    ax.text(0.01, 0.01, "marker size = die area", transform=ax.transAxes,
            fontsize=8, color=THEME["muted"], style="italic")
    return _save(fig, path)


def plot_dataflow_comparison(runs: Sequence[RunStats],
                             path: Optional[str] = None):
    """Grouped bars: cycles, utilization, energy and data movement side by side."""
    fig = _fig(12.5, 5.6)
    gs = fig.add_gridspec(1, 4, wspace=0.42, left=0.06, right=0.98,
                          top=0.84, bottom=0.14)
    names = [f"{r.dataflow}" for r in runs]
    xpos = np.arange(len(runs))

    panels = [
        ("cycles", [r.total_cycles for r in runs], THEME["accent"], "{:,.0f}"),
        ("utilization %", [100 * r.utilization for r in runs], THEME["good"],
         "{:.1f}"),
        ("energy uJ", [(r.energy.total / 1e6 if r.energy else 0) for r in runs],
         THEME["warn"], "{:.3f}"),
        ("PE-to-PE bytes", [r.bytes_on_wire for r in runs], THEME["violet"],
         "{:,.0f}"),
    ]
    for i, (title, vals, colour, fmt) in enumerate(panels):
        ax = _style(fig.add_subplot(gs[i]), title, "", "")
        ax.bar(xpos, vals, color=colour, width=0.62, zorder=3)
        top = max(vals) if max(vals) else 1
        for xp, v in zip(xpos, vals):
            ax.text(xp, v + top * 0.03, fmt.format(v), ha="center",
                    fontsize=8, color=THEME["fg"])
        ax.set_xticks(xpos)
        ax.set_xticklabels(names, fontsize=9, color=THEME["fg"])
        ax.set_ylim(0, top * 1.22)
    head = runs[0]
    m, k, n = head.shape
    fig.suptitle(f"Dataflow comparison  --  ({m}x{k}) @ ({k}x{n}) on "
                 f"{head.rows}x{head.cols}, {head.fmt}",
                 color=THEME["fg"], fontsize=11, y=0.955)
    return _save(fig, path)


# ---------------------------------------------------------------------------

def save_all(stats: RunStats, frames: Optional[Sequence[Frame]] = None,
             outdir: str = "docs", prefix: str = "") -> List[str]:
    """Write every plot that this run has the data for."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    os.makedirs(outdir, exist_ok=True)
    written = []

    def emit(name, fn):
        path = os.path.join(outdir, f"{prefix}{name}.png")
        try:
            fig = fn(path)
            plt.close(fig)
            written.append(path)
        except (ValueError, IndexError):
            pass   # run simply lacks the data for this one

    emit("waterfall", lambda p: plot_waterfall(stats, p))
    if stats.energy is not None:
        emit("energy", lambda p: plot_energy(stats, p))
    if stats.dram_bytes:
        emit("roofline", lambda p: plot_roofline([stats], p))
    if frames:
        emit("spacetime", lambda p: plot_spacetime(frames, stats, p))
        emit("timeline", lambda p: plot_timeline(frames, stats, p))
        emit("waveform", lambda p: plot_pe_waveform(frames, 1, 1, p))
    return written
