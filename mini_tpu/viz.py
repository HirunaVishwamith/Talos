"""Live visualization -- watching the array pump data.

Two backends over the same frame stream:

* :class:`Dashboard` -- a matplotlib "cockpit".  The PE grid with decaying
  activity trails so the wavefront leaves a wake, operands visibly entering
  from the west and north, a phase-banded utilization history, cumulative work
  against the peak the array could have done, the energy split, and a scrubbing
  playhead over the phase timeline.
* :func:`play_terminal` -- 24-bit colour in the terminal.  No display server,
  which makes it the one that always works over ssh.

Both consume the ``Frame`` objects the array recorded, so the picture is the
simulated state at that cycle.  Nothing is re-derived, smoothed or faked.

For static analysis figures (roofline, waterfall, space-time, waveforms) see
:mod:`mini_tpu.plots` -- animations explain *mechanism*, those explain results.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from typing import List, Optional, Sequence

import numpy as np

from .array import Dataflow, Frame
from .metrics import RunStats

__all__ = ["Dashboard", "play_terminal", "animate", "PHASE_COLOURS"]


PHASE_COLOURS = {
    "load": "#bc8cff",
    "compute": "#39d353",
    "drain": "#39c5cf",
}

BG = "#0d1117"
PANEL = "#161b22"
GRID = "#21262d"
EDGE = "#30363d"
FG = "#e6edf3"
MUTED = "#8b949e"


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------

def _heat_series(frames: Sequence[Frame], dataflow: str):
    """What to colour the PEs by, and whether that frame is a weight load.

    Output-stationary keeps the partial sum inside the PE, so the accumulator
    itself is the story -- you watch the answer fill in.  The streaming
    dataflows hold nothing, so we colour by the partial sum passing *through*,
    which renders as a wavefront sweeping south.  During a weight load neither
    exists yet, so we show the resident operand shifting down instead --
    otherwise the load looks like dead air rather than the real cost it is.
    """
    is_os = dataflow == Dataflow.OUTPUT_STATIONARY.value
    heat, load = [], []
    for f in frames:
        if f.phase == "load":
            heat.append(np.nan_to_num(f.weight))
            load.append(True)
        else:
            heat.append(f.psum if is_os else np.nan_to_num(f.b_in))
            load.append(False)
    return heat, load


def _robust_max(arrays: Sequence[np.ndarray]) -> float:
    vals = np.abs(np.concatenate([np.asarray(a).ravel() for a in arrays])) \
        if arrays else np.zeros(1)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 1.0
    v = float(np.percentile(vals, 99.0))
    return v if v > 1e-12 else 1.0


def _subsample(frames: Sequence[Frame], stride: int) -> List[Frame]:
    if stride <= 1:
        return list(frames)
    keep = list(frames[::stride])
    if frames and keep[-1] is not frames[-1]:
        keep.append(frames[-1])
    return keep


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


# ---------------------------------------------------------------------------
# matplotlib cockpit
# ---------------------------------------------------------------------------

class Dashboard:
    """Animated cockpit view of a recorded run.

    Parameters
    ----------
    frames, stats:
        Captured by :class:`~mini_tpu.host.HostController` with
        ``TPUConfig(record=True)``.
    stride:
        Show every Nth cycle.  Long runs are unwatchable otherwise.
    trail:
        Decay factor for the activity wake, 0 (off) to ~0.9 (long comet tails).
        The wake is what makes the systolic wavefront legible at speed.
    """

    def __init__(
        self,
        frames: Sequence[Frame],
        stats: RunStats,
        *,
        stride: int = 1,
        interval_ms: int = 90,
        show_values: Optional[bool] = None,
        cmap: str = "magma",
        trail: float = 0.62,
    ):
        if not frames:
            raise ValueError(
                "no frames recorded -- construct the host with "
                "TPUConfig(record=True)"
            )
        self.frames = _subsample(frames, stride)
        self.stats = stats
        self.interval_ms = interval_ms
        self.cmap = cmap
        self.trail_decay = float(np.clip(trail, 0.0, 0.95))
        self.rows, self.cols = frames[0].active.shape
        self.heat, self.is_load = _heat_series(self.frames, stats.dataflow)
        self.vmax = _robust_max(
            [h for h, l in zip(self.heat, self.is_load) if not l] or self.heat)
        self.vmax_load = _robust_max(
            [h for h, l in zip(self.heat, self.is_load) if l] or [np.zeros(1)])
        self.show_values = (
            show_values if show_values is not None
            else self.rows * self.cols <= 144
        )
        self._fig = None
        self._precompute()

    # -- precomputation --------------------------------------------------

    def _precompute(self):
        n = len(self.frames)
        self.cyc = np.array([f.cycle for f in self.frames], dtype=float)
        self.active = np.array([f.active.sum() for f in self.frames],
                               dtype=float)
        self.util_pct = 100.0 * self.active / (self.rows * self.cols)
        self.cum_macs = np.cumsum(self.active)
        self.peak_macs = (self.cyc - self.cyc[0] + 1) * self.rows * self.cols
        self.phases = [f.phase for f in self.frames]

        # activity wake: exponential decay of "was this PE busy recently"
        trails = np.zeros((n, self.rows, self.cols))
        acc = np.zeros((self.rows, self.cols))
        for i, f in enumerate(self.frames):
            acc = acc * self.trail_decay
            acc[f.active] = 1.0
            trails[i] = acc
        self.trails = trails

    # -- construction ----------------------------------------------------

    def _build(self):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        plt.style.use("dark_background")
        fig = plt.figure(figsize=(16.4, 9.0))
        fig.patch.set_facecolor(BG)

        outer = fig.add_gridspec(
            2, 2, width_ratios=[7.4, 6.4], height_ratios=[8.4, 1.0],
            left=0.042, right=0.978, top=0.905, bottom=0.055,
            wspace=0.16, hspace=0.20,
        )
        left = outer[0, 0].subgridspec(2, 2, width_ratios=[0.45, 8],
                                       height_ratios=[0.45, 8],
                                       wspace=0.04, hspace=0.05)
        ax_north = fig.add_subplot(left[0, 1])
        ax_west = fig.add_subplot(left[1, 0])
        ax_grid = fig.add_subplot(left[1, 1])

        right = outer[0, 1].subgridspec(3, 2, height_ratios=[3.0, 3.0, 3.4],
                                        hspace=0.52, wspace=0.22)
        ax_util = fig.add_subplot(right[0, :])
        ax_macs = fig.add_subplot(right[1, :])
        ax_energy = fig.add_subplot(right[2, 0])
        ax_info = fig.add_subplot(right[2, 1])
        ax_tl = fig.add_subplot(outer[1, :])

        # ---------------- PE grid ----------------
        img = ax_grid.imshow(np.zeros((self.rows, self.cols)), cmap=self.cmap,
                             vmin=0, vmax=self.vmax, interpolation="nearest",
                             origin="upper", zorder=2)
        # RGBA overlay carrying the activity wake
        wake = ax_grid.imshow(np.zeros((self.rows, self.cols, 4)),
                              interpolation="nearest", origin="upper", zorder=3)
        ax_grid.set_xticks(range(self.cols))
        ax_grid.set_yticks(range(self.rows))
        ax_grid.set_xticks(np.arange(-0.5, self.cols, 1), minor=True)
        ax_grid.set_yticks(np.arange(-0.5, self.rows, 1), minor=True)
        ax_grid.grid(which="minor", color=EDGE, linewidth=0.8)
        ax_grid.tick_params(which="minor", length=0)
        ax_grid.tick_params(colors=MUTED, labelsize=7)
        ax_grid.set_xlabel("PE column  ->  operands flow east", fontsize=8,
                           color=MUTED)
        ax_grid.set_ylabel("PE row  ->  flow south", fontsize=8, color=MUTED)
        # Inside the axes with its own backing box: the strips above and the
        # timeline below both move with the figure size, so anything placed in
        # the gaps eventually collides with one of them.
        heat_label = ax_grid.text(
            0.012, 0.985, "", transform=ax_grid.transAxes, fontsize=7.6,
            color="#a5d6ff", ha="left", va="top", zorder=9,
            bbox=dict(facecolor=BG, edgecolor=EDGE, alpha=0.82,
                      boxstyle="round,pad=0.32", linewidth=0.6))

        rects = []
        for i in range(self.rows):
            row = []
            for j in range(self.cols):
                r = Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                              edgecolor="#7ee787", linewidth=1.9,
                              visible=False, zorder=6)
                ax_grid.add_patch(r)
                row.append(r)
            rects.append(row)

        sc_a = ax_grid.scatter([], [], s=52, marker=">", c="#58a6ff",
                               edgecolors=BG, linewidths=0.5, zorder=7)
        sc_b = ax_grid.scatter([], [], s=52, marker="v", c="#ffa657",
                               edgecolors=BG, linewidths=0.5, zorder=7)

        texts = []
        if self.show_values:
            for i in range(self.rows):
                texts.append([
                    ax_grid.text(j, i, "", ha="center", va="center",
                                 fontsize=6.2, color=FG, zorder=8)
                    for j in range(self.cols)
                ])

        # ---------------- edge strips ----------------
        blues = plt.get_cmap("Blues").copy()
        blues.set_bad(PANEL)
        oranges = plt.get_cmap("Oranges").copy()
        oranges.set_bad(PANEL)
        west_img = ax_west.imshow(np.ma.masked_all((self.rows, 1)), cmap=blues,
                                  vmin=0, vmax=1, interpolation="nearest",
                                  aspect="auto")
        ax_west.set_xticks([]); ax_west.set_yticks([])
        ax_west.set_ylabel("west in", fontsize=7, color="#58a6ff")
        north_img = ax_north.imshow(np.ma.masked_all((1, self.cols)),
                                    cmap=oranges, vmin=0, vmax=1,
                                    interpolation="nearest", aspect="auto")
        ax_north.set_xticks([]); ax_north.set_yticks([])
        ax_north.set_title(
            "north in: B operands"
            if self.stats.dataflow == Dataflow.OUTPUT_STATIONARY.value
            else "north in: weight shift / psum seed",
            fontsize=7, color="#ffa657", pad=3)

        # ---------------- utilization ----------------
        self._phase_bands(ax_util)
        ax_util.plot(self.cyc, self.util_pct, color=GRID, linewidth=1.0)
        (util_line,) = ax_util.plot([], [], color="#39d353", linewidth=1.7)
        util_fill = ax_util.fill_between(self.cyc[:1], 0, self.util_pct[:1],
                                         color="#39d353", alpha=0.22)
        ax_util.set_ylim(0, 105)
        ax_util.set_xlim(self.cyc[0], max(self.cyc[-1], self.cyc[0] + 1))
        ax_util.set_ylabel("PEs active (%)", fontsize=8, color=MUTED)
        ax_util.set_title("utilization over executed cycles"
                          "  (background = phase, DRAM stalls not shown)",
                          fontsize=8.5, color=FG)
        _style_axis(ax_util)
        mean_line = ax_util.axhline(self.util_pct.mean(), color="#f85149",
                                    linestyle="--", linewidth=1.0)
        _legend(ax_util, [mean_line], [f"mean {self.util_pct.mean():.1f}%"],
                loc="upper right")

        # ---------------- cumulative work ----------------
        ax_macs.plot(self.cyc, self.peak_macs, color="#f85149",
                     linestyle="--", linewidth=1.2, label="peak (100% util)")
        ax_macs.plot(self.cyc, self.cum_macs, color=GRID, linewidth=1.0)
        (mac_line,) = ax_macs.plot([], [], color="#58a6ff", linewidth=1.9,
                                   label="achieved")
        gap_fill = [None]
        ax_macs.set_xlim(self.cyc[0], max(self.cyc[-1], self.cyc[0] + 1))
        ax_macs.set_ylim(0, max(self.peak_macs[-1], 1) * 1.05)
        ax_macs.set_ylabel("cumulative MACs", fontsize=8, color=MUTED)
        ax_macs.set_title("work done vs. what the array could have done",
                          fontsize=9, color=FG)
        _legend(ax_macs, *ax_macs.get_legend_handles_labels(), loc="upper left")
        _style_axis(ax_macs)

        # ---------------- energy ----------------
        self._energy_panel(ax_energy)

        # ---------------- info ----------------
        ax_info.axis("off")
        info = ax_info.text(0.0, 1.0, "", transform=ax_info.transAxes,
                            va="top", ha="left", fontsize=8.4,
                            family="monospace", color=FG)

        # ---------------- timeline ----------------
        self._phase_bands(ax_tl, alpha=0.85, full=True)
        ax_tl.set_xlim(self.cyc[0], self.cyc[-1] + 1)
        ax_tl.set_ylim(0, 1)
        ax_tl.set_yticks([])
        ax_tl.tick_params(colors=MUTED, labelsize=7)
        for s in ax_tl.spines.values():
            s.set_color(EDGE)
        ax_tl.set_xlabel("cycle", fontsize=8, color=MUTED)
        playhead = ax_tl.axvline(self.cyc[0], color="#ffffff", linewidth=1.6,
                                 zorder=10)
        head_txt = ax_tl.text(self.cyc[0], 1.06, "", color=FG, fontsize=7.5,
                              ha="center", va="bottom")
        # Name the bands in place: a legend anchored outside a 1-unit-tall
        # strip lands in whatever panel happens to be above it.
        span_cycles = max(self.cyc[-1] - self.cyc[0], 1)
        for phase in PHASE_COLOURS:
            for a, b in _spans(self.phases, phase):
                lo, hi = self.cyc[a], self.cyc[min(b + 1, len(self.cyc) - 1)]
                if hi - lo < span_cycles * 0.045:
                    continue
                ax_tl.text((lo + hi) / 2, 0.5, phase, ha="center",
                           va="center", fontsize=7.5, color=BG,
                           fontweight="bold", zorder=8)

        m, k, nn = self.stats.shape
        fig.suptitle(
            f"Mini-TPU   {self.rows}x{self.cols} systolic array   "
            f"dataflow={self.stats.dataflow.upper()}   {self.stats.fmt}"
            f"   {self.stats.node}   ({m}x{k}) @ ({k}x{nn})",
            fontsize=13.5, color=FG, y=0.972)

        self._fig = fig
        self._artists = dict(
            img=img, wake=wake, rects=rects, sc_a=sc_a, sc_b=sc_b,
            texts=texts, heat_label=heat_label, west=west_img,
            north=north_img, util_line=util_line, util_fill=util_fill,
            mac_line=mac_line, gap_fill=gap_fill, info=info,
            playhead=playhead, head_txt=head_txt,
            ax_util=ax_util, ax_macs=ax_macs,
        )
        return fig

    def _phase_bands(self, ax, alpha: float = 0.13, full: bool = False):
        for phase, colour in PHASE_COLOURS.items():
            for a, b in _spans(self.phases, phase):
                ax.axvspan(self.cyc[a],
                           self.cyc[min(b + 1, len(self.cyc) - 1)]
                           + (1 if b == len(self.cyc) - 1 else 0),
                           color=colour, alpha=alpha, zorder=1 if not full else 2,
                           linewidth=0)

    def _energy_panel(self, ax):
        _style_axis(ax)
        e = self.stats.energy
        if e is None or e.total <= 0:
            ax.axis("off")
            ax.text(0.5, 0.5, "no energy model", ha="center", va="center",
                    color=MUTED, fontsize=9, transform=ax.transAxes)
            return
        comps = [(n, v) for n, v in e.components().items() if v > 0]
        comps.sort(key=lambda kv: -kv[1])
        palette = ["#f85149", "#ffa657", "#58a6ff", "#39d353", "#bc8cff",
                   "#39c5cf", "#6e7681"]
        left = 0.0
        total = e.total
        for i, (name, val) in enumerate(comps):
            pct = val / total * 100
            ax.barh([0], [pct], left=left, color=palette[i % len(palette)],
                    height=0.55, zorder=3)
            if pct >= 7:
                ax.text(left + pct / 2, 0, f"{name}\n{pct:.0f}%", ha="center",
                        va="center", fontsize=6.8, color=BG,
                        fontweight="bold", zorder=4)
            elif pct >= 2:
                ax.text(left + pct / 2, 0.42, f"{pct:.0f}%", ha="center",
                        va="bottom", fontsize=6.2,
                        color=palette[i % len(palette)], zorder=4)
            left += pct
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.5, 0.5)
        ax.set_yticks([])
        ax.set_xlabel("% of run energy", fontsize=7.5, color=MUTED)
        ax.set_title(f"energy: {total / 1e6:.3f} uJ  ->  "
                     f"{self.stats.achieved_tops_per_w:.3f} TOPS/W",
                     fontsize=9, color=FG)
        biggest = comps[0]
        ax.text(0.5, -0.62, f"dominated by {biggest[0]}"
                f"  ({100 * biggest[1] / total:.0f}% of {total / 1e6:.3f} uJ)",
                transform=ax.transAxes, ha="center", fontsize=7.2,
                color=MUTED, style="italic")

    # -- per-frame update ------------------------------------------------

    def _update(self, idx: int):
        f = self.frames[idx]
        a = self._artists
        vmax = self.vmax_load if self.is_load[idx] else self.vmax

        a["img"].set_data(np.abs(self.heat[idx]))
        a["img"].set_clim(0, vmax)
        a["heat_label"].set_text(_HEAT_LABEL[
            "load" if self.is_load[idx]
            else ("psum" if self.stats.dataflow == "os" else "flow")])

        # activity wake, drawn as translucent green over the heat
        t = self.trails[idx]
        rgba = np.zeros((self.rows, self.cols, 4))
        rgba[..., 0] = 0.22
        rgba[..., 1] = 0.90
        rgba[..., 2] = 0.36
        rgba[..., 3] = np.clip(t, 0, 1) * 0.42
        a["wake"].set_data(rgba)

        for i in range(self.rows):
            for j in range(self.cols):
                a["rects"][i][j].set_visible(bool(f.active[i, j]))

        ys, xs = np.nonzero(np.isfinite(f.a_in))
        a["sc_a"].set_offsets(np.column_stack([xs - 0.34, ys]) if len(xs)
                              else np.empty((0, 2)))
        ys, xs = np.nonzero(np.isfinite(f.b_in))
        a["sc_b"].set_offsets(np.column_stack([xs, ys - 0.34]) if len(xs)
                              else np.empty((0, 2)))

        if self.show_values:
            heat = self.heat[idx]
            for i in range(self.rows):
                for j in range(self.cols):
                    v = heat[i, j]
                    tx = a["texts"][i][j]
                    tx.set_text(_fmt(v) if abs(v) > 1e-9 else "")
                    tx.set_color(BG if abs(v) > 0.62 * vmax else FG)

        w = np.ma.masked_invalid(np.abs(f.west_inject)).reshape(-1, 1)
        nv = np.ma.masked_invalid(np.abs(f.north_inject)).reshape(1, -1)
        a["west"].set_data(w)
        a["west"].set_clim(0, max(float(w.max()) if w.count() else 0.0, 1e-9))
        a["north"].set_data(nv)
        a["north"].set_clim(0, max(float(nv.max()) if nv.count() else 0.0, 1e-9))

        a["util_line"].set_data(self.cyc[:idx + 1], self.util_pct[:idx + 1])
        if a["util_fill"] is not None:
            a["util_fill"].remove()
        a["util_fill"] = a["ax_util"].fill_between(
            self.cyc[:idx + 1], 0, self.util_pct[:idx + 1],
            color="#39d353", alpha=0.22, zorder=3)

        a["mac_line"].set_data(self.cyc[:idx + 1], self.cum_macs[:idx + 1])
        if a["gap_fill"][0] is not None:
            a["gap_fill"][0].remove()
        a["gap_fill"][0] = a["ax_macs"].fill_between(
            self.cyc[:idx + 1], self.cum_macs[:idx + 1],
            self.peak_macs[:idx + 1], color="#f85149", alpha=0.13, zorder=2)

        a["playhead"].set_xdata([f.cycle, f.cycle])
        a["head_txt"].set_position((f.cycle, 1.06))
        a["head_txt"].set_text(f"{f.phase} @ {f.cycle:,}")

        done = int(self.cum_macs[idx])
        possible = int((f.cycle - self.cyc[0] + 1) * self.rows * self.cols)
        st = self.stats
        a["info"].set_text(
            f"cycle      {f.cycle:>9,} / {st.total_cycles:,}\n"
            f"tile       {f.tile:>9,} / {st.tiles:,}\n"
            f"phase      {f.phase:>9}\n"
            f"active PE  {int(f.active.sum()):>9} / {self.rows * self.cols}"
            f"  ({100 * f.active.sum() / (self.rows * self.cols):.0f}%)\n"
            f"MACs       {done:>9,} / {possible:,}\n"
            f"\n"
            f"util+stall {100 * st.utilization:>8.1f}%\n"
            f"occupancy  {100 * st.mean_occupancy:>8.1f}%\n"
            f"stall      {st.stall_cycles:>9,} cyc\n"
            f"achieved   {st.achieved_tops:>9.4f} TOPS\n"
            f"peak       {st.peak_tops:>9.4f} TOPS\n"
            f"efficiency {st.achieved_tops_per_w:>9.3f} TOPS/W\n"
            f"area       {st.area.total_mm2 if st.area else 0:>9.4f} mm2"
        )
        return []

    # -- drivers ----------------------------------------------------------

    def animate(self, repeat: bool = True):
        from matplotlib.animation import FuncAnimation

        fig = self._build()
        anim = FuncAnimation(fig, self._update, frames=len(self.frames),
                             interval=self.interval_ms, blit=False,
                             repeat=repeat)
        self._anim = anim
        return anim

    def show(self, repeat: bool = True):
        import matplotlib.pyplot as plt
        anim = self.animate(repeat=repeat)
        plt.show()
        return anim

    def save(self, path: str, fps: int = 12, dpi: int = 100):
        import matplotlib
        matplotlib.use("Agg", force=True)
        anim = self.animate(repeat=False)
        ext = os.path.splitext(path)[1].lower()
        if ext == ".gif":
            writer = "pillow"
        elif shutil.which("ffmpeg"):
            writer = "ffmpeg"
        else:
            raise RuntimeError(
                f"saving {ext} needs ffmpeg on PATH; use a .gif path instead")
        anim.save(path, writer=writer, fps=fps, dpi=dpi,
                  savefig_kwargs={"facecolor": BG})
        return path

    def save_still(self, path: str, index: int = -1, dpi: int = 120):
        import matplotlib
        matplotlib.use("Agg", force=True)
        fig = self._build()
        self._update(index % len(self.frames))
        fig.savefig(path, dpi=dpi, facecolor=BG)
        return path


def _style_axis(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors=MUTED, labelsize=7)
    for s in ax.spines.values():
        s.set_color(EDGE)
    ax.grid(color=PANEL, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def _legend(ax, handles, labels, **kw):
    kw.setdefault("fontsize", 7)
    kw.setdefault("framealpha", 0.15)
    leg = ax.legend(handles, labels, **kw)
    for t in leg.get_texts():
        t.set_color(FG)
    return leg


_HEAT_LABEL = {
    "load": "cell colour = |resident weight|  (shift-in phase)",
    "psum": "cell colour = |accumulator|  -- the answer filling in",
    "flow": "cell colour = |partial sum in transit|  -- wavefront sweeping south",
}


def _fmt(v: float) -> str:
    av = abs(v)
    if av >= 1000 or (0 < av < 0.01):
        return f"{v:.0e}"
    return f"{v:.1f}"


def animate(frames, stats, **kwargs):
    """Convenience: build a dashboard and show it."""
    return Dashboard(frames, stats, **kwargs).show()


# ---------------------------------------------------------------------------
# terminal backend
# ---------------------------------------------------------------------------

def _ramp_rgb(t: float):
    """Magma-ish ramp in 24-bit colour, no matplotlib needed."""
    stops = [(0, (4, 5, 14)), (0.25, (60, 15, 90)), (0.5, (155, 42, 106)),
             (0.72, (231, 92, 68)), (0.88, (252, 165, 60)),
             (1.0, (252, 253, 191))]
    t = min(max(t, 0.0), 1.0)
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            f = (t - t0) / max(t1 - t0, 1e-9)
            return tuple(int(a + (b - a) * f) for a, b in zip(c0, c1))
    return stops[-1][1]


def play_terminal(
    frames: Sequence[Frame],
    stats: RunStats,
    *,
    fps: float = 12.0,
    stride: int = 1,
    loop: bool = False,
) -> None:
    """Animate the array in the terminal with 24-bit colour blocks.

    Cell colour is partial-sum magnitude; a cell doing a MAC this cycle is
    marked so you can watch the compute frontier sweep across the mesh.
    """
    frames = _subsample(frames, stride)
    if not frames:
        raise ValueError("no frames recorded -- use TPUConfig(record=True)")
    heat, is_load = _heat_series(frames, stats.dataflow)
    vmax_c = _robust_max([h for h, l in zip(heat, is_load) if not l] or heat)
    vmax_l = _robust_max([h for h, l in zip(heat, is_load) if l]
                         or [np.zeros(1)])
    rows, cols = frames[0].active.shape
    delay = 1.0 / max(fps, 0.1)
    width = shutil.get_terminal_size((110, 34)).columns
    out = sys.stdout
    phases = [f.phase for f in frames]

    def cell(v: float, active: bool, vmax: float) -> str:
        r, g, b = _ramp_rgb(abs(v) / vmax)
        mark = "\x1b[1;97m><\x1b[0m" if active else "  "
        return f"\x1b[48;2;{r};{g};{b}m{mark}\x1b[0m"

    def phase_bar(idx: int, w: int) -> str:
        out_s = []
        for x in range(w):
            i = int(x / max(w - 1, 1) * (len(frames) - 1))
            c = {"load": (188, 140, 255), "compute": (57, 211, 83),
                 "drain": (57, 197, 207)}.get(phases[i], (90, 90, 90))
            ch = "|" if i <= idx <= i + max(1, len(frames) // w) else " "
            out_s.append(f"\x1b[48;2;{c[0] // 2};{c[1] // 2};{c[2] // 2}m"
                         f"\x1b[97m{ch}\x1b[0m")
        return "".join(out_s)

    try:
        out.write("\x1b[?25l")
        while True:
            for idx, f in enumerate(frames):
                vmax = vmax_l if is_load[idx] else vmax_c
                h = heat[idx]
                L = [
                    f"\x1b[1mMini-TPU\x1b[0m {rows}x{cols}  "
                    f"{stats.dataflow.upper()}  {stats.fmt}  {stats.node}   "
                    f"cycle {f.cycle:,}/{stats.total_cycles:,}   "
                    f"tile {f.tile}/{stats.tiles}   \x1b[1m{f.phase}\x1b[0m",
                    "",
                    "\x1b[38;5;214m      " +
                    "".join(f"{_short(v):>2.2s}" for v in f.north_inject) +
                    "  <- north\x1b[0m",
                ]
                for i in range(rows):
                    inj = _short(f.west_inject[i])
                    row = "".join(cell(h[i, j], f.active[i, j], vmax)
                                  for j in range(cols))
                    L.append(f"\x1b[38;5;75m{inj:>3.3s}\x1b[0m > {row}")
                act = int(f.active.sum())
                bar_w = min(46, max(12, width - 46))
                filled = int(bar_w * act / (rows * cols))
                L += [
                    "",
                    f"active {act:>4}/{rows * cols}  "
                    f"[\x1b[38;5;46m{'#' * filled}\x1b[0m"
                    f"{'.' * (bar_w - filled)}]  "
                    f"run util {100 * stats.utilization:.1f}%",
                    "timeline " + phase_bar(idx, min(60, max(20, width - 20))),
                    "",
                    f"  MACs {stats.mac_ops:,}   "
                    f"{stats.macs_per_cycle:.1f}/{stats.peak_macs_per_cycle}"
                    f" MAC/cyc   "
                    f"{stats.achieved_tops_per_w:.3f} TOPS/W   "
                    f"{stats.area.total_mm2 if stats.area else 0:.4f} mm2",
                    f"  frame {idx + 1}/{len(frames)}   (ctrl-c to stop)",
                ]
                out.write("\x1b[H\x1b[2J" + "\n".join(L) + "\n")
                out.flush()
                time.sleep(delay)
            if not loop:
                break
    except KeyboardInterrupt:
        pass
    finally:
        out.write("\x1b[?25h\x1b[0m\n")
        out.flush()


def _short(v: float) -> str:
    if not np.isfinite(v):
        return "  "
    return (f"{v:.0f}"[:2] if abs(v) >= 10 else f"{v:+.0f}"[:2])
