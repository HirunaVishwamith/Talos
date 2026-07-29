"""The bottleneck advisor: read the stats, say what is actually wrong.

A report full of percentages is only useful if you already know which
percentage matters.  This module encodes the reasoning an architect does when
they look at a profile -- find the dominant loss term, name it, and say what
knob moves it -- so the simulator teaches instead of merely measuring.

Every insight is quantified.  "You are memory bound" is a horoscope; "stalls
are 68% of your cycles, and a 64 KB scratchpad would cut DRAM traffic 3.4x" is
a work item.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .metrics import RunStats

__all__ = ["Insight", "diagnose", "advise_report"]


SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2, "good": 3}
SEVERITY_MARK = {"critical": "!!", "warning": " !", "info": " ~", "good": " +"}


@dataclass
class Insight:
    severity: str      # critical | warning | info | good
    title: str
    detail: str
    fix: str = ""
    #: fraction of the run this term is worth, for sorting
    weight: float = 0.0

    def render(self, width: int = 76) -> str:
        out = [f"  {SEVERITY_MARK[self.severity]} {self.title}"]
        out += _wrap(self.detail, width, "       ")
        if self.fix:
            out += _wrap("FIX: " + self.fix, width, "       ")
        return "\n".join(out)


def _wrap(text: str, width: int, indent: str) -> List[str]:
    words, line, out = text.split(), indent, []
    for w in words:
        if len(line) + len(w) + 1 > width and line.strip():
            out.append(line)
            line = indent + w
        else:
            line = (line + " " + w) if line.strip() else indent + w
    if line.strip():
        out.append(line)
    return out


# ---------------------------------------------------------------------------

def diagnose(stats: RunStats, *, config=None) -> List[Insight]:
    """Return insights, most costly first."""
    out: List[Insight] = []
    total = max(stats.total_cycles, 1)
    R, C = stats.rows, stats.cols
    M, K, N = stats.shape

    # -- 1. DRAM stalls ------------------------------------------------
    stall_frac = stats.stall_cycles / total
    if stall_frac > 0.10:
        without = total - stats.stall_cycles
        speedup = total / max(without, 1)
        sev = "critical" if stall_frac > 0.35 else "warning"
        out.append(Insight(
            sev, f"DRAM stalls are {100 * stall_frac:.0f}% of the run",
            f"The array waited {stats.stall_cycles:,} cycles for operands. "
            f"With infinite bandwidth this run would take {without:,} cycles "
            f"instead of {total:,} -- a {speedup:.2f}x speedup you cannot get "
            f"by touching the array at all. Arithmetic intensity is "
            f"{stats.arithmetic_intensity:.2f} FLOP/byte.",
            "Raise reuse before raising bandwidth: enlarge the scratchpad, "
            "deepen tiles so each fetch feeds more work, or drop to a "
            "narrower operand format to halve the bytes.",
            weight=stall_frac,
        ))

    # -- 2. scratchpad thrashing ---------------------------------------
    accesses = stats.sram_hits + stats.sram_misses
    if accesses and stats.dram_bytes:
        hit_rate = stats.sram_hits / accesses
        if hit_rate < 0.5:
            out.append(Insight(
                "warning", f"scratchpad hit rate is only {100 * hit_rate:.0f}%",
                f"{stats.sram_misses:,} of {accesses:,} tile fetches missed and "
                f"went to DRAM ({stats.dram_bytes:,} bytes). Tiles are being "
                f"evicted before they are reused, so the same bytes cross the "
                f"chip boundary more than once.",
                "Either grow the scratchpad until the reuse working set fits, "
                "or reorder the tile loops so a tile's reuses happen close "
                "together in time.",
                weight=0.5 * (1 - hit_rate),
            ))

    # -- 3. pipeline and tile overheads --------------------------------
    overhead = stats.load_cycles + stats.drain_cycles
    if overhead / total > 0.08:
        which = ("weight shift-in" if stats.load_cycles > stats.drain_cycles
                 else "psum drain")
        out.append(Insight(
            "warning",
            f"{100 * overhead / total:.0f}% of cycles are {which}, not compute",
            f"{overhead:,} cycles went into moving operands into or results "
            f"out of the array across {stats.tiles:,} tiles "
            f"({overhead / max(stats.tiles, 1):.0f} cycles per tile). This is "
            f"fixed cost per tile: the fewer, deeper tiles you run, the less "
            f"it matters.",
            "Deepen the tiles (--k-tile for output-stationary, --stream-tile "
            "for the streaming dataflows), or enable "
            "--double-buffer-weights to hide the load under the previous tile.",
            weight=overhead / total,
        ))

    # -- 4. array under-fill (spatial waste) ---------------------------
    if stats.mean_occupancy < 0.85:
        best_r, best_c = _suggest_aspect(stats)
        out.append(Insight(
            "critical" if stats.mean_occupancy < 0.55 else "warning",
            f"tiles fill only {100 * stats.mean_occupancy:.0f}% of the array",
            f"Averaged over the run, {100 * (1 - stats.mean_occupancy):.0f}% of "
            f"the {R}x{C} PEs never received data, because the problem "
            f"({M}x{K}x{N}) does not divide evenly into the array. Those PEs "
            f"burn leakage and contribute nothing.",
            f"An array shaped closer to {best_r}x{best_c} would fit this "
            f"problem better, or pad/batch the workload so tiles fill the "
            f"array you have.",
            weight=1 - stats.mean_occupancy,
        ))

    # -- 5. tiles too short to amortize the pipeline -------------------
    if stats.tiles:
        per_tile = stats.compute_cycles / stats.tiles
        fill = R + C - 2
        if per_tile > 0 and fill / per_tile > 0.35:
            out.append(Insight(
                "warning", "tiles are too short to amortize pipeline fill",
                f"Each tile computes for ~{per_tile:.0f} cycles but takes "
                f"{fill} cycles just to fill and flush the {R}x{C} mesh, so "
                f"~{100 * fill / per_tile:.0f}% of every tile is ramp. A "
                f"systolic array only pays for itself once the stream is long "
                f"compared with its diagonal.",
                "Run longer streams per tile, or use a smaller array -- a "
                "16x16 mesh fills in 30 cycles, a 4x4 in 6.",
                weight=0.5 * min(1.0, fill / per_tile),
            ))

    # -- 6. energy shape -----------------------------------------------
    if stats.energy is not None:
        e = stats.energy
        tot = max(e.total, 1e-12)
        if e.dram / tot > 0.40:
            out.append(Insight(
                "critical" if e.dram / tot > 0.65 else "warning",
                f"DRAM is {100 * e.dram / tot:.0f}% of the energy budget",
                f"The multipliers -- the only part doing useful work -- are "
                f"{100 * e.mac / tot:.0f}% of it. Moving a byte off-chip costs "
                f"about {stats.dram_pj_per_byte:.0f} pJ against roughly "
                f"{stats.mac_pj:.2f} pJ for a MAC, so every avoided fetch is "
                f"worth ~{stats.dram_pj_per_byte / max(stats.mac_pj, 1e-9):.0f} "
                f"multiplies.",
                "This is the reason dataflow exists. Hold whichever operand "
                "gets reused most, and grow on-chip capacity before you grow "
                "bandwidth.",
                weight=e.dram / tot,
            ))
        if e.leakage / tot > 0.25:
            out.append(Insight(
                "warning", f"leakage is {100 * e.leakage / tot:.0f}% of energy",
                f"Static power is paid per second of wall time regardless of "
                f"activity, and this run is only {100 * stats.utilization:.0f}% "
                f"utilized. An idle PE leaks just as hard as a busy one, which "
                f"is why TOPS/W tracks utilization almost linearly.",
                "Anything that raises utilization or shortens the run cuts "
                "this term directly.",
                weight=e.leakage / tot,
            ))
        if e.pe_wires / tot > 0.35:
            per_tile = R * R * C if stats.drain_cycles else R * C
            out.append(Insight(
                "warning",
                f"PE-to-PE wiring is {100 * e.pe_wires / tot:.0f}% of energy",
                f"Moving operands and partial sums between neighbours now "
                f"costs more than computing with them. On a {R}x{C} mesh a "
                f"shift-based psum drain alone is ~{per_tile:,} register "
                f"transfers per tile, and that cost grows with the *square* of "
                f"the array side while the useful work grows linearly.",
                "Drain less often (deeper K-tiles), or accept that very large "
                "output-stationary arrays pay for their own results -- which "
                "is a real reason production designs stay near 128x128.",
                weight=e.pe_wires / tot,
            ))
        if e.weight_shift / tot > 0.15:
            out.append(Insight(
                "info",
                f"the weight shift chain costs {100 * e.weight_shift / tot:.0f}%"
                " of energy",
                f"Shifting a tile through the mesh clocks every weight "
                f"register R times, so a {R}x{C} array pays {R * R * C:,} "
                f"register writes per tile load.",
                "Reuse each loaded tile for a longer stream, or switch to a "
                "broadcast weight bus (not modelled here) which trades wire "
                "energy for shift energy.",
                weight=0.5 * e.weight_shift / tot,
            ))

    # -- 7. precision headroom -----------------------------------------
    if stats.fmt == "fp32":
        out.append(Insight(
            "info", "fp32 is leaving roughly 15x MAC energy on the table",
            "An fp32 MAC costs ~4.6 pJ at 45nm against ~0.3 pJ for int8, and "
            "int8 operands are a quarter of the bytes, so DRAM traffic drops "
            "4x too. Inference has run at int8 for a decade for exactly this "
            "reason.",
            "Try --fmt int8 or --fmt bf16 and compare both the energy report "
            "and the accuracy line.",
            weight=0.15,
        ))

    # -- 8. sparsity ---------------------------------------------------
    if stats.operand_sparsity > 0.20 and not stats.zero_skip_enabled:
        out.append(Insight(
            "info",
            f"{100 * stats.operand_sparsity:.0f}% of operands are zero and you "
            "are multiplying them anyway",
            "Gating the multiplier on a zero operand would save that fraction "
            "of MAC energy. It will not save a single cycle, because the "
            "systolic schedule is static -- the PE still gets clocked.",
            "Add --zero-skip for the energy win. Turning sparsity into *time* "
            "needs a structured pattern (2:4) and a schedule that skips.",
            weight=0.3 * stats.operand_sparsity,
        ))

    # -- 9. dataflow fit ------------------------------------------------
    hint = _dataflow_hint(stats)
    if hint:
        out.append(hint)

    # -- 10. credit where due -------------------------------------------
    if stats.utilization > 0.70:
        out.append(Insight(
            "good", f"{100 * stats.utilization:.0f}% utilization is a good fit",
            f"The array retired {stats.macs_per_cycle:.1f} of a possible "
            f"{stats.peak_macs_per_cycle} MACs per cycle. Most real workloads "
            f"on real accelerators land well below this.",
            weight=0.0,
        ))

    out.sort(key=lambda i: (SEVERITY_ORDER[i.severity], -i.weight))
    return out


def _suggest_aspect(stats: RunStats):
    """Pick the array aspect ratio that would waste the least on this shape."""
    M, K, N = stats.shape
    budget = stats.rows * stats.cols
    if stats.dataflow == "os":
        want_r, want_c = M, N
    elif stats.dataflow == "ws":
        want_r, want_c = K, N
    else:
        want_r, want_c = K, M

    best, best_score = (stats.rows, stats.cols), -1.0
    r = 1
    while r <= budget:
        c = budget // r
        if r * c == budget:
            score = min(want_r / r, 1.0) * min(want_c / c, 1.0)
            # prefer shapes the problem divides into cleanly
            score *= (1.0 if want_r % r == 0 else 0.85)
            score *= (1.0 if want_c % c == 0 else 0.85)
            if score > best_score:
                best, best_score = (r, c), score
        r *= 2
    return best


def _dataflow_hint(stats: RunStats) -> Optional[Insight]:
    M, K, N = stats.shape
    df = stats.dataflow
    if K > 4 * max(M, N) and df != "os":
        return Insight(
            "info", "this shape favours output-stationary",
            f"K={K} dwarfs M={M} and N={N}. Output-stationary is the only "
            f"dataflow here that folds K entirely inside the PEs, so it never "
            f"has to accumulate K-tiles on the host.",
            "Try --dataflow os.", weight=0.25)
    if M > 4 * max(K, N) and df != "ws":
        return Insight(
            "info", "this shape favours weight-stationary",
            f"M={M} dwarfs K={K} and N={N}, so one loaded weight tile can feed "
            f"a very long activation stream and the load cost vanishes into "
            f"the noise. That is the batched-inference case TPUv1 was built "
            f"around.",
            "Try --dataflow ws.", weight=0.25)
    if N > 4 * max(M, K) and df != "is":
        return Insight(
            "info", "this shape favours input-stationary",
            f"N={N} dwarfs M={M} and K={K}: a small activation tile gets hit "
            f"by a long stream of weight columns. That is the one-query, "
            f"many-keys shape.",
            "Try --dataflow is.", weight=0.25)
    return None


# ---------------------------------------------------------------------------

def advise_report(stats: RunStats, config=None) -> str:
    insights = diagnose(stats, config=config)
    lines = ["", "=" * 78,
             "  BOTTLENECK ANALYSIS", "=" * 78, ""]
    lines.append(stats.waterfall_report())
    lines.append("")
    if not insights:
        lines.append("  nothing worth flagging -- this configuration is well matched.")
    for ins in insights:
        lines.append(ins.render())
        lines.append("")
    lines.append("=" * 78)
    return "\n".join(lines)
