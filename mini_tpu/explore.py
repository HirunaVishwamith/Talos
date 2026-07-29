"""Design space exploration -- the thing architects actually spend their time on.

You never get to pick "the best design".  You pick a point on a Pareto surface
and then defend it, because every axis trades against the others: a bigger
array is faster and burns more area and leaks more; int8 is cheaper and less
accurate; a deeper tile amortizes the pipeline and needs a bigger buffer.

:func:`explore` runs the cross product and :func:`pareto_front` strips out
every configuration that is beaten on *all* objectives simultaneously.  What
survives is the set of defensible answers -- usually far fewer than you expect,
and rarely the one you would have guessed.
"""

from __future__ import annotations

import itertools
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .array import Dataflow
from .datatypes import get_format
from .host import HostController, TPUConfig
from .memory import MemoryConfig
from .metrics import RunStats
from .pe import PEConfig

__all__ = ["DesignSpace", "ExploreResult", "explore", "pareto_front",
           "explore_report"]


@dataclass
class DesignSpace:
    """The cross product to sweep.  Anything left ``None`` stays at default."""

    array_shapes: Sequence[Tuple[int, int]] = ((8, 8), (16, 16), (4, 32), (32, 4))
    dataflows: Sequence[str] = ("os", "ws", "is")
    formats: Sequence[str] = ("fp32", "int8")
    tile_depths: Sequence[Optional[int]] = (None,)
    zero_skip: Sequence[bool] = (False,)
    nodes: Sequence[str] = ("7nm",)
    dram_bw: Sequence[float] = (16.0,)
    scratchpad: Sequence[int] = (64 * 1024,)
    clock_hz: float = 1e9

    def points(self) -> List[dict]:
        out = []
        for (r, c), df, fmt, td, zs, node, bw, sram in itertools.product(
            self.array_shapes, self.dataflows, self.formats, self.tile_depths,
            self.zero_skip, self.nodes, self.dram_bw, self.scratchpad,
        ):
            out.append(dict(rows=r, cols=c, dataflow=df, fmt=fmt,
                            tile_depth=td, zero_skip=zs, node=node,
                            dram_bw=bw, scratchpad=sram))
        return out


@dataclass
class ExploreResult:
    params: dict
    stats: RunStats

    @property
    def label(self) -> str:
        p = self.params
        bits = [f"{p['rows']}x{p['cols']}", p["dataflow"], p["fmt"]]
        if p.get("tile_depth"):
            bits.append(f"t{p['tile_depth']}")
        if p.get("zero_skip"):
            bits.append("zs")
        if len(set([p["node"]])) and p["node"] != "7nm":
            bits.append(p["node"])
        return " ".join(bits)

    # objectives, all "smaller is better"
    @property
    def cycles(self) -> float:
        return float(self.stats.total_cycles)

    @property
    def energy_uj(self) -> float:
        return self.stats.energy.total / 1e6 if self.stats.energy else 0.0

    @property
    def area_mm2(self) -> float:
        return self.stats.area.total_mm2 if self.stats.area else 0.0

    @property
    def error(self) -> float:
        return self.stats.rel_err

    def objective(self, name: str) -> float:
        return {
            "cycles": self.cycles,
            "energy": self.energy_uj,
            "area": self.area_mm2,
            "error": self.error,
        }[name]


# ---------------------------------------------------------------------------

def explore(
    A: np.ndarray,
    B: np.ndarray,
    space: Optional[DesignSpace] = None,
    *,
    progress: bool = True,
    on_result: Optional[Callable[[ExploreResult], None]] = None,
) -> List[ExploreResult]:
    """Run every point in ``space`` against the same problem."""
    space = space or DesignSpace()
    points = space.points()
    results: List[ExploreResult] = []
    t0 = time.perf_counter()

    for i, p in enumerate(points, 1):
        cfg = TPUConfig(
            rows=p["rows"], cols=p["cols"],
            dataflow=Dataflow(p["dataflow"]),
            fmt=get_format(p["fmt"]),
            pe=PEConfig(zero_skip=p["zero_skip"]),
            memory=MemoryConfig(
                dram_bw_bytes_per_cycle=p["dram_bw"],
                scratchpad_bytes=p["scratchpad"],
                enabled=p["dram_bw"] > 0,
            ),
            k_tile=p["tile_depth"] if p["dataflow"] == "os" else None,
            stream_tile=p["tile_depth"] if p["dataflow"] != "os" else None,
            node=p["node"],
            clock_hz=space.clock_hz,
        )
        _, stats = HostController(cfg).matmul(A, B)
        res = ExploreResult(params=p, stats=stats)
        results.append(res)
        if on_result:
            on_result(res)
        if progress:
            elapsed = time.perf_counter() - t0
            eta = elapsed / i * (len(points) - i)
            sys.stderr.write(
                f"\r  exploring {i}/{len(points)}  ({res.label:<24})"
                f"  eta {eta:5.1f}s"
            )
            sys.stderr.flush()
    if progress:
        sys.stderr.write("\r" + " " * 78 + "\r")
        sys.stderr.flush()
    return results


def pareto_front(results: Sequence[ExploreResult],
                 objectives: Sequence[str] = ("cycles", "energy", "area"),
                 ) -> List[ExploreResult]:
    """Keep only the non-dominated points.

    A design is dominated if some other design is at least as good on every
    objective and strictly better on one.  Dominated designs are never the
    right answer -- there is always something strictly better.  What is left is
    a genuine choice, and choosing among *those* needs a value judgement the
    simulator cannot make for you.
    """
    front: List[ExploreResult] = []
    for cand in results:
        dominated = False
        for other in results:
            if other is cand:
                continue
            ge = all(other.objective(o) <= cand.objective(o) for o in objectives)
            gt = any(other.objective(o) < cand.objective(o) for o in objectives)
            if ge and gt:
                dominated = True
                break
        if not dominated:
            front.append(cand)
    front.sort(key=lambda r: r.objective(objectives[0]))
    return front


def explore_report(results: Sequence[ExploreResult],
                   objectives: Sequence[str] = ("cycles", "energy", "area"),
                   top: int = 12) -> str:
    front = pareto_front(results, objectives)
    front_ids = {id(r) for r in front}

    header = ["config", "cycles", "util%", "energy uJ", "area mm2",
              "TOPS/W", "pJ/MAC", "rel err", ""]
    rows = []
    ordered = sorted(results, key=lambda r: r.cycles)
    for r in ordered[:top]:
        s = r.stats
        rows.append([
            r.label, f"{s.total_cycles:,}", f"{100 * s.utilization:.1f}",
            f"{r.energy_uj:.3f}", f"{r.area_mm2:.4f}",
            f"{s.achieved_tops_per_w:.3f}", f"{s.energy_per_mac_pj:.2f}",
            f"{s.rel_err:.1e}",
            "PARETO" if id(r) in front_ids else "",
        ])

    widths = [len(h) for h in header]
    for r in rows:
        widths = [max(w, len(c)) for w, c in zip(widths, r)]
    out = [f"  {len(results)} configurations explored, "
           f"{len(front)} on the Pareto front for "
           f"({', '.join(objectives)})", "",
           "  " + "  ".join(h.ljust(w) for h, w in zip(header, widths)),
           "  " + "  ".join("-" * w for w in widths)]
    for r in rows:
        out.append("  " + "  ".join(c.ljust(w) for c, w in zip(r, widths)))
    if len(ordered) > top:
        out.append(f"  ... {len(ordered) - top} more (sorted by cycles)")

    out.append("")
    out.append("  PARETO FRONT  (nothing here is beaten on every axis at once)")
    for r in front:
        s = r.stats
        out.append(f"    {r.label:<26} {s.total_cycles:>9,} cyc  "
                   f"{r.energy_uj:>8.3f} uJ  {r.area_mm2:>8.4f} mm2  "
                   f"{s.achieved_tops_per_w:>7.3f} TOPS/W")

    best = {o: min(results, key=lambda r: r.objective(o)) for o in objectives}
    out.append("")
    out.append("  SINGLE-OBJECTIVE WINNERS")
    for o, r in best.items():
        out.append(f"    fewest {o:<8} {r.label:<26} "
                   f"{r.objective(o):,.4g}")
    if len({id(r) for r in best.values()}) > 1:
        out.append("")
        out.append("    ...and they are different designs, which is the whole")
        out.append("    reason this is a search and not a calculation.")
    return "\n".join(out)
