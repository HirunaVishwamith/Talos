"""Machine-readable exports and run-to-run diffs.

Researchers glue Talos into notebooks, spreadsheets, and CI.  These helpers
turn a :class:`RunStats` into plain JSON/CSV and print a side-by-side delta
when you change one knob.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List, Optional, Sequence, TextIO, Union

from .metrics import RunStats

__all__ = [
    "stats_to_dict", "export_json", "export_csv", "diff_stats", "diff_report",
]


def stats_to_dict(stats: RunStats, *, label: str = "") -> Dict[str, Any]:
    """Flatten a run into a JSON-serialisable dict (no numpy types)."""
    energy = {}
    if stats.energy is not None:
        energy = {
            "total_uj": round(stats.energy.total / 1e6, 6),
            "per_mac_pj": round(stats.energy_per_mac_pj, 4),
            "parts_uj": {
                k: round(v / 1e6, 6)
                for k, v in stats.energy.components().items() if v > 0
            },
        }
    area = {}
    if stats.area is not None:
        area = {
            "total_mm2": round(stats.area.total_mm2, 6),
            "tops_per_mm2": round(stats.tops_per_mm2, 4),
        }
    return {
        "label": label or stats.label or (
            f"{stats.rows}x{stats.cols} {stats.dataflow} {stats.fmt}"
        ),
        "array": {"rows": stats.rows, "cols": stats.cols},
        "dataflow": stats.dataflow,
        "fmt": stats.fmt,
        "node": stats.node,
        "shape": list(stats.shape),
        "dense_shape": list(stats.dense_shape) if stats.dense_shape else None,
        "clock_mhz": round(stats.clock_hz / 1e6, 3),
        "cycles": {
            "total": int(stats.total_cycles),
            "compute": int(stats.compute_cycles),
            "load": int(stats.load_cycles),
            "drain": int(stats.drain_cycles),
            "stall": int(stats.stall_cycles),
            "ideal": int(stats.ideal_cycles),
        },
        "work": {
            "mac_ops": int(stats.mac_ops),
            "mac_skipped": int(stats.mac_skipped),
            "useful_macs": int(stats.useful_macs),
            "tiles": int(stats.tiles),
            "macs_per_cycle": round(stats.macs_per_cycle, 4),
        },
        "efficiency": {
            "utilization": round(stats.utilization, 6),
            "mfu": round(stats.mfu, 6),
            "occupancy": round(stats.mean_occupancy, 6),
            "operand_reuse": round(stats.operand_reuse, 4),
            "arith_intensity": round(stats.arithmetic_intensity, 4),
            "is_memory_bound": bool(stats.is_memory_bound),
            "bw_utilization": round(stats.bandwidth_utilization, 6),
        },
        "throughput": {
            "peak_tops": round(stats.peak_tops, 6),
            "achieved_tops": round(stats.achieved_tops, 6),
            "peak_tops_per_w": round(stats.peak_tops_per_w, 4),
            "achieved_tops_per_w": round(stats.achieved_tops_per_w, 4),
        },
        "memory": {
            "dram_bytes": int(stats.dram_bytes),
            "sram_bytes": int(stats.sram_bytes),
            "dram_bw_b_per_cyc": float(stats.dram_bw_bytes_per_cycle),
            "scratchpad_bytes": int(stats.scratchpad_bytes),
            "sram_hits": int(stats.sram_hits),
            "sram_misses": int(stats.sram_misses),
        },
        "energy": energy,
        "area": area,
        "accuracy": {
            "max_abs_err": float(stats.max_abs_err),
            "rel_err": float(stats.rel_err),
        },
        "waterfall": [
            {"label": lab, "cycles": int(c), "why": why}
            for lab, c, why in stats.waterfall()
        ],
        "notes": list(stats.notes),
    }


def export_json(
    stats: RunStats,
    path: str,
    *,
    label: str = "",
    indent: int = 2,
) -> str:
    """Write ``path`` as JSON.  Returns the path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    payload = stats_to_dict(stats, label=label)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=indent)
        fh.write("\n")
    return path


_CSV_COLUMNS = [
    "label", "rows", "cols", "dataflow", "fmt", "node", "M", "K", "N",
    "total_cycles", "stall_cycles", "utilization", "mfu", "mac_ops",
    "energy_uj", "tops_per_w", "area_mm2", "rel_err", "is_memory_bound",
]


def _csv_row(d: Dict[str, Any]) -> Dict[str, Any]:
    shape = d.get("shape") or [0, 0, 0]
    return {
        "label": d.get("label", ""),
        "rows": d["array"]["rows"],
        "cols": d["array"]["cols"],
        "dataflow": d["dataflow"],
        "fmt": d["fmt"],
        "node": d["node"],
        "M": shape[0], "K": shape[1], "N": shape[2],
        "total_cycles": d["cycles"]["total"],
        "stall_cycles": d["cycles"]["stall"],
        "utilization": d["efficiency"]["utilization"],
        "mfu": d["efficiency"]["mfu"],
        "mac_ops": d["work"]["mac_ops"],
        "energy_uj": d.get("energy", {}).get("total_uj", ""),
        "tops_per_w": d["throughput"]["achieved_tops_per_w"],
        "area_mm2": d.get("area", {}).get("total_mm2", ""),
        "rel_err": d["accuracy"]["rel_err"],
        "is_memory_bound": d["efficiency"]["is_memory_bound"],
    }


def export_csv(
    runs: Sequence[RunStats],
    path: str,
    *,
    labels: Optional[Sequence[str]] = None,
) -> str:
    """Write one row per run.  Returns the path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    labels = list(labels) if labels else [""] * len(runs)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
        w.writeheader()
        for st, lab in zip(runs, labels):
            w.writerow(_csv_row(stats_to_dict(st, label=lab)))
    return path


def diff_stats(a: RunStats, b: RunStats) -> Dict[str, Any]:
    """Numeric deltas (b relative to a) for the metrics that move knobs."""
    def pct(new, old):
        if not old:
            return None
        return (new - old) / abs(old)

    return {
        "a": stats_to_dict(a, label="A"),
        "b": stats_to_dict(b, label="B"),
        "delta": {
            "cycles": b.total_cycles - a.total_cycles,
            "cycles_pct": pct(b.total_cycles, a.total_cycles),
            "util": b.utilization - a.utilization,
            "energy_uj": (
                (b.energy.total - a.energy.total) / 1e6
                if a.energy and b.energy else None
            ),
            "tops_per_w": b.achieved_tops_per_w - a.achieved_tops_per_w,
            "stall": b.stall_cycles - a.stall_cycles,
            "mac_ops": b.mac_ops - a.mac_ops,
        },
    }


def diff_report(a: RunStats, b: RunStats,
                *, name_a: str = "A", name_b: str = "B") -> str:
    """Human-readable A-vs-B table."""
    d = diff_stats(a, b)["delta"]

    def fmt_pct(x):
        if x is None:
            return "  n/a"
        sign = "+" if x >= 0 else ""
        return f"{sign}{100 * x:6.1f}%"

    lines = [
        "",
        f"  RUN DIFF   {name_a}  →  {name_b}",
        "  " + "─" * 56,
        f"  {'metric':<16} {name_a:>12} {name_b:>12} {'Δ':>12}",
        f"  {'-'*16} {'-'*12} {'-'*12} {'-'*12}",
        f"  {'cycles':<16} {a.total_cycles:>12,} {b.total_cycles:>12,} "
        f"{d['cycles']:>+12,}  {fmt_pct(d['cycles_pct'])}",
        f"  {'utilization':<16} {100*a.utilization:>11.1f}% "
        f"{100*b.utilization:>11.1f}% {100*d['util']:>+11.1f} pp",
        f"  {'stall cycles':<16} {a.stall_cycles:>12,} {b.stall_cycles:>12,} "
        f"{d['stall']:>+12,}",
        f"  {'TOPS/W':<16} {a.achieved_tops_per_w:>12.3f} "
        f"{b.achieved_tops_per_w:>12.3f} {d['tops_per_w']:>+12.3f}",
    ]
    if d["energy_uj"] is not None:
        ea = a.energy.total / 1e6
        eb = b.energy.total / 1e6
        lines.append(
            f"  {'energy µJ':<16} {ea:>12.4f} {eb:>12.4f} "
            f"{d['energy_uj']:>+12.4f}"
        )
    faster = name_b if b.total_cycles < a.total_cycles else name_a
    if a.total_cycles != b.total_cycles:
        ratio = max(a.total_cycles, b.total_cycles) / max(
            min(a.total_cycles, b.total_cycles), 1
        )
        lines.append(f"  faster: {faster}  ({ratio:.2f}×)")
    lines.append("")
    return "\n".join(lines)
