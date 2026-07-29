"""Reference silicon, so your numbers mean something.

"59% utilization" is a number.  "59% utilization, 0.8 TOPS/W, which is 3x
worse than TPUv1 was in 2015 -- and here is exactly which term is eating it"
is an *argument*.  This module exists to let you make the second kind.

Everything below is from public sources: ISCA/ISSCC papers, vendor datasheets
and spec sheets.  Some entries are necessarily estimates (die area and power
for the TPUs are not fully disclosed) and are flagged as such.

A large warning, because it matters
-----------------------------------
Cross-chip TOPS/W comparisons are close to meaningless without qualification:

* **precision** -- int8 MACs are ~15x cheaper than fp32 ones.  Quoting TOPS
  without saying at what precision is marketing, not engineering.
* **process node** -- 45nm to 5nm is >10x on logic energy alone.  A worse
  design on a better node wins the headline number every time.
* **dense vs sparse** -- vendors increasingly quote the 2:4-sparse figure,
  which is 2x the dense one, in the same font size.
* **peak vs achieved** -- peak TOPS assumes 100% utilization, which no real
  workload reaches.  This simulator will happily show you why.
* **chip vs system** -- does the power number include HBM?  Usually not, so
  the design point here excludes DRAM from its peak power too, for symmetry.

:func:`compare` reports raw *and* node-normalized numbers for exactly this
reason.  Use the normalized column when you want to argue about architecture,
and the raw one when you want to argue about products.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .power import NODES, TechNode, get_node

__all__ = ["Chip", "CHIPS", "get_chip", "compare", "scale_to_match"]


@dataclass(frozen=True)
class Chip:
    name: str
    year: int
    node: str
    precision: str
    peak_tops: float             # dense, at the stated precision
    power_w: float               # chip TDP as usually quoted
    die_mm2: Optional[float]
    dram_gb_s: Optional[float]
    on_chip_sram_mb: Optional[float]
    macs: Optional[int]          # MAC units, where the topology is public
    clock_mhz: Optional[float]
    note: str = ""
    estimated: bool = False      # some figures inferred, not disclosed

    @property
    def tops_per_w(self) -> float:
        return self.peak_tops / self.power_w if self.power_w else float("nan")

    @property
    def tops_per_mm2(self) -> Optional[float]:
        return self.peak_tops / self.die_mm2 if self.die_mm2 else None

    @property
    def bytes_per_op(self) -> Optional[float]:
        """Peak DRAM bytes available per peak operation.

        The reciprocal of the roofline ridge point, and the number that tells
        you how compute-heavy a workload has to be before this chip is worth
        buying.  It has been falling for twenty years, which is the whole
        reason arithmetic intensity became a design constraint.
        """
        if not self.dram_gb_s:
            return None
        return (self.dram_gb_s * 1e9) / (self.peak_tops * 1e12)


CHIPS: Dict[str, Chip] = {c.name.lower(): c for c in [
    Chip("Eyeriss", 2016, "65nm", "int16", 0.0336, 0.278, 12.25, None, 0.192,
         168, 200,
         note="MIT academic chip; row-stationary dataflow, ISSCC 2016"),
    Chip("Edge TPU", 2019, "28nm", "int8", 4.0, 2.0, None, None, None,
         None, None,
         note="Coral module; die area and topology not disclosed",
         estimated=True),
    Chip("TPUv1", 2016, "28nm", "int8", 92.0, 40.0, 331.0, 34.0, 28.0,
         65536, 700,
         note="256x256 MXU, weight-stationary; ISCA 2017. Die area estimated",
         estimated=True),
    Chip("Tesla FSD NPU", 2019, "14nm", "int8", 73.6, 36.0, 260.0, 68.0, 64.0,
         None, 2000,
         note="2 NPUs on the FSD SoC; per-NPU 96x96 MAC array",
         estimated=True),
    Chip("TPUv3", 2018, "16nm", "bf16", 123.0, 200.0, 700.0, 900.0, 32.0,
         131072, 940,
         note="2 cores x 2 128x128 MXUs; power and area estimated",
         estimated=True),
    Chip("A100 SXM", 2020, "7nm", "bf16", 312.0, 400.0, 826.0, 1555.0, 40.0,
         None, 1410,
         note="dense tensor-core figure; 624 TFLOPS quoted at 2:4 sparsity"),
    Chip("H100 SXM", 2022, "5nm", "bf16", 990.0, 700.0, 814.0, 3350.0, 50.0,
         None, 1830,
         note="dense; '4N' is a 5nm-class TSMC process"),
]}


def get_chip(name: str) -> Chip:
    try:
        return CHIPS[name.lower()]
    except KeyError:
        raise ValueError(
            f"unknown chip {name!r}; known: {sorted(c.name for c in CHIPS.values())}"
        ) from None


# ---------------------------------------------------------------------------

@dataclass
class DesignPoint:
    """Whatever the simulator just produced, in comparable units."""

    name: str
    node: TechNode
    precision: str
    peak_tops: float
    achieved_tops: float
    power_w: float
    die_mm2: float
    utilization: float

    @property
    def peak_tops_per_w(self) -> float:
        return self.peak_tops / self.power_w if self.power_w else float("nan")

    @property
    def achieved_tops_per_w(self) -> float:
        return self.achieved_tops / self.power_w if self.power_w else float("nan")


def _normalize_tops_per_w(tops_per_w: float, frm: TechNode, to: TechNode) -> float:
    """Rough 'what if this design were built on that node' translation.

    Only logic energy is scaled -- which flatters older designs slightly, since
    their memory energy would not improve as much.  Good enough to strip out
    the first-order process advantage and leave the architecture visible.
    """
    if frm.logic_energy == 0:
        return float("nan")
    return tops_per_w * (frm.logic_energy / to.logic_energy)


def compare(design: DesignPoint, *, normalize_to: Optional[str] = None,
            chips: Optional[List[Chip]] = None) -> str:
    """Table placing ``design`` among real parts, raw and node-normalized."""
    ref_node = get_node(normalize_to) if normalize_to else design.node
    pool = chips if chips is not None else list(CHIPS.values())

    rows = []
    for c in pool:
        node = get_node(c.node) if c.node in NODES else None
        norm = (_normalize_tops_per_w(c.tops_per_w, node, ref_node)
                if node else float("nan"))
        rows.append((
            c.name + ("*" if c.estimated else ""),
            str(c.year), c.node, c.precision,
            f"{c.peak_tops:,.2f}", f"{c.power_w:,.1f}",
            f"{c.tops_per_w:.2f}", f"{norm:.2f}",
            f"{c.tops_per_mm2:.3f}" if c.tops_per_mm2 else "-",
            f"{c.bytes_per_op:.3f}" if c.bytes_per_op else "-",
        ))

    rows.append((
        f">> {design.name}", "-", design.node.name, design.precision,
        f"{design.peak_tops:,.2f}", f"{design.power_w:,.2f}",
        f"{design.peak_tops_per_w:.2f}",
        f"{_normalize_tops_per_w(design.peak_tops_per_w, design.node, ref_node):.2f}",
        f"{design.peak_tops / design.die_mm2:.3f}" if design.die_mm2 else "-",
        "-",
    ))
    rows.sort(key=lambda r: float(r[6]) if r[6] not in ("-", "nan") else -1,
              reverse=True)

    header = ["chip", "year", "node", "prec", "peak TOPS", "W", "TOPS/W",
              f"norm@{ref_node.name}", "TOPS/mm2", "B/op"]
    widths = [len(h) for h in header]
    for r in rows:
        widths = [max(w, len(c)) for w, c in zip(widths, r)]

    out = ["  " + "  ".join(h.ljust(w) for h, w in zip(header, widths)),
           "  " + "  ".join("-" * w for w in widths)]
    for r in rows:
        out.append("  " + "  ".join(c.ljust(w) for c, w in zip(r, widths)))
    out.append("")
    out.append("  * some figures estimated -- see mini_tpu/silicon.py for sources")
    out.append(f"  norm@{ref_node.name}: TOPS/W with the process advantage divided out,")
    out.append("            so what is left is (mostly) architecture")
    out.append("")
    out.append(f"  your design achieves {design.achieved_tops:.4f} TOPS on this")
    out.append(f"  workload ({100 * design.utilization:.1f}% utilization), i.e.")
    out.append(f"  {design.achieved_tops_per_w:.3f} TOPS/W actually delivered vs")
    out.append(f"  {design.peak_tops_per_w:.3f} on the spec sheet.  Every real chip in")
    out.append("  the table above has the same gap; none of them advertise it.")
    return "\n".join(out)


def scale_to_match(design: DesignPoint, target: Chip, *,
                   rows: int, cols: int, clock_hz: float) -> str:
    """'What would it take to reach that chip's peak throughput?'

    Answers in the only two currencies available: more PEs, or more clock.
    """
    if design.peak_tops <= 0:
        return "design has no peak throughput to scale"
    factor = target.peak_tops / design.peak_tops
    side = (rows * cols * factor) ** 0.5
    lines = [
        f"  to match {target.name} ({target.peak_tops:,.1f} TOPS "
        f"{target.precision}) you would need {factor:,.0f}x this design:",
        "",
        f"    same clock, bigger array : {side:,.0f} x {side:,.0f} PEs "
        f"(you have {rows} x {cols})",
        f"    same array, faster clock : {clock_hz * factor / 1e9:,.1f} GHz "
        f"(you have {clock_hz / 1e9:.2f} GHz)",
    ]
    if design.die_mm2:
        lines.append(f"    area if you just scale out : "
                     f"{design.die_mm2 * factor:,.0f} mm2"
                     + (f" (vs {target.die_mm2:,.0f} mm2 actual)"
                        if target.die_mm2 else ""))
    if design.power_w:
        lines.append(f"    power if you just scale out: "
                     f"{design.power_w * factor:,.0f} W"
                     f" (vs {target.power_w:,.0f} W actual)")
    lines.append("")
    lines.append("  Neither column is achievable on its own -- which is the point.")
    lines.append("  Real gains came from precision, dataflow and memory hierarchy,")
    lines.append("  not from making the same design bigger.")
    return "\n".join(lines)
