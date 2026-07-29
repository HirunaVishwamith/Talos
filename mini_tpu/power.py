"""Energy and area models -- where the industry metrics come from.

Cycles tell you how *fast* an accelerator is.  Nobody ships on that alone.
The numbers that decide whether a design exists are **TOPS/W** and
**TOPS/mm2**, and both are dominated by things the cycle count never shows:
data movement and leakage.

The one lesson this file exists to make visceral:

    a MAC costs a fraction of a picojoule.
    reading its operands from DRAM costs a hundred times that.

So an accelerator is a machine for *avoiding memory traffic*, and the array in
the middle is almost an afterthought.  Every dataflow choice in this project is
really a bet about which operand you can stop fetching.

Where the numbers come from
---------------------------
These are order-of-magnitude teaching numbers, good to maybe +/-2x, anchored to
published data rather than invented:

* **Logic/SRAM energy at 45nm** -- Horowitz, *"Computing's Energy Problem (and
  what we can do about it)"*, ISSCC 2014.  int8 add 0.03pJ, int32 add 0.1pJ,
  fp32 add 0.9pJ, fp32 mult 3.7pJ, 8KB SRAM read ~10pJ per 32-bit word.
* **DRAM energy** -- ~3-7 pJ/bit for contemporary HBM/LPDDR, i.e. tens of pJ
  per byte.  We default to 30 pJ/byte.
* **PE area** -- anchored on TPUv1: a 256x256 int8 MXU occupying ~24% of a
  331mm2 28nm die works out to ~1200 um2 per PE including its registers.
* **Node scaling** -- logic energy drops ~10x from 45nm to 7nm; SRAM scales
  worse; *off-chip DRAM energy barely scales at all*.  That divergence is the
  single biggest reason modern accelerators are data-movement bound.

Treat the absolute watts as illustrative.  Treat the *ratios* as the point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

__all__ = [
    "TechNode", "NODES", "get_node",
    "EnergyModel", "EnergyBreakdown",
    "AreaModel", "AreaBreakdown",
]


# ---------------------------------------------------------------------------
# process technology
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TechNode:
    """Relative scaling factors, all normalized to 45nm = 1.0.

    Note how differently the four columns move.  Logic energy falls ~13x from
    45nm to 5nm.  SRAM energy falls ~8x.  DRAM energy falls **1.7x** -- because
    it is dominated by driving signals off-chip across a package, and physics
    does not care about your transistor pitch.  Leakage per mm2 goes *up*.

    Chase those four trends to their conclusion and you have derived the last
    fifteen years of accelerator architecture: put more compute on the die,
    keep the data on-chip, and never touch DRAM if you can help it.
    """

    name: str
    feature_nm: float
    logic_energy: float      # dynamic energy per logic op, vs 45nm
    sram_energy: float       # dynamic energy per SRAM byte, vs 45nm
    dram_energy: float       # energy per DRAM byte, vs 45nm
    area: float              # area per device, vs 45nm
    leakage_w_per_mm2: float # static power density


NODES: Dict[str, TechNode] = {
    n.name: n for n in [
        TechNode("65nm", 65, 2.000, 1.80, 1.10, 2.100, 0.040),
        TechNode("45nm", 45, 1.000, 1.00, 1.00, 1.000, 0.050),
        TechNode("28nm", 28, 0.450, 0.50, 0.85, 0.420, 0.060),
        TechNode("16nm", 16, 0.220, 0.28, 0.75, 0.160, 0.070),
        TechNode("14nm", 14, 0.190, 0.25, 0.73, 0.135, 0.075),
        TechNode("7nm",   7, 0.100, 0.16, 0.62, 0.055, 0.090),
        TechNode("5nm",   5, 0.075, 0.13, 0.58, 0.035, 0.100),
    ]
}


def get_node(name: str) -> TechNode:
    try:
        return NODES[name.lower().replace(" ", "")]
    except KeyError:
        raise ValueError(
            f"unknown process node {name!r}; choose from {list(NODES)}"
        ) from None


# ---------------------------------------------------------------------------
# energy
# ---------------------------------------------------------------------------

#: pJ per MAC at 45nm, multiplier + accumulate-adder combined.
MAC_PJ_45NM = {
    "int8": 0.30,    # 0.2 mult + 0.1 int32 add
    "bf16": 1.60,    # cheaper mantissa than fp16, fp32 accumulate
    "fp32": 4.60,    # 3.7 mult + 0.9 add
}


@dataclass
class EnergyBreakdown:
    """Picojoules, split by where they went."""

    mac: float = 0.0            # multipliers and adders
    accumulator: float = 0.0    # in-PE psum register read-modify-write
    pe_wires: float = 0.0       # PE-to-PE operand and psum hops
    weight_shift: float = 0.0   # the weight/stationary shift chain
    sram: float = 0.0           # scratchpad reads and writes
    dram: float = 0.0           # off-chip traffic
    uncore: float = 0.0         # clock tree, control, I/O -- never free
    leakage: float = 0.0        # static, paid whether you compute or not

    @property
    def datapath(self) -> float:
        """Just the parts that touch operands.  What a naive model counts."""
        return (self.mac + self.accumulator + self.pe_wires
                + self.weight_shift)

    @property
    def dynamic(self) -> float:
        return (self.datapath + self.sram + self.dram + self.uncore)

    @property
    def total(self) -> float:
        return self.dynamic + self.leakage

    @property
    def on_chip_movement(self) -> float:
        return self.pe_wires + self.weight_shift + self.sram

    def components(self) -> Dict[str, float]:
        return {
            "MAC units": self.mac,
            "accumulators": self.accumulator,
            "PE-to-PE wires": self.pe_wires,
            "weight shift chain": self.weight_shift,
            "scratchpad": self.sram,
            "DRAM": self.dram,
            "clock + control": self.uncore,
            "leakage": self.leakage,
        }

    def __add__(self, other: "EnergyBreakdown") -> "EnergyBreakdown":
        return EnergyBreakdown(**{
            f: getattr(self, f) + getattr(other, f)
            for f in ("mac", "accumulator", "pe_wires", "weight_shift",
                      "sram", "dram", "uncore", "leakage")
        })


@dataclass(frozen=True)
class EnergyModel:
    """Turns operation counts into picojoules.

    Every knob is exposed so you can substitute your own numbers -- if you have
    real post-synthesis data for a PE, put it in ``mac_pj_45nm`` and everything
    downstream follows.
    """

    node: TechNode = field(default_factory=lambda: NODES["7nm"])
    mac_pj_45nm: Dict[str, float] = field(default_factory=lambda: dict(MAC_PJ_45NM))
    #: one register-to-register hop between adjacent PEs, per byte
    pe_hop_pj_per_byte_45nm: float = 0.05
    #: in-PE accumulator read-modify-write, per byte
    accum_pj_per_byte_45nm: float = 0.02
    #: scratchpad access at the 8KB reference size, per byte
    sram_pj_per_byte_45nm: float = 1.00
    sram_reference_bytes: int = 8 * 1024
    #: off-chip, per byte
    dram_pj_per_byte_45nm: float = 30.0
    #: Clock distribution, control, sequencing and I/O, as a fraction of
    #: on-chip dynamic power.  Every datapath-only model omits this and every
    #: such model is therefore optimistic about TOPS/W by roughly this much.
    #: Real designs land in the 0.25-0.5 range.
    uncore_fraction: float = 0.35

    # -- unit costs at the configured node -----------------------------

    def mac_pj(self, fmt_name: str) -> float:
        base = self.mac_pj_45nm.get(fmt_name, MAC_PJ_45NM["fp32"])
        return base * self.node.logic_energy

    def pe_hop_pj(self, nbytes: int) -> float:
        return nbytes * self.pe_hop_pj_per_byte_45nm * self.node.logic_energy

    def accum_pj(self, nbytes: int) -> float:
        return nbytes * self.accum_pj_per_byte_45nm * self.node.logic_energy

    def sram_pj_per_byte(self, capacity_bytes: int) -> float:
        """Bigger buffers cost more per access.

        Access energy grows roughly with the square root of capacity (longer
        bitlines and wordlines), which is exactly why real designs build a
        *hierarchy* of small buffers instead of one big one.
        """
        cap = max(capacity_bytes, 1)
        scale = math.sqrt(cap / self.sram_reference_bytes)
        return self.sram_pj_per_byte_45nm * scale * self.node.sram_energy

    def dram_pj_per_byte(self) -> float:
        return self.dram_pj_per_byte_45nm * self.node.dram_energy

    # -- the whole run --------------------------------------------------

    def evaluate(
        self,
        *,
        fmt_name: str,
        operand_bytes: int,
        accum_bytes: int,
        mac_ops: int,
        accumulator_updates: int,
        pe_hops: int,
        psum_hops: int,
        weight_register_shifts: int,
        sram_bytes: int,
        dram_bytes: int,
        scratchpad_bytes: int,
        total_cycles: int,
        clock_hz: float,
        area_mm2: float,
    ) -> EnergyBreakdown:
        e = EnergyBreakdown()
        e.mac = mac_ops * self.mac_pj(fmt_name)
        e.accumulator = accumulator_updates * self.accum_pj(accum_bytes)
        e.pe_wires = (pe_hops * self.pe_hop_pj(operand_bytes)
                      + psum_hops * self.pe_hop_pj(accum_bytes))
        e.weight_shift = weight_register_shifts * self.pe_hop_pj(operand_bytes)
        e.sram = sram_bytes * self.sram_pj_per_byte(scratchpad_bytes)
        e.dram = dram_bytes * self.dram_pj_per_byte()
        e.uncore = (e.datapath + e.sram) * self.uncore_fraction
        seconds = total_cycles / clock_hz if clock_hz else 0.0
        e.leakage = area_mm2 * self.node.leakage_w_per_mm2 * seconds * 1e12
        return e


# ---------------------------------------------------------------------------
# area
# ---------------------------------------------------------------------------

#: um2 per PE at 45nm, including its registers.  Anchored on TPUv1's MXU
#: (~1200 um2/PE at 28nm for int8) and scaled up to the 45nm reference.
PE_UM2_45NM = {
    "int8": 2860.0,
    "bf16": 7150.0,
    "fp32": 22900.0,
}


@dataclass
class AreaBreakdown:
    pe_array_mm2: float = 0.0
    scratchpad_mm2: float = 0.0
    overhead_mm2: float = 0.0   # control, I/O, the stuff nobody draws

    @property
    def total_mm2(self) -> float:
        return self.pe_array_mm2 + self.scratchpad_mm2 + self.overhead_mm2

    def components(self) -> Dict[str, float]:
        return {
            "PE array": self.pe_array_mm2,
            "scratchpad": self.scratchpad_mm2,
            "control + I/O": self.overhead_mm2,
        }


@dataclass(frozen=True)
class AreaModel:
    node: TechNode = field(default_factory=lambda: NODES["7nm"])
    pe_um2_45nm: Dict[str, float] = field(default_factory=lambda: dict(PE_UM2_45NM))
    sram_um2_per_byte_45nm: float = 4.8
    #: fraction added for control logic, clocking and I/O
    overhead_fraction: float = 0.35

    def evaluate(self, *, fmt_name: str, num_pes: int,
                 scratchpad_bytes: int) -> AreaBreakdown:
        pe_um2 = self.pe_um2_45nm.get(fmt_name, PE_UM2_45NM["fp32"])
        a = AreaBreakdown()
        a.pe_array_mm2 = num_pes * pe_um2 * self.node.area / 1e6
        a.scratchpad_mm2 = (scratchpad_bytes * self.sram_um2_per_byte_45nm
                            * self.node.area / 1e6)
        a.overhead_mm2 = (a.pe_array_mm2 + a.scratchpad_mm2) * self.overhead_fraction
        return a
