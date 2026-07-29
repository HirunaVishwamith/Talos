"""Run statistics, the efficiency waterfall, and the industry metrics.

Three layers here, in increasing order of how much they tell you:

1. **Counters** -- cycles, MACs, bytes.  Objective, boring, necessary.
2. **The waterfall** -- where the cycles you did *not* spend computing went.
   Start from the theoretical floor (``M*K*N`` MACs / ``R*C`` PEs) and add each
   loss term until you reach the measured cycle count.  Nothing hides.
3. **Industry metrics** -- TOPS/W, TOPS/mm2, MFU, arithmetic intensity,
   bandwidth utilization, operand reuse.  The numbers a design review argues
   about.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .power import AreaBreakdown, EnergyBreakdown

__all__ = ["RunStats", "TileRecord", "aggregate"]


@dataclass
class TileRecord:
    """One tile pass, for the spatial-occupancy accounting."""
    compute_cycles: int
    used_rows: int
    used_cols: int
    array_rows: int
    array_cols: int

    @property
    def occupancy(self) -> float:
        return ((self.used_rows * self.used_cols)
                / (self.array_rows * self.array_cols))


@dataclass
class RunStats:
    # configuration echo
    rows: int
    cols: int
    dataflow: str
    fmt: str
    shape: Tuple[int, int, int]            # (M, K, N)

    # time
    total_cycles: int = 0
    compute_cycles: int = 0
    load_cycles: int = 0      # weight/stationary-operand shift-in
    drain_cycles: int = 0     # psum shift-out
    stall_cycles: int = 0     # waiting on DRAM
    hidden_load_cycles: int = 0  # weight loads absorbed by double buffering

    # work
    mac_ops: int = 0          # MACs the multipliers actually performed
    mac_skipped: int = 0      # gated by zero-skip
    pe_busy_cycles: int = 0   # cycles a PE had valid operands (skipped or not)
    tiles: int = 0
    tile_records: List[TileRecord] = field(default_factory=list)

    # data movement
    hops_a: int = 0
    hops_b: int = 0
    hops_psum: int = 0
    weight_register_shifts: int = 0
    operand_injections: int = 0   # array reads from the scratchpad
    weight_injections: int = 0
    sram_bytes: int = 0
    dram_bytes: int = 0
    sram_hits: int = 0
    sram_misses: int = 0
    scratchpad_bytes: int = 0
    dram_bw_bytes_per_cycle: float = 0.0

    # physical
    energy: Optional[EnergyBreakdown] = None
    area: Optional[AreaBreakdown] = None
    node: str = ""
    mac_pj: float = 0.0
    dram_pj_per_byte: float = 0.0
    _uncore_fraction: float = 0.35
    #: Power with every PE retiring a MAC every cycle, computed from *unit*
    #: costs rather than from this run's totals.
    #:
    #: It has to be workload-independent or it is not a peak.  Deriving it from
    #: observed energy divided by observed MACs gets this catastrophically
    #: wrong on an under-utilized array: fixed per-tile costs like the psum
    #: drain (rows^2 x cols register transfers, every tile) get amortized over
    #: almost no work, and the design is charged tens of pJ per MAC for
    #: hardware that would cost a fraction of one at full rate.
    peak_power_w: float = 0.0

    # accuracy vs a float64 reference
    max_abs_err: float = 0.0
    rel_err: float = 0.0

    # workload characterisation
    operand_sparsity: float = 0.0
    zero_skip_enabled: bool = False
    #: e.g. "2:4" when structured sparsity compressed the schedule
    structured_sparsity: str = ""
    #: original (M, K, N) before structured compression
    dense_shape: Optional[Tuple[int, int, int]] = None

    # host-side reference timing, for context only
    numpy_seconds: float = 0.0
    sim_seconds: float = 0.0

    clock_hz: float = 1e9
    operand_bytes: int = 4
    accum_bytes: int = 4
    per_cycle_active: List[int] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    label: str = ""
    #: set when several GEMMs are rolled into one report (multi-layer workloads)
    useful_macs_override: Optional[int] = None

    # ------------------------------------------------------------------
    # basic derived
    # ------------------------------------------------------------------

    @property
    def num_pes(self) -> int:
        return self.rows * self.cols

    @property
    def mac_slots(self) -> int:
        """Every MAC the array *could* have retired in the elapsed time."""
        return self.total_cycles * self.num_pes

    @property
    def useful_macs(self) -> int:
        if self.useful_macs_override is not None:
            return self.useful_macs_override
        m, k, n = self.shape
        return m * k * n

    @property
    def utilization(self) -> float:
        return self.mac_ops / self.mac_slots if self.mac_slots else 0.0

    @property
    def mfu(self) -> float:
        """Model FLOPs Utilization: delivered work over peak work.

        The metric large-model training runs are judged on.  Published numbers
        for well-tuned transformer training on GPU clusters sit around 0.4-0.55,
        so if this simulator hands you 0.6 on a toy GEMM, that is a statement
        about how easy dense square GEMM is, not about your design.
        """
        return self.useful_macs / self.mac_slots if self.mac_slots else 0.0

    @property
    def macs_per_cycle(self) -> float:
        return self.mac_ops / self.total_cycles if self.total_cycles else 0.0

    @property
    def peak_macs_per_cycle(self) -> int:
        return self.num_pes

    @property
    def flops(self) -> int:
        return 2 * self.useful_macs

    @property
    def simulated_seconds(self) -> float:
        return self.total_cycles / self.clock_hz if self.clock_hz else 0.0

    @property
    def mean_occupancy(self) -> float:
        """Average fraction of PEs a tile actually maps work onto."""
        if not self.tile_records:
            return 1.0
        weight = sum(max(t.compute_cycles, 1) for t in self.tile_records)
        return sum(t.occupancy * max(t.compute_cycles, 1)
                   for t in self.tile_records) / weight

    # ------------------------------------------------------------------
    # industry metrics
    # ------------------------------------------------------------------

    @property
    def arithmetic_intensity(self) -> float:
        """FLOPs per DRAM byte -- the x-axis of the roofline."""
        return self.flops / self.dram_bytes if self.dram_bytes else float("inf")

    @property
    def roofline_ridge(self) -> float:
        """Intensity at which a workload stops being memory bound."""
        if not self.dram_bw_bytes_per_cycle:
            return 0.0
        return 2 * self.num_pes / self.dram_bw_bytes_per_cycle

    @property
    def is_memory_bound(self) -> bool:
        return (self.dram_bw_bytes_per_cycle > 0
                and self.arithmetic_intensity < self.roofline_ridge)

    @property
    def bandwidth_utilization(self) -> float:
        """Fraction of peak DRAM bandwidth actually consumed."""
        if not self.dram_bw_bytes_per_cycle or not self.total_cycles:
            return 0.0
        peak = self.dram_bw_bytes_per_cycle * self.total_cycles
        return self.dram_bytes / peak if peak else 0.0

    @property
    def operand_reuse(self) -> float:
        """MACs performed per operand element fed across the array boundary.

        The single cleanest measure of whether a dataflow is doing its job.
        An R x C array can in principle reach R (or C) reuse on a well-shaped
        problem; getting 1.0 means you are streaming everything and the mesh is
        acting as an expensive vector unit.
        """
        fed = self.operand_injections + self.weight_injections
        return self.mac_ops / fed if fed else 0.0

    @property
    def dram_reuse(self) -> float:
        """MACs per byte pulled off-chip -- reuse across the whole hierarchy."""
        return self.mac_ops / self.dram_bytes if self.dram_bytes else float("inf")

    @property
    def peak_tops(self) -> float:
        return 2 * self.num_pes * self.clock_hz / 1e12

    @property
    def achieved_tops(self) -> float:
        return 2 * self.macs_per_cycle * self.clock_hz / 1e12

    @property
    def effective_tops(self) -> float:      # kept for backwards compatibility
        return self.achieved_tops

    @property
    def average_power_w(self) -> float:
        if self.energy is None or not self.simulated_seconds:
            return 0.0
        return self.energy.total * 1e-12 / self.simulated_seconds

    @property
    def peak_tops_per_w(self) -> float:
        p = self.peak_power_w
        return self.peak_tops / p if p else 0.0

    @property
    def achieved_tops_per_w(self) -> float:
        p = self.average_power_w
        return self.achieved_tops / p if p else 0.0

    @property
    def tops_per_mm2(self) -> float:
        if self.area is None or not self.area.total_mm2:
            return 0.0
        return self.peak_tops / self.area.total_mm2

    @property
    def energy_per_mac_pj(self) -> float:
        if self.energy is None or not self.useful_macs:
            return 0.0
        return self.energy.total / self.useful_macs

    @property
    def wire_transfers(self) -> int:
        return self.hops_a + self.hops_b + self.hops_psum

    @property
    def bytes_on_wire(self) -> int:
        return ((self.hops_a + self.hops_b) * self.operand_bytes
                + self.hops_psum * self.accum_bytes)

    # ------------------------------------------------------------------
    # the efficiency waterfall
    # ------------------------------------------------------------------

    @property
    def ideal_cycles(self) -> int:
        """The floor: every PE busy every cycle, no fill, no fetch, no waste."""
        return math.ceil(self.useful_macs / self.num_pes) if self.num_pes else 0

    def waterfall(self) -> List[Tuple[str, int, str]]:
        """(label, cycles, why) from the theoretical floor to what happened."""
        ideal = self.ideal_cycles
        padding = sum(t.compute_cycles * (1.0 - t.occupancy)
                      for t in self.tile_records)
        padding = int(round(padding))
        pipeline = max(0, self.compute_cycles - ideal - padding)
        # If occupancy accounting over-attributes, fold the excess back.
        padding = max(0, self.compute_cycles - ideal - pipeline)

        return [
            ("ideal (every PE, every cycle)", ideal,
             f"{self.useful_macs:,} MACs / {self.num_pes} PEs"),
            ("+ pipeline fill & flush", pipeline,
             f"{self.rows + self.cols - 2} cycles of diagonal per tile pass"),
            ("+ array padding", padding,
             f"tiles fill {100 * self.mean_occupancy:.0f}% of the mesh"),
            ("+ stationary-operand load", self.load_cycles,
             "shifting weights in from the north edge"),
            ("+ partial-sum drain", self.drain_cycles,
             "shifting results out of the south edge"),
            ("+ DRAM stall", self.stall_cycles,
             f"waiting on {self.dram_bw_bytes_per_cycle:g} B/cycle"
             if self.dram_bw_bytes_per_cycle else "waiting on memory"),
        ]

    def time_breakdown(self) -> dict:
        other = self.total_cycles - (
            self.compute_cycles + self.load_cycles
            + self.drain_cycles + self.stall_cycles
        )
        return {
            "compute": self.compute_cycles,
            "weight load": self.load_cycles,
            "psum drain": self.drain_cycles,
            "dram stall": self.stall_cycles,
            "other": max(0, other),
        }

    def waterfall_report(self, width: int = 26) -> str:
        rows = self.waterfall()
        total = max(self.total_cycles, 1)
        lines = ["  EFFICIENCY WATERFALL     "
                 "(where the cycles went, from the theoretical floor)", ""]
        running = 0
        for label, cycles, why in rows:
            running += cycles
            pct = 100 * cycles / total
            bar = _bar(pct, 18)
            lines.append(f"    {label:<32} {cycles:>9,}  {pct:5.1f}%  {bar}")
            lines.append(f"      {why}")
        lines.append(f"    {'= actual':<32} {running:>9,}  100.0%")
        eff = self.ideal_cycles / total
        lines.append("")
        lines.append(f"    end-to-end efficiency: {100 * eff:.1f}%"
                     f"   ({total / max(self.ideal_cycles, 1):.2f}x the floor)")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # reporting
    # ------------------------------------------------------------------

    def report(self, memory_bw: Optional[float] = None,
               show_energy: bool = True) -> str:
        m, k, n = self.shape
        bw = memory_bw or self.dram_bw_bytes_per_cycle
        lines = []
        add = lines.append
        add("=" * 70)
        what = self.label or f"GEMM  ({m}x{k}) @ ({k}x{n})"
        add(f"  Mini-TPU  {self.rows}x{self.cols} PEs   dataflow={self.dataflow}"
            f"   format={self.fmt}"
            + (f"   {self.node}" if self.node else ""))
        if self.structured_sparsity:
            dm, dk, dn = self.dense_shape or self.shape
            what += f"   [{self.structured_sparsity} sparse, K {dk}->{k}]"
        add(f"  {what}   ->  {self.tiles} tiles")
        add("=" * 70)
        add("")
        add("  CYCLES")
        for name, val in self.time_breakdown().items():
            pct = 100 * val / self.total_cycles if self.total_cycles else 0
            add(f"    {name:<14} {val:>10,}  {pct:5.1f}%  {_bar(pct)}")
        add(f"    {'TOTAL':<14} {self.total_cycles:>10,}"
            f"          ({self.simulated_seconds * 1e6:.2f} us @"
            f" {self.clock_hz / 1e6:.0f} MHz)")
        add("")
        add("  WORK")
        add(f"    useful MACs          {self.useful_macs:>12,}")
        add(f"    MACs issued          {self.mac_ops:>12,}")
        if self.mac_skipped:
            add(f"    MACs zero-skipped    {self.mac_skipped:>12,}"
                f"   ({100 * self.mac_skipped / max(1, self.pe_busy_cycles):.1f}%"
                " of fed cycles)")
        add(f"    MAC slots (cyc x PE) {self.mac_slots:>12,}")
        add(f"    utilization          {100 * self.utilization:>11.1f}%"
            f"   {_bar(100 * self.utilization)}")
        add(f"    mean tile occupancy  {100 * self.mean_occupancy:>11.1f}%"
            f"   {_bar(100 * self.mean_occupancy)}")
        add(f"    throughput           {self.macs_per_cycle:>12.2f} MAC/cyc"
            f"  of {self.peak_macs_per_cycle} peak")
        add("")
        add("  DATA MOVEMENT")
        add(f"    PE->PE operand hops  {self.hops_a + self.hops_b:>12,}")
        add(f"    PE->PE psum hops     {self.hops_psum:>12,}")
        add(f"    weight reg shifts    {self.weight_register_shifts:>12,}")
        add(f"    on-wire bytes        {self.bytes_on_wire:>12,}")
        add(f"    operand reuse        {self.operand_reuse:>12.2f} MAC per"
            " element fed in")
        if self.dram_bytes:
            add(f"    scratchpad bytes     {self.sram_bytes:>12,}")
            add(f"    DRAM bytes           {self.dram_bytes:>12,}")
            add(f"    scratchpad hit rate  "
                f"{100 * self.sram_hits / max(1, self.sram_hits + self.sram_misses):>11.1f}%")
            add(f"    DRAM reuse           {self.dram_reuse:>12.2f} MAC per byte")
            add(f"    arithmetic intensity {self.arithmetic_intensity:>12.2f} FLOP/byte")
            if bw:
                add(f"    bandwidth used       "
                    f"{100 * self.bandwidth_utilization:>11.1f}% of {bw:g} B/cyc")
                bound = "MEMORY" if self.is_memory_bound else "COMPUTE"
                add(f"    roofline ridge       {self.roofline_ridge:>12.2f}"
                    f" FLOP/byte   -> {bound}-BOUND")
        add("")
        add("  THROUGHPUT")
        add(f"    peak                 {self.peak_tops:>12.3f} TOPS"
            f"   @ {self.clock_hz / 1e9:.2f} GHz")
        add(f"    achieved             {self.achieved_tops:>12.3f} TOPS"
            f"   ({100 * self.utilization:.1f}% of peak)")
        add(f"    MFU                  {100 * self.mfu:>11.1f}%")

        if show_energy and self.energy is not None:
            e = self.energy
            add("")
            add(f"  ENERGY   ({self.node}, model in mini_tpu/power.py)")
            tot = max(e.total, 1e-12)
            for name, val in e.components().items():
                pct = 100 * val / tot
                add(f"    {name:<20} {val / 1e6:>10.3f} uJ  {pct:5.1f}%"
                    f"  {_bar(pct)}")
            add(f"    {'TOTAL':<20} {tot / 1e6:>10.3f} uJ")
            add("")
            add(f"    energy per MAC       {self.energy_per_mac_pj:>12.3f} pJ"
                f"   (multiplier alone: {self.mac_pj:.2f} pJ)")
            add(f"    DRAM cost per byte   {self.dram_pj_per_byte:>12.2f} pJ"
                f"   = {self.dram_pj_per_byte / max(self.mac_pj, 1e-9):.0f} MACs")
            add(f"    average power        {self.average_power_w:>12.3f} W"
                "   (this run, incl. DRAM)")
            add(f"    power at 100% MACs   {self.peak_power_w:>12.3f} W"
                "   (on-chip only)")
            add(f"    peak efficiency      {self.peak_tops_per_w:>12.3f} TOPS/W"
                "  <- the spec-sheet number")
            add(f"    achieved efficiency  {self.achieved_tops_per_w:>12.3f} TOPS/W"
                "  <- what you actually got")

        if self.area is not None:
            add("")
            add("  AREA")
            for name, val in self.area.components().items():
                pct = 100 * val / max(self.area.total_mm2, 1e-12)
                add(f"    {name:<20} {val:>10.4f} mm2 {pct:5.1f}%  {_bar(pct)}")
            add(f"    {'TOTAL':<20} {self.area.total_mm2:>10.4f} mm2")
            add(f"    density              {self.tops_per_mm2:>10.3f} TOPS/mm2")

        add("")
        add("  ACCURACY  (vs float64 numpy)")
        add(f"    max abs error        {self.max_abs_err:>12.3e}")
        add(f"    mean rel error       {self.rel_err:>12.3e}")
        if self.numpy_seconds:
            add("")
            add("  HOST REFERENCE")
            add(f"    numpy wall time      {self.numpy_seconds * 1e3:>12.3f} ms")
            add(f"    simulator wall time  {self.sim_seconds * 1e3:>12.3f} ms"
                f"   ({self.sim_seconds / max(self.numpy_seconds, 1e-12):.0f}x)")
        for note in self.notes:
            add(f"    ! {note}")
        add("=" * 70)
        return "\n".join(lines)


def aggregate(runs: List["RunStats"], label: str = "") -> "RunStats":
    """Roll several GEMMs (e.g. the layers of an MLP) into one report."""
    if not runs:
        raise ValueError("nothing to aggregate")
    head = runs[0]
    total = RunStats(
        rows=head.rows, cols=head.cols, dataflow=head.dataflow, fmt=head.fmt,
        shape=head.shape, clock_hz=head.clock_hz,
        operand_bytes=head.operand_bytes, accum_bytes=head.accum_bytes,
        label=label, node=head.node, mac_pj=head.mac_pj,
        dram_pj_per_byte=head.dram_pj_per_byte,
        scratchpad_bytes=head.scratchpad_bytes,
        dram_bw_bytes_per_cycle=head.dram_bw_bytes_per_cycle,
        zero_skip_enabled=head.zero_skip_enabled,
        area=head.area,
    )
    for name in ("total_cycles", "compute_cycles", "load_cycles", "drain_cycles",
                 "stall_cycles", "hidden_load_cycles", "mac_ops", "mac_skipped",
                 "pe_busy_cycles", "tiles", "hops_a", "hops_b", "hops_psum",
                 "weight_register_shifts", "operand_injections",
                 "weight_injections", "sram_bytes", "dram_bytes", "sram_hits",
                 "sram_misses", "numpy_seconds", "sim_seconds"):
        setattr(total, name, sum(getattr(r, name) for r in runs))
    total.tile_records = [t for r in runs for t in r.tile_records]
    total.max_abs_err = max(r.max_abs_err for r in runs)
    total.rel_err = float(np.mean([r.rel_err for r in runs]))
    total.operand_sparsity = float(np.mean([r.operand_sparsity for r in runs]))
    total.useful_macs_override = sum(r.useful_macs for r in runs)
    energies = [r.energy for r in runs if r.energy is not None]
    if energies:
        acc = energies[0]
        for e in energies[1:]:
            acc = acc + e
        total.energy = acc
    for r in runs:
        total.notes.extend(r.notes)
    return total


def _bar(pct: float, width: int = 20) -> str:
    filled = int(round(width * max(0.0, min(100.0, pct)) / 100))
    return "#" * filled + "." * (width - filled)
