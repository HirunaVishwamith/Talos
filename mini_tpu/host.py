"""Host controller: tiling, staging, and orchestration.

The array only knows how to chew one tile.  Everything about turning a real
``(M,K) @ (K,N)`` into a sequence of tiles that fit -- and keeping the array
fed while doing it -- happens here.  Each dataflow gets its own loop nest
because the *shape* of the tiling is a consequence of which operand stays put:

===================  ==================  =========================
dataflow             array dims mean     host loops over
===================  ==================  =========================
output stationary    (M_tile, N_tile)    K in chunks, accum in-PE
weight stationary    (K_tile, N_tile)    M streamed through
input stationary     (K_tile, M_tile)    N streamed through
===================  ==================  =========================

Notice how output-stationary pins the *output* tile to the array, so K is free
to be huge, while the other two pin K to the array's row count and therefore
have to accumulate across K-tiles on the host.  That asymmetry drives most of
the cycle-count differences you will see in the reports.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .array import Dataflow, Frame, SystolicArray
from .datatypes import FP32, NumericFormat
from .dataflow import run_os_tile, run_ws_tile
from .memory import MemoryConfig, MemoryModel
from .metrics import RunStats, TileRecord
from .pe import PEConfig
from .power import AreaModel, EnergyModel, TechNode, get_node
from .sparsity import SparsityConfig, compress_along_k

__all__ = ["TPUConfig", "HostController"]


@dataclass
class TPUConfig:
    rows: int = 8
    cols: int = 8
    dataflow: Dataflow = Dataflow.OUTPUT_STATIONARY
    fmt: NumericFormat = FP32
    pe: PEConfig = field(default_factory=PEConfig)
    memory: MemoryConfig = field(default_factory=lambda: MemoryConfig(enabled=False))
    #: output-stationary: how much of K to fold into one tile pass.
    k_tile: Optional[int] = None
    #: weight/input-stationary: how many rows/cols to stream per weight load.
    stream_tile: Optional[int] = None
    #: shift psums out of the south edge (costs R cycles) instead of peeking.
    explicit_drain: bool = True
    clock_hz: float = 1e9
    #: structured weight sparsity, e.g. SparsityConfig(2, 4). Unlike
    #: PEConfig(zero_skip=True) this actually shortens the schedule.
    sparsity: Optional[SparsityConfig] = None
    #: process node for the energy and area models ("45nm".."5nm").
    node: str = "7nm"
    energy_model: Optional[EnergyModel] = None
    area_model: Optional[AreaModel] = None
    #: capture per-cycle frames for the visualizer.
    record: bool = False
    max_frames: int = 6000
    #: keep every Nth cycle when recording.  Stride > 1 samples the *whole*
    #: run evenly instead of filling the buffer with only the first tiles --
    #: critical when Studio changes M/K/N or array size and still needs a
    #: faithful visualization of the schedule that actually ran.
    record_stride: int = 1

    def __post_init__(self) -> None:
        self.dataflow = Dataflow(self.dataflow)
        tech = get_node(self.node)
        self.node = tech.name
        if self.energy_model is None:
            self.energy_model = EnergyModel(node=tech)
        if self.area_model is None:
            self.area_model = AreaModel(node=tech)
        if self.record_stride < 1:
            self.record_stride = 1
        if self.max_frames < 1:
            self.max_frames = 1

    @property
    def tech(self) -> TechNode:
        return get_node(self.node)


class HostController:
    """Drives a :class:`SystolicArray` through a full matmul."""

    def __init__(self, config: Optional[TPUConfig] = None, **kwargs):
        self.config = config or TPUConfig(**kwargs)
        cfg = self.config
        self.array = SystolicArray(
            cfg.rows, cfg.cols, cfg.fmt, cfg.dataflow, cfg.pe
        )
        self.memory = MemoryModel(cfg.memory)
        self.frames: List[Frame] = []
        self._dropped_frames = 0
        self._record_index = 0
        self._effective_stride = 1
        self._tiles: List[TileRecord] = []
        self._result_bytes = 0

    def _note_tile(self, compute_cycles: int, used_rows: int,
                   used_cols: int) -> None:
        """Record how much of the mesh this tile actually mapped work onto.

        Weighted by the tile's compute length, this becomes ``mean_occupancy``
        -- the metric that separates "the array is idle because data is in
        flight" (pipeline) from "the array is idle because the problem does not
        fill it" (padding).  Those two have completely different fixes.
        """
        self._tiles.append(TileRecord(
            compute_cycles=max(0, compute_cycles),
            used_rows=used_rows, used_cols=used_cols,
            array_rows=self.config.rows, array_cols=self.config.cols,
        ))

    # ------------------------------------------------------------------

    def _begin_recording(self) -> None:
        self.frames = []
        self._dropped_frames = 0
        self._record_index = 0
        self._effective_stride = max(1, int(self.config.record_stride))
        if self.config.record:
            self.array.set_recorder(self._on_frame)
        else:
            self.array.set_recorder(None)

    def _on_frame(self, frame: Frame) -> None:
        """Sample frames across the *entire* run into a fixed-size buffer.

        Starts at ``record_stride``.  When the buffer fills, every other kept
        frame is dropped and the stride doubles -- so a long GEMM still yields
        a uniform timeline of ~``max_frames`` samples instead of only the head.
        """
        keep = (self._record_index % self._effective_stride) == 0
        self._record_index += 1
        if not keep:
            return
        if len(self.frames) < self.config.max_frames:
            self.frames.append(frame)
            return
        # Buffer full: decimate history and raise the sampling period so the
        # remaining schedule still has room in the buffer.
        self.frames = self.frames[::2]
        self._effective_stride *= 2
        self._dropped_frames += 1
        # Only append if this cycle still lands on the new stride grid.
        # After decimation we always keep the new sample so the tail is
        # represented; the thinned head already covers earlier time.
        self.frames.append(frame)

    # ------------------------------------------------------------------

    def matmul(self, A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, RunStats]:
        """Run ``A @ B`` on the simulated array.  Returns ``(C, stats)``."""
        A = np.asarray(A)
        B = np.asarray(B)
        if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
            raise ValueError(f"cannot multiply {A.shape} by {B.shape}")

        cfg = self.config
        M, K_full = A.shape
        N = B.shape[1]

        # Structured sparsity is a *schedule* change, applied before tiling:
        # prune the weights to the allowed pattern, then physically drop the
        # pruned K slices from both operands.  The array then runs a genuinely
        # smaller GEMM.  The accuracy cost shows up honestly at the end,
        # because the reference stays the original dense product.
        A_run, B_run = A, B
        if cfg.sparsity is not None:
            A_run, B_run, _ = compress_along_k(
                np.asarray(A, dtype=np.float64),
                np.asarray(B, dtype=np.float64),
                cfg.sparsity,
            )
        K = A_run.shape[1]

        # Quantize / round into the array's native operand format.
        a_ops, a_scale = cfg.fmt.prepare(A_run)
        b_ops, b_scale = cfg.fmt.prepare(B_run)

        self.array.reset()
        self.memory.reset()
        self._begin_recording()
        self._tiles = []
        self._result_bytes = 0

        nz = int(np.count_nonzero(a_ops)) + int(np.count_nonzero(b_ops))
        sparsity = 1.0 - nz / max(a_ops.size + b_ops.size, 1)

        t0 = time.perf_counter()
        if cfg.dataflow is Dataflow.OUTPUT_STATIONARY:
            raw, tiles, load_c, drain_c = self._run_os(a_ops, b_ops)
        elif cfg.dataflow is Dataflow.WEIGHT_STATIONARY:
            raw, tiles, load_c, drain_c = self._run_ws(a_ops, b_ops)
        else:
            raw, tiles, load_c, drain_c = self._run_is(a_ops, b_ops)
        sim_seconds = time.perf_counter() - t0

        C = raw * (a_scale * b_scale)

        t0 = time.perf_counter()
        ref = np.asarray(A, dtype=np.float64) @ np.asarray(B, dtype=np.float64)
        numpy_seconds = time.perf_counter() - t0

        stats = self._collect_stats(
            shape=(M, K, N), tiles=tiles, load_cycles=load_c,
            drain_cycles=drain_c, C=C, ref=ref,
            numpy_seconds=numpy_seconds, sim_seconds=sim_seconds,
            sparsity=sparsity,
        )
        if cfg.sparsity is not None:
            stats.structured_sparsity = str(cfg.sparsity)
            stats.dense_shape = (M, K_full, N)
            stats.notes.append(
                f"{cfg.sparsity} structured sparsity: K compressed "
                f"{K_full} -> {K} ({cfg.sparsity.speedup:.1f}x less work). "
                f"Error below is against the *dense* product, so it includes "
                f"the pruning cost."
            )
        return C, stats

    # ------------------------------------------------------------------
    # dataflow-specific loop nests
    # ------------------------------------------------------------------

    def _tile_bytes(self, tile: np.ndarray) -> int:
        return int(tile.size) * self.config.fmt.operand_bytes

    def _run_os(self, A, B):
        """Output-stationary: pin C[m_tile, n_tile] in the PEs, sweep K."""
        cfg = self.config
        arr = self.array
        M, K = A.shape
        N = B.shape[1]
        tm, tn = cfg.rows, cfg.cols
        tk = cfg.k_tile or K

        C = np.zeros((M, N), dtype=np.float64)
        tiles = load_c = drain_c = 0
        prev_compute = 0

        for m0 in range(0, M, tm):
            m1 = min(m0 + tm, M)
            for n0 in range(0, N, tn):
                n1 = min(n0 + tn, N)
                k_starts = list(range(0, K, tk))
                for idx, k0 in enumerate(k_starts):
                    k1 = min(k0 + tk, K)
                    a_tile = A[m0:m1, k0:k1]
                    b_tile = B[k0:k1, n0:n1]
                    last = idx == len(k_starts) - 1

                    self.memory.request(
                        (("A", m0, k0), self._tile_bytes(a_tile)),
                        (("B", k0, n0), self._tile_bytes(b_tile)),
                    )
                    self.memory.settle()

                    arr.tile = tiles
                    res = run_os_tile(
                        arr, a_tile, b_tile,
                        accumulate=idx > 0,
                        drain=last and cfg.explicit_drain,
                    )
                    prev_compute = res.compute_cycles
                    self.memory.grant_overlap(res.compute_cycles)
                    drain_c += res.drain_cycles
                    tiles += 1
                    self._note_tile(res.compute_cycles, m1 - m0, n1 - n0)
                    if last:
                        C[m0:m1, n0:n1] = res.values
                        nbytes = (m1 - m0) * (n1 - n0) * cfg.fmt.accum_bytes
                        self._result_bytes += nbytes
                        self.memory.writeback(nbytes)
        # The final tile's writeback has nothing after it to settle against;
        # leaving it pending would count its bytes but not its time.
        self.memory.settle()
        return C, tiles, load_c, drain_c

    def _run_ws(self, A, B):
        """Weight-stationary: pin B[k_tile, n_tile], stream rows of A."""
        cfg = self.config
        arr = self.array
        M, K = A.shape
        N = B.shape[1]
        tk, tn = cfg.rows, cfg.cols
        ts = cfg.stream_tile or M

        C = np.zeros((M, N), dtype=np.float64)
        tiles = load_c = 0
        prev_compute = 0
        first_load_done = False

        for k0 in range(0, K, tk):
            k1 = min(k0 + tk, K)
            for n0 in range(0, N, tn):
                n1 = min(n0 + tn, N)
                w_tile = B[k0:k1, n0:n1]

                self.memory.request((("B", k0, n0), self._tile_bytes(w_tile)))

                # Double buffering hides the shift-in behind the previous
                # tile's stream -- but only if that stream ran long enough.
                hide = cfg.pe.double_buffer_weights and first_load_done
                if hide and prev_compute < cfg.rows:
                    load_c += cfg.rows - prev_compute
                    arr.stats.cycles += cfg.rows - prev_compute
                    arr.cycle += cfg.rows - prev_compute
                load_c += arr.load_weight_tile(w_tile, charge_cycles=not hide)
                first_load_done = True

                for m0 in range(0, M, ts):
                    m1 = min(m0 + ts, M)
                    a_tile = A[m0:m1, k0:k1]
                    self.memory.request((("A", m0, k0), self._tile_bytes(a_tile)))
                    self.memory.settle()

                    arr.tile = tiles
                    res = run_ws_tile(arr, a_tile, w_tile, preloaded=True)
                    prev_compute = res.compute_cycles
                    self.memory.grant_overlap(res.compute_cycles)
                    C[m0:m1, n0:n1] += res.values
                    tiles += 1
                    self._note_tile(res.compute_cycles, k1 - k0, n1 - n0)
                    if k1 >= K:
                        nbytes = (m1 - m0) * (n1 - n0) * cfg.fmt.accum_bytes
                        self._result_bytes += nbytes
                        self.memory.writeback(nbytes)
        self.memory.settle()
        return C, tiles, load_c, 0

    def _run_is(self, A, B):
        """Input-stationary: pin A[m_tile, k_tile]^T, stream columns of B.

        Same silicon as weight-stationary, transposed mapping -- so the array
        rows index K and the array *columns* index M.  Reuse now favours a
        small activation tile hit by many weight columns.
        """
        cfg = self.config
        arr = self.array
        M, K = A.shape
        N = B.shape[1]
        tk, tm = cfg.rows, cfg.cols
        ts = cfg.stream_tile or N

        C = np.zeros((M, N), dtype=np.float64)
        tiles = load_c = 0
        prev_compute = 0
        first_load_done = False

        for k0 in range(0, K, tk):
            k1 = min(k0 + tk, K)
            for m0 in range(0, M, tm):
                m1 = min(m0 + tm, M)
                stationary = np.ascontiguousarray(A[m0:m1, k0:k1].T)

                self.memory.request((("A", m0, k0), self._tile_bytes(stationary)))

                hide = cfg.pe.double_buffer_weights and first_load_done
                if hide and prev_compute < cfg.rows:
                    load_c += cfg.rows - prev_compute
                    arr.stats.cycles += cfg.rows - prev_compute
                    arr.cycle += cfg.rows - prev_compute
                load_c += arr.load_weight_tile(stationary, charge_cycles=not hide)
                first_load_done = True

                for n0 in range(0, N, ts):
                    n1 = min(n0 + ts, N)
                    stream = np.ascontiguousarray(B[k0:k1, n0:n1].T)
                    self.memory.request((("B", k0, n0), self._tile_bytes(stream)))
                    self.memory.settle()

                    arr.tile = tiles
                    res = run_ws_tile(arr, stream, stationary, preloaded=True)
                    prev_compute = res.compute_cycles
                    self.memory.grant_overlap(res.compute_cycles)
                    C[m0:m1, n0:n1] += res.values.T
                    tiles += 1
                    self._note_tile(res.compute_cycles, k1 - k0, m1 - m0)
                    if k1 >= K:
                        nbytes = (m1 - m0) * (n1 - n0) * cfg.fmt.accum_bytes
                        self._result_bytes += nbytes
                        self.memory.writeback(nbytes)
        self.memory.settle()
        return C, tiles, load_c, 0

    # ------------------------------------------------------------------

    def _collect_stats(self, *, shape, tiles, load_cycles, drain_cycles,
                       C, ref, numpy_seconds, sim_seconds, sparsity) -> RunStats:
        cfg = self.config
        arr = self.array
        totals = arr.totals()
        st = arr.stats
        stall = self.memory.stall_cycles
        total = st.cycles + stall

        # Scratchpad traffic: everything the array pulled across its boundary,
        # plus the DRAM fills that landed in the buffer, plus result writeback.
        sram_bytes = (
            (st.injections_operand + st.injections_weight) * cfg.fmt.operand_bytes
            + st.injections_psum * cfg.fmt.accum_bytes
            + self.memory.dram_bytes
            + self._result_bytes
        )

        area = cfg.area_model.evaluate(
            fmt_name=cfg.fmt.name,
            num_pes=cfg.rows * cfg.cols,
            scratchpad_bytes=cfg.memory.scratchpad_bytes,
        )
        # Output-stationary is the only dataflow with a live accumulator inside
        # the PE; the streaming ones carry the partial sum on the wire instead,
        # which is already charged as a psum hop.
        accum_updates = (totals["mac_ops"]
                         if cfg.dataflow is Dataflow.OUTPUT_STATIONARY else 0)
        energy = cfg.energy_model.evaluate(
            fmt_name=cfg.fmt.name,
            operand_bytes=cfg.fmt.operand_bytes,
            accum_bytes=cfg.fmt.accum_bytes,
            mac_ops=totals["mac_ops"],
            accumulator_updates=accum_updates,
            pe_hops=st.hops_a + st.hops_b,
            psum_hops=st.hops_psum,
            weight_register_shifts=st.weight_loads,
            sram_bytes=sram_bytes,
            dram_bytes=self.memory.dram_bytes,
            scratchpad_bytes=cfg.memory.scratchpad_bytes,
            total_cycles=total,
            clock_hz=cfg.clock_hz,
            area_mm2=area.total_mm2,
        )

        # Peak power: what the datapath would draw with every PE retiring a
        # MAC every cycle.  Built from unit costs, never from this run's
        # ratios, so it describes the hardware rather than the workload.
        em = cfg.energy_model
        n_pe = cfg.rows * cfg.cols
        per_cycle_pj = n_pe * em.mac_pj(cfg.fmt.name)
        if cfg.dataflow is Dataflow.OUTPUT_STATIONARY:
            # local accumulate, and both operands forwarded to a neighbour
            per_cycle_pj += n_pe * em.accum_pj(cfg.fmt.accum_bytes)
            per_cycle_pj += 2 * n_pe * em.pe_hop_pj(cfg.fmt.operand_bytes)
        else:
            # activation forwarded east, partial sum forwarded south
            per_cycle_pj += n_pe * em.pe_hop_pj(cfg.fmt.operand_bytes)
            per_cycle_pj += n_pe * em.pe_hop_pj(cfg.fmt.accum_bytes)
        per_cycle_pj *= (1.0 + em.uncore_fraction)
        leak_w = (area.total_mm2 * em.node.leakage_w_per_mm2)
        peak_power_w = per_cycle_pj * 1e-12 * cfg.clock_hz + leak_w

        denom = np.maximum(np.abs(ref), 1e-12)
        stats = RunStats(
            rows=cfg.rows,
            cols=cfg.cols,
            dataflow=cfg.dataflow.value,
            fmt=cfg.fmt.name,
            shape=shape,
            total_cycles=total,
            compute_cycles=st.cycles - load_cycles - drain_cycles,
            load_cycles=load_cycles,
            drain_cycles=drain_cycles,
            stall_cycles=stall,
            mac_ops=totals["mac_ops"],
            mac_skipped=totals["mac_skipped"],
            pe_busy_cycles=totals["pe_busy_cycles"],
            tiles=tiles,
            tile_records=list(self._tiles),
            hops_a=st.hops_a,
            hops_b=st.hops_b,
            hops_psum=st.hops_psum,
            weight_register_shifts=st.weight_loads,
            operand_injections=st.injections_operand,
            weight_injections=st.injections_weight,
            sram_bytes=sram_bytes,
            dram_bytes=self.memory.dram_bytes,
            sram_hits=self.memory.pad.hits,
            sram_misses=self.memory.pad.misses,
            scratchpad_bytes=cfg.memory.scratchpad_bytes,
            dram_bw_bytes_per_cycle=(cfg.memory.dram_bw_bytes_per_cycle
                                     if cfg.memory.enabled else 0.0),
            energy=energy,
            area=area,
            node=cfg.node,
            mac_pj=cfg.energy_model.mac_pj(cfg.fmt.name),
            _uncore_fraction=cfg.energy_model.uncore_fraction,
            peak_power_w=peak_power_w,
            dram_pj_per_byte=cfg.energy_model.dram_pj_per_byte(),
            max_abs_err=float(np.max(np.abs(C - ref))) if C.size else 0.0,
            rel_err=float(np.mean(np.abs(C - ref) / denom)) if C.size else 0.0,
            operand_sparsity=sparsity,
            zero_skip_enabled=cfg.pe.zero_skip,
            numpy_seconds=numpy_seconds,
            sim_seconds=sim_seconds,
            clock_hz=cfg.clock_hz,
            operand_bytes=cfg.fmt.operand_bytes,
            accum_bytes=cfg.fmt.accum_bytes,
            per_cycle_active=list(st.active_per_cycle),
        )
        if self.config.record and self.frames:
            # Frames track array steps only; DRAM stall cycles are not stepped
            # on the mesh, so compare coverage to array time, not total+stall.
            array_cycles = max(st.cycles, 1)
            last_cyc = self.frames[-1].cycle
            stats.notes.append(
                f"recorded {len(self.frames):,} frames "
                f"(stride≈{self._effective_stride}, "
                f"span cycles 0..{last_cyc}, "
                f"array={array_cycles:,}, run={total:,})"
            )
            if last_cyc + self._effective_stride < array_cycles * 0.85 and array_cycles > 32:
                stats.notes.append(
                    "frame coverage is sparse -- raise max_frames for a denser trace"
                )


        expected = stats.useful_macs
        issued = stats.mac_ops + stats.mac_skipped
        if issued != expected:
            stats.notes.append(
                f"MAC accounting mismatch: issued {issued:,} vs expected "
                f"{expected:,} -- schedule bug?"
            )
        return stats
