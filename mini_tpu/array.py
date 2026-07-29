"""The parametric R x C systolic mesh.

The array knows about *space and time* -- who is wired to whom, and what one
clock edge means -- and nothing about matrix multiplication.  All the
"which element goes where, when" scheduling lives in :mod:`mini_tpu.dataflow`.

Timing model
------------
Every cycle is two phases:

1. **compute** -- every PE reads its input latches, does its MAC, and writes
   its output latches.  All PEs see the same pre-edge state, so the order we
   iterate them in cannot matter.
2. **commit** -- output latches are copied into the neighbours' input latches
   and into the edge-observation registers.

That means one PE-to-PE hop costs exactly one cycle, which is what makes the
skew arithmetic in the runners work out.  The host injects into the west/north
edge latches *before* calling :meth:`step`, so an injection at cycle ``t`` is
consumed by the compute phase of cycle ``t``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional, Sequence

import numpy as np

from .datatypes import NumericFormat
from .pe import PEConfig, ProcessingElement

__all__ = ["Dataflow", "Frame", "SystolicArray"]


class Dataflow(str, Enum):
    """Which operand stays put.

    OUTPUT_STATIONARY
        Partial sums never move during a tile; both operands stream.  Cheapest
        psum traffic, but every operand element is re-broadcast per tile and
        the array must be drained between output tiles.
    WEIGHT_STATIONARY
        Weights are resident (the classic TPUv1 choice).  Activations stream
        east, partial sums stream south.  Great when one operand is reused
        across many rows of the other -- i.e. batched inference.
    INPUT_STATIONARY
        The transpose-dual of weight-stationary: the *activation* tile is
        resident and the weights stream.  Mechanically it reuses the same PE
        datapath; only the host-side mapping differs (see dataflow.py).
    """

    OUTPUT_STATIONARY = "os"
    WEIGHT_STATIONARY = "ws"
    INPUT_STATIONARY = "is"


@dataclass
class Frame:
    """One cycle's worth of visualizable state."""

    cycle: int
    phase: str                 # "load" | "compute" | "drain"
    tile: int
    active: np.ndarray         # (R, C) bool  -- PE performed a MAC
    psum: np.ndarray           # (R, C) float -- accumulator contents
    a_in: np.ndarray           # (R, C) float -- value on the west input port
    b_in: np.ndarray           # (R, C) float -- value on the north input port
    weight: np.ndarray         # (R, C) float -- resident weight
    west_inject: np.ndarray    # (R,)  float -- entering the west edge
    north_inject: np.ndarray   # (C,)  float -- entering the north edge
    south_out: np.ndarray      # (C,)  float -- leaving the south edge
    note: str = ""


_NAN = float("nan")


def _num(v) -> float:
    return _NAN if v is None else float(v)


@dataclass
class ArrayStats:
    cycles: int = 0
    mac_ops: int = 0
    mac_skipped: int = 0
    pe_busy_cycles: int = 0
    hops_a: int = 0        # west->east operand transfers
    hops_b: int = 0        # north->south operand transfers
    hops_psum: int = 0     # north->south partial-sum transfers
    weight_loads: int = 0  # register-to-register weight shifts
    # Edge injections are the array's reads from the scratchpad: one operand
    # element crossing the boundary into the mesh.  Counting them separately
    # from the internal hops is what lets the energy model tell on-chip
    # buffer traffic apart from PE-to-PE traffic.
    injections_operand: int = 0
    injections_psum: int = 0
    injections_weight: int = 0
    active_per_cycle: List[int] = field(default_factory=list)
    phase_per_cycle: List[str] = field(default_factory=list)


class SystolicArray:
    """R x C mesh of :class:`ProcessingElement`."""

    def __init__(
        self,
        rows: int,
        cols: int,
        fmt: NumericFormat,
        dataflow: Dataflow = Dataflow.OUTPUT_STATIONARY,
        pe_config: Optional[PEConfig] = None,
    ):
        if rows < 1 or cols < 1:
            raise ValueError("array must be at least 1x1")
        self.rows = rows
        self.cols = cols
        self.fmt = fmt
        self.dataflow = Dataflow(dataflow)
        self.pe_config = pe_config or PEConfig()

        self.pes: List[List[ProcessingElement]] = [
            [ProcessingElement(i, j, fmt, self.pe_config) for j in range(cols)]
            for i in range(rows)
        ]
        self._flat = [pe for row in self.pes for pe in row]

        # edge observation registers, refreshed every commit
        self.east_out: List[object] = [None] * rows
        self.south_out: List[object] = [None] * cols
        self.south_psum_out: List[object] = [None] * cols

        self.cycle = 0
        self.tile = 0
        self.phase = "compute"
        self.stats = ArrayStats()

        self._recorder: Optional[Callable[[Frame], None]] = None
        self._last_west: List[object] = [None] * rows
        self._last_north: List[object] = [None] * cols

    # ------------------------------------------------------------------
    # setup / teardown
    # ------------------------------------------------------------------

    def reset(self, *, keep_stats: bool = False) -> None:
        for pe in self._flat:
            pe.reset()
        self.east_out = [None] * self.rows
        self.south_out = [None] * self.cols
        self.south_psum_out = [None] * self.cols
        self.cycle = 0
        self.phase = "compute"
        if not keep_stats:
            self.stats = ArrayStats()

    def clear_psums(self) -> None:
        for pe in self._flat:
            pe.clear_psum()

    def clear_ports(self) -> None:
        """Flush every wire.  Used between tiles so a stale operand can never
        leak across a tile boundary (which would silently corrupt results)."""
        for pe in self._flat:
            pe.clear_ports()
        self.east_out = [None] * self.rows
        self.south_out = [None] * self.cols
        self.south_psum_out = [None] * self.cols
        self._last_west = [None] * self.rows
        self._last_north = [None] * self.cols

    def set_recorder(self, fn: Optional[Callable[[Frame], None]]) -> None:
        """Install a per-cycle trace callback (used by the visualizer)."""
        self._recorder = fn

    # ------------------------------------------------------------------
    # injection
    # ------------------------------------------------------------------

    def inject_west(self, row: int, value) -> None:
        self.pes[row][0].in_a = value
        self._last_west[row] = value
        self.stats.injections_operand += 1

    def inject_north(self, col: int, value) -> None:
        self.pes[0][col].in_b = value
        self._last_north[col] = value
        self.stats.injections_operand += 1

    def inject_north_psum(self, col: int, value) -> None:
        self.pes[0][col].in_psum = value
        self.stats.injections_psum += 1

    # ------------------------------------------------------------------
    # one clock
    # ------------------------------------------------------------------

    def step(self, note: str = "") -> Optional[Frame]:
        compute = (
            ProcessingElement.compute_os
            if self.dataflow is Dataflow.OUTPUT_STATIONARY
            else ProcessingElement.compute_ws
        )
        for pe in self._flat:
            compute(pe)

        active = sum(1 for pe in self._flat if pe.active)
        self.stats.active_per_cycle.append(active)
        self.stats.phase_per_cycle.append(self.phase)
        self.stats.cycles += 1

        frame = self._capture(note) if self._recorder is not None else None
        self._commit()
        self.cycle += 1
        if frame is not None:
            self._recorder(frame)
        return frame

    def _commit(self) -> None:
        rows, cols = self.rows, self.cols
        pes = self.pes
        st = self.stats

        # Snapshot the outputs first: neighbours must all see pre-edge values.
        out_a = [[pes[i][j].out_a for j in range(cols)] for i in range(rows)]
        out_b = [[pes[i][j].out_b for j in range(cols)] for i in range(rows)]
        out_p = [[pes[i][j].out_psum for j in range(cols)] for i in range(rows)]

        self.east_out = [out_a[i][cols - 1] for i in range(rows)]
        self.south_out = [out_b[rows - 1][j] for j in range(cols)]
        self.south_psum_out = [out_p[rows - 1][j] for j in range(cols)]

        for i in range(rows):
            for j in range(cols):
                pe = pes[i][j]
                left = out_a[i][j - 1] if j > 0 else None
                up_b = out_b[i - 1][j] if i > 0 else None
                up_p = out_p[i - 1][j] if i > 0 else None
                pe.in_a = left
                pe.in_b = up_b
                pe.in_psum = up_p
                if left is not None:
                    st.hops_a += 1
                if up_b is not None:
                    st.hops_b += 1
                if up_p is not None:
                    st.hops_psum += 1

        self._last_west = [None] * rows
        self._last_north = [None] * cols

    # ------------------------------------------------------------------
    # weight / stationary-operand load
    # ------------------------------------------------------------------

    def shift_weights_in(self, top_values: Sequence, *, shadow: bool = False) -> None:
        """Advance the resident-operand shift chain by one row.

        Real weight FIFOs are register-to-register within a column, so a full
        R-row tile loads in exactly R cycles rather than R hops of wire delay.
        Push the *bottom* row first: after R calls, PE(i, j) holds
        ``tile[i][j]``.
        """
        attr = "weight_shadow" if shadow else "weight"
        for j in range(self.cols):
            for i in range(self.rows - 1, 0, -1):
                setattr(self.pes[i][j], attr, getattr(self.pes[i - 1][j], attr))
            v = top_values[j] if j < len(top_values) else None
            setattr(self.pes[0][j], attr, v)
            if v is not None:
                self.stats.injections_weight += 1
        # Every PE in every column clocks its weight register on a shift, so a
        # full R-row tile costs R*R*C register writes -- often comparable to
        # the MAC count itself.  That cost is exactly why broadcast weight
        # buses exist as an alternative to shift chains.
        self.stats.weight_loads += self.rows * self.cols

    def swap_weights(self) -> None:
        for pe in self._flat:
            pe.swap_weights()

    def load_weight_tile(self, tile: np.ndarray, *, shadow: bool = False,
                         charge_cycles: bool = True, phase: str = "load") -> int:
        """Shift a (<=R, <=C) tile in from the north.  Returns cycles spent.

        ``charge_cycles=False`` performs the shift without advancing the clock.
        That models a *double-buffered* weight load: the shadow register chain
        was filling underneath the previous tile's compute, which we already
        simulated, so charging for it again would double-count.  The host is
        responsible for checking the overlap was actually long enough.

        Switching weight tiles squashes whatever is still in flight.  A tile's
        stream only runs long enough to push its *own* columns out, so
        activations can still be crossing PEs to the right of the loaded
        region when it ends.  Those belong to the finished tile -- letting them
        meet the new weights would both corrupt results and inflate the MAC
        count.  Real arrays kill them with a valid-bit squash, which is free.
        """
        self.clear_ports()
        prev_phase, self.phase = self.phase, phase
        r = tile.shape[0]
        # Push bottom-up; leading Nones flush the chain when the tile is short.
        rows_to_push = [None] * (self.rows - r) + [
            [tile[i, j].item() if j < tile.shape[1] else None
             for j in range(self.cols)]
            for i in range(r - 1, -1, -1)
        ]
        for vals in rows_to_push:
            self.shift_weights_in(vals or [None] * self.cols, shadow=shadow)
            if charge_cycles:
                self.step(note="weight load")
        self.phase = prev_phase
        return self.rows if charge_cycles else 0

    # ------------------------------------------------------------------
    # readout
    # ------------------------------------------------------------------

    def read_psums(self) -> np.ndarray:
        """Peek at every accumulator (zero-cycle, non-physical -- use
        :meth:`drain_psums_south` when you want the cost counted)."""
        out = np.zeros((self.rows, self.cols), dtype=np.float64)
        for i in range(self.rows):
            for j in range(self.cols):
                out[i, j] = float(self.pes[i][j].psum)
        return out

    def drain_psums_south(self) -> np.ndarray:
        """Shift accumulators out of the south edge, one row per cycle.

        Costs R cycles and clears the array, which is what an output-stationary
        array actually pays between output tiles.
        """
        prev_phase, self.phase = self.phase, "drain"
        out = np.zeros((self.rows, self.cols), dtype=np.float64)
        for d in range(self.rows):
            src_row = self.rows - 1 - d
            for j in range(self.cols):
                out[src_row, j] = float(self.pes[self.rows - 1][j].psum)
            for j in range(self.cols):
                for i in range(self.rows - 1, 0, -1):
                    self.pes[i][j].psum = self.pes[i - 1][j].psum
                self.pes[0][j].psum = self.fmt.zero
                self.stats.hops_psum += self.rows
            self.step(note="psum drain")
        self.phase = prev_phase
        return out

    # ------------------------------------------------------------------
    # tracing
    # ------------------------------------------------------------------

    def _capture(self, note: str) -> Frame:
        rows, cols = self.rows, self.cols
        active = np.zeros((rows, cols), dtype=bool)
        psum = np.zeros((rows, cols))
        a_in = np.full((rows, cols), _NAN)
        b_in = np.full((rows, cols), _NAN)
        weight = np.full((rows, cols), _NAN)
        for i in range(rows):
            for j in range(cols):
                pe = self.pes[i][j]
                active[i, j] = pe.active
                psum[i, j] = float(pe.psum)
                a_in[i, j] = _num(pe.in_a)
                b_in[i, j] = _num(pe.in_b if self.dataflow is Dataflow.OUTPUT_STATIONARY
                                  else pe.in_psum)
                weight[i, j] = _num(pe.weight)
        return Frame(
            cycle=self.cycle,
            phase=self.phase,
            tile=self.tile,
            active=active,
            psum=psum,
            a_in=a_in,
            b_in=b_in,
            weight=weight,
            west_inject=np.array([_num(v) for v in self._last_west]),
            north_inject=np.array([_num(v) for v in self._last_north]),
            south_out=np.array([_num(v) for v in self.south_psum_out]),
            note=note,
        )

    # ------------------------------------------------------------------

    @property
    def num_pes(self) -> int:
        return self.rows * self.cols

    def totals(self) -> dict:
        return {
            "mac_ops": sum(pe.mac_ops for pe in self._flat),
            "mac_skipped": sum(pe.mac_skipped for pe in self._flat),
            "pe_busy_cycles": sum(pe.busy_cycles for pe in self._flat),
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"<SystolicArray {self.rows}x{self.cols} {self.dataflow.value} "
            f"{self.fmt.name} cycle={self.cycle}>"
        )
