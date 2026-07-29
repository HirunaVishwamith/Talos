"""Tile schedulers: the skew arithmetic that makes a systolic array work.

Each runner takes a mesh and one tile of work, injects operands at the right
cycles, and returns the result plus the cycles it burned.  Nothing here knows
about tiling a *big* matmul -- that is the host's job (see host.py).

The whole trick in every dataflow below is the same: an element injected at
the west edge of row ``i`` on cycle ``t`` reaches PE(i, j) on cycle ``t + j``,
and an element injected at the north edge of column ``j`` on cycle ``t``
reaches PE(i, j) on cycle ``t + i``.  So to make ``A[i,k]`` meet ``B[k,j]``
inside PE(i,j) you inject them at cycles ``k + i`` and ``k + j`` respectively.
Everything else is bookkeeping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .array import Dataflow, SystolicArray

__all__ = ["TileResult", "run_os_tile", "run_ws_tile", "run_is_tile", "run_tile"]


@dataclass
class TileResult:
    values: np.ndarray
    cycles: int
    load_cycles: int = 0
    drain_cycles: int = 0

    @property
    def compute_cycles(self) -> int:
        return self.cycles - self.load_cycles - self.drain_cycles


def _cell(arr: np.ndarray, i: int, j: int):
    """Fetch a tile element as a native Python scalar (PEs hold scalars)."""
    return arr[i, j].item()


# ---------------------------------------------------------------------------
# output stationary
# ---------------------------------------------------------------------------

def run_os_tile(
    array: SystolicArray,
    a_tile: np.ndarray,
    b_tile: np.ndarray,
    *,
    accumulate: bool = False,
    drain: bool = True,
) -> TileResult:
    """``C_tile[i,j] += sum_k a_tile[i,k] * b_tile[k,j]``, accumulated in-PE.

    ``a_tile`` is (R', K) with R' <= array.rows; ``b_tile`` is (K, C') with
    C' <= array.cols.  Unused rows/columns simply never receive data, so they
    show up as genuine idle PEs in the utilization numbers.
    """
    if array.dataflow is not Dataflow.OUTPUT_STATIONARY:
        raise ValueError("array is not configured output-stationary")
    r, k = a_tile.shape
    k2, c = b_tile.shape
    if k != k2:
        raise ValueError(f"inner dims disagree: {a_tile.shape} @ {b_tile.shape}")
    if r > array.rows or c > array.cols:
        raise ValueError(f"tile {r}x{c} does not fit {array.rows}x{array.cols}")

    array.clear_ports()
    if not accumulate:
        array.clear_psums()

    start = array.cycle
    array.phase = "compute"
    # Last MAC happens at t = (K-1) + (R-1) + (C-1).
    for t in range(k + r + c - 2):
        for i in range(r):
            kk = t - i
            if 0 <= kk < k:
                array.inject_west(i, _cell(a_tile, i, kk))
        for j in range(c):
            kk = t - j
            if 0 <= kk < k:
                array.inject_north(j, _cell(b_tile, kk, j))
        array.step()

    if drain:
        before = array.cycle
        values = array.drain_psums_south()[:r, :c]
        drain_cycles = array.cycle - before
    else:
        values = array.read_psums()[:r, :c]
        drain_cycles = 0

    return TileResult(
        values=values,
        cycles=array.cycle - start,
        drain_cycles=drain_cycles,
    )


# ---------------------------------------------------------------------------
# weight stationary (and, by transposition, input stationary)
# ---------------------------------------------------------------------------

def run_ws_tile(
    array: SystolicArray,
    stream: np.ndarray,
    stationary: np.ndarray,
    *,
    preloaded: bool = False,
    psum_seed: Optional[np.ndarray] = None,
) -> TileResult:
    """``result = stream @ stationary`` with ``stationary`` resident in the PEs.

    ``stationary`` is (R', C') mapped onto PE(i, j); ``stream`` is (M, R').
    Activation ``stream[m, i]`` enters the west edge of row ``i`` at cycle
    ``m + i``; the partial sum for output row ``m`` walks down column ``j`` in
    lockstep with it and leaves the south edge at cycle ``m + rows - 1 + j``.

    ``psum_seed`` (M, C') is injected at the north psum port, which chains
    K-tiles inside the array instead of accumulating them on the host.
    """
    if array.dataflow is Dataflow.OUTPUT_STATIONARY:
        raise ValueError("array is configured output-stationary")
    kdim, c = stationary.shape
    m, kdim2 = stream.shape
    if kdim != kdim2:
        raise ValueError(f"inner dims disagree: {stream.shape} @ {stationary.shape}")
    if kdim > array.rows or c > array.cols:
        raise ValueError(
            f"stationary tile {kdim}x{c} does not fit {array.rows}x{array.cols}"
        )

    start = array.cycle
    load_cycles = 0
    if not preloaded:
        array.clear_ports()
        load_cycles = array.load_weight_tile(stationary)

    array.clear_ports()
    array.phase = "compute"
    rows = array.rows
    out = np.zeros((m, c), dtype=np.float64)

    # Streaming ends when the last activation has crossed the last column; the
    # psum tail then needs to walk the remaining rows out of the south edge.
    total = m + rows + c - 2
    for t in range(total):
        for i in range(kdim):
            mm = t - i
            if 0 <= mm < m:
                array.inject_west(i, _cell(stream, mm, i))
        if psum_seed is not None:
            for j in range(c):
                mm = t - j
                if 0 <= mm < m:
                    array.inject_north_psum(j, _cell(psum_seed, mm, j))
        array.step()
        # south_psum_out was refreshed by this cycle's commit
        for j in range(c):
            mm = t - (rows - 1) - j
            if 0 <= mm < m:
                v = array.south_psum_out[j]
                if v is not None:
                    out[mm, j] = float(v)

    return TileResult(
        values=out,
        cycles=array.cycle - start,
        load_cycles=load_cycles,
    )


def run_is_tile(
    array: SystolicArray,
    a_tile: np.ndarray,
    b_tile: np.ndarray,
    *,
    preloaded: bool = False,
) -> TileResult:
    """Input-stationary: ``a_tile`` (M, K) is resident, ``b_tile`` (K, N) streams.

    This is the exact transpose-dual of weight-stationary -- we hold A^T in the
    PEs and stream B^T -- so it reuses the same datapath and the same skew.
    What changes is the *reuse pattern*: the resident operand is now the
    activation tile, which pays off when M is small and N is large (a single
    query against many keys, say) instead of the other way round.
    """
    res = run_ws_tile(
        array,
        np.ascontiguousarray(b_tile.T),
        np.ascontiguousarray(a_tile.T),
        preloaded=preloaded,
    )
    return TileResult(
        values=np.ascontiguousarray(res.values.T),
        cycles=res.cycles,
        load_cycles=res.load_cycles,
        drain_cycles=res.drain_cycles,
    )


def run_tile(array: SystolicArray, a_tile: np.ndarray, b_tile: np.ndarray, **kw):
    """Dispatch on the array's configured dataflow."""
    if array.dataflow is Dataflow.OUTPUT_STATIONARY:
        return run_os_tile(array, a_tile, b_tile, **kw)
    if array.dataflow is Dataflow.WEIGHT_STATIONARY:
        return run_ws_tile(array, a_tile, b_tile, **kw)
    return run_is_tile(array, a_tile, b_tile, **kw)
