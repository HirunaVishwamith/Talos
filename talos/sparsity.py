"""Structured sparsity: the kind that buys *time*.

There are two sparsity stories and they are not the same story.

**Unstructured** (``PEConfig(zero_skip=True)``) -- gate the multiplier when an
operand is zero.  The PE still gets clocked, the schedule is unchanged, the
tile takes exactly as long.  You save energy.  You save no cycles.  This
surprises people every time, and it is why "90% sparse" models so often run at
dense speed.

**Structured** (this module) -- constrain *where* the zeros are allowed to be,
so the hardware can skip them statically.  Keep 2 of every 4 weights along K,
compress the survivors, and the K dimension literally halves: half the cycles,
half the MACs, half the weight bytes.  The cost is accuracy, because you have
told the pruner where it may and may not remove things.

What this implements, and how it differs from Ampere
----------------------------------------------------
NVIDIA's 2:4 sparse tensor cores pick 2-of-4 *per output lane*, so different
columns can keep different slots, and each lane muxes its own activation out of
the 4 candidates.

A systolic row is a shared bus.  Every PE in row ``i`` sees the same activation,
so per-column selection would need all 4 candidates on the wire plus a mux in
every PE -- 4x the activation wire width to buy 2x the compute.  So this model
uses **block-structured** sparsity: the 2-of-4 choice is shared across the
columns of a tile, which keeps the bus one element wide and makes the gather a
pure host-side reindex.

That is a real design point (several inference accelerators do exactly this),
and it is strictly *coarser* than Ampere's, so it costs more accuracy for the
same 2x. Making the finer version work -- wide activation bus, per-PE mux, and
the wire energy that implies -- is one of the better exercises in this project.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

__all__ = ["SparsityConfig", "structured_prune", "compress_along_k"]


@dataclass(frozen=True)
class SparsityConfig:
    """Keep ``keep`` of every ``group`` weights along the K dimension."""

    keep: int = 2
    group: int = 4

    def __post_init__(self) -> None:
        if not (1 <= self.keep < self.group):
            raise ValueError(
                f"need 1 <= keep < group, got {self.keep}:{self.group}"
            )

    @property
    def ratio(self) -> float:
        """Fraction of weights surviving -- and of the cycles you will pay."""
        return self.keep / self.group

    @property
    def speedup(self) -> float:
        return self.group / self.keep

    def __str__(self) -> str:
        return f"{self.keep}:{self.group}"


def structured_prune(B: np.ndarray, cfg: SparsityConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Zero all but the ``keep`` most important rows in each group of ``group``.

    Importance is the L2 norm of the row *across the whole tile's columns*,
    because the surviving indices have to be shared -- that is the block
    constraint. Returns ``(pruned, keep_index)`` where ``keep_index`` has shape
    ``(n_groups, keep)`` and holds the surviving K indices per group.
    """
    K = B.shape[0]
    g, k = cfg.group, cfg.keep
    n_groups = (K + g - 1) // g

    pruned = np.zeros_like(B)
    keep_idx = np.zeros((n_groups, k), dtype=np.int64)

    for gi in range(n_groups):
        lo, hi = gi * g, min((gi + 1) * g, K)
        block = B[lo:hi]
        score = np.linalg.norm(block, axis=1)
        n_keep = min(k, hi - lo)
        # argsort descending, then sort the winners back into K order so the
        # compressed stream stays monotonic (a real gather unit wants that).
        winners = np.sort(np.argsort(-score)[:n_keep])
        for slot in range(k):
            src = winners[slot] if slot < n_keep else winners[-1] if n_keep else 0
            keep_idx[gi, slot] = lo + src
        for w in winners:
            pruned[lo + w] = block[w]
    return pruned, keep_idx


def compress_along_k(A: np.ndarray, B: np.ndarray, cfg: SparsityConfig
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prune ``B`` and gather both operands down to the surviving K indices.

    Returns ``(A_gathered, B_compressed, kept_indices)``.  The GEMM that comes
    back is mathematically identical to multiplying by the pruned ``B``, but
    with a K dimension that is ``keep/group`` of the original -- so the array
    does proportionally less work in proportionally fewer cycles.
    """
    K = B.shape[0]
    pruned, keep_idx = structured_prune(B, cfg)

    flat = keep_idx.reshape(-1)
    # Groups at the tail may be short; drop indices past the real K.
    flat = flat[flat < K]
    # A repeated index would double-count; keep first occurrences in order.
    _, first = np.unique(flat, return_index=True)
    kept = flat[np.sort(first)]

    return (np.ascontiguousarray(A[:, kept]),
            np.ascontiguousarray(pruned[kept]),
            kept)
