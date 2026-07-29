"""Demo workloads.

Everything an accelerator does is GEMM wearing a costume, so each of these
lowers to one or more calls into :meth:`HostController.matmul`.  The non-GEMM
parts (ReLU, softmax, im2col) run on the host, which is exactly the division
of labour a real TPU has with its CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from .host import HostController
from .metrics import RunStats, aggregate

__all__ = [
    "WorkloadResult", "gemm", "mlp", "attention_head", "conv2d",
    "WORKLOADS", "run_workload",
]


@dataclass
class WorkloadResult:
    name: str
    output: np.ndarray
    reference: np.ndarray
    stats: RunStats
    per_gemm: List[RunStats]

    @property
    def max_abs_err(self) -> float:
        return float(np.max(np.abs(self.output - self.reference)))


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------

def gemm(host: HostController, M: int = 64, K: int = 64, N: int = 64,
         seed: int = 0) -> WorkloadResult:
    """Plain dense matrix multiply -- the baseline everything else is measured
    against."""
    rng = _rng(seed)
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))
    C, st = host.matmul(A, B)
    st.label = f"GEMM  ({M}x{K}) @ ({K}x{N})"
    return WorkloadResult("gemm", C, A @ B, st, [st])


def mlp(host: HostController, batch: int = 32,
        dims: Sequence[int] = (64, 128, 64, 10), seed: int = 0) -> WorkloadResult:
    """A small feed-forward net: every layer is a GEMM, ReLU on the host.

    Watch the utilization drop on the last layer -- a 10-wide output cannot
    fill a 16-wide array, which is the classic "narrow layer wastes the array"
    problem you solve with a different tiling or a smaller array.
    """
    rng = _rng(seed)
    x = rng.standard_normal((batch, dims[0]))
    weights = [
        rng.standard_normal((dims[i], dims[i + 1])) / np.sqrt(dims[i])
        for i in range(len(dims) - 1)
    ]

    runs: List[RunStats] = []
    h = x
    ref = x
    for idx, W in enumerate(weights):
        h, st = host.matmul(h, W)
        st.label = f"MLP layer {idx}  ({h.shape[0]}x{W.shape[0]}) @ {W.shape}"
        runs.append(st)
        ref = ref @ W
        if idx < len(weights) - 1:              # ReLU between layers
            h = np.maximum(h, 0.0)
            ref = np.maximum(ref, 0.0)

    total = aggregate(runs, label=f"MLP  batch={batch}  dims={tuple(dims)}")
    return WorkloadResult("mlp", h, ref, total, runs)


def attention_head(host: HostController, seq: int = 32, dim: int = 32,
                   seed: int = 0) -> WorkloadResult:
    """One self-attention head: ``softmax(Q K^T / sqrt(d)) V``.

    Two GEMMs with very different shapes -- ``(S,d)@(d,S)`` is short-and-wide
    while ``(S,S)@(S,d)`` is the reverse -- so a single fixed array size cannot
    be ideal for both.  That tension is why real designs care so much about
    tiling policy.
    """
    rng = _rng(seed)
    Q = rng.standard_normal((seq, dim)) / np.sqrt(dim)
    Kt = rng.standard_normal((seq, dim)) / np.sqrt(dim)
    V = rng.standard_normal((seq, dim))

    scores, st1 = host.matmul(Q, Kt.T)
    st1.label = f"attn QK^T  ({seq}x{dim}) @ ({dim}x{seq})"
    scores = scores / np.sqrt(dim)
    probs = _softmax(scores)

    out, st2 = host.matmul(probs, V)
    st2.label = f"attn PV    ({seq}x{seq}) @ ({seq}x{dim})"

    ref_scores = (Q @ Kt.T) / np.sqrt(dim)
    ref = _softmax(ref_scores) @ V

    total = aggregate([st1, st2], label=f"attention head  seq={seq} dim={dim}")
    return WorkloadResult("attention", out, ref, total, [st1, st2])


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def conv2d(host: HostController, h: int = 12, w: int = 12, cin: int = 8,
           cout: int = 16, k: int = 3, seed: int = 0) -> WorkloadResult:
    """A 2-D convolution lowered to GEMM via im2col.

    im2col replicates every input pixel ``k*k`` times, so the patch matrix is
    ~9x the input for a 3x3 kernel.  The array never sees a convolution -- it
    sees a tall skinny GEMM, and pays for that replication in DRAM traffic.
    Turn the memory model on and the arithmetic intensity tells the story.
    """
    rng = _rng(seed)
    x = rng.standard_normal((h, w, cin))
    kern = rng.standard_normal((k, k, cin, cout)) / np.sqrt(k * k * cin)

    oh, ow = h - k + 1, w - k + 1
    patches = np.empty((oh * ow, k * k * cin))
    for i in range(oh):
        for j in range(ow):
            patches[i * ow + j] = x[i:i + k, j:j + k, :].ravel()
    kmat = kern.reshape(k * k * cin, cout)

    y, st = host.matmul(patches, kmat)
    st.label = (f"conv2d {h}x{w}x{cin} -> {oh}x{ow}x{cout}, {k}x{k}"
                f"  (im2col {patches.shape} @ {kmat.shape})")
    ref = patches @ kmat
    return WorkloadResult(
        "conv2d", y.reshape(oh, ow, cout), ref.reshape(oh, ow, cout), st, [st]
    )


WORKLOADS = {
    "gemm": gemm,
    "mlp": mlp,
    "attention": attention_head,
    "conv2d": conv2d,
}


def run_workload(name: str, host: HostController, **kwargs) -> WorkloadResult:
    try:
        fn = WORKLOADS[name]
    except KeyError:
        raise ValueError(
            f"unknown workload {name!r}; choose from {sorted(WORKLOADS)}"
        ) from None
    return fn(host, **kwargs)
