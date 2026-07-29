"""Numeric formats for the Mini-TPU datapath.

A ``NumericFormat`` bundles three things that a real accelerator datapath
couples together:

* the **operand** width feeding the multiplier (what crosses the wires),
* the **accumulator** width inside the PE,
* the **rounding / quantization** rule used to get host data into that format.

The PE calls ``fmt.mac(acc, a, b)`` once per clocked MAC, so the arithmetic
semantics of the simulated hardware live here and nowhere else.  Swapping
``FP32`` for ``INT8`` genuinely changes what the array computes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np

__all__ = [
    "NumericFormat",
    "FP32",
    "BF16",
    "INT8",
    "FORMATS",
    "get_format",
    "bf16_round",
]


# --------------------------------------------------------------------------
# rounding helpers
# --------------------------------------------------------------------------

def bf16_round(x: np.ndarray) -> np.ndarray:
    """Round a float32 array to bfloat16 precision (round-to-nearest-even).

    bfloat16 is float32 with the low 16 mantissa bits chopped, so we can model
    it exactly inside float32 storage: add the round-to-nearest-even bias and
    mask.  Values stay float32 so downstream numpy math is unchanged, but only
    8 mantissa bits are significant -- which is the whole point.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    bits = x.view(np.uint32).astype(np.uint64)
    lsb = (bits >> 16) & 1
    bits = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return (bits & 0xFFFFFFFF).astype(np.uint32).view(np.float32)


def _wrap_int32(v: int) -> int:
    """Two's-complement wrap of a Python int into int32, like real accumulator
    overflow.  Silent wrap (not saturation) matches most MAC arrays."""
    return ((v + 0x80000000) & 0xFFFFFFFF) - 0x80000000


# --------------------------------------------------------------------------
# the format objects
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class NumericFormat:
    name: str
    operand_bits: int
    accum_bits: int
    is_integer: bool
    #: acc, a, b -> acc'   (one fused multiply-accumulate)
    mac: Callable[[object, object, object], object]
    #: host array -> (operand array, scale).  ``value = operand * scale``
    _prepare: Callable[[np.ndarray], Tuple[np.ndarray, float]]
    zero: object = 0.0

    @property
    def operand_bytes(self) -> int:
        return self.operand_bits // 8

    @property
    def accum_bytes(self) -> int:
        return self.accum_bits // 8

    def prepare(self, arr: np.ndarray) -> Tuple[np.ndarray, float]:
        """Convert host data into array-native operands plus a dequant scale."""
        return self._prepare(np.asarray(arr, dtype=np.float64))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<NumericFormat {self.name} e{self.operand_bits}/acc{self.accum_bits}>"


# ---- fp32 -----------------------------------------------------------------
# Rounds the fused product-sum once, which is what an FMA-style MAC does.

def _mac_fp32(acc, a, b):
    return float(np.float32(acc + a * b))


def _prep_fp32(arr):
    return arr.astype(np.float32), 1.0


FP32 = NumericFormat(
    name="fp32",
    operand_bits=32,
    accum_bits=32,
    is_integer=False,
    mac=_mac_fp32,
    _prepare=_prep_fp32,
    zero=0.0,
)


# ---- bf16 -----------------------------------------------------------------
# Operands are bf16; the accumulator stays fp32 (the usual industry choice).

def _prep_bf16(arr):
    return bf16_round(arr.astype(np.float32)), 1.0


BF16 = NumericFormat(
    name="bf16",
    operand_bits=16,
    accum_bits=32,
    is_integer=False,
    mac=_mac_fp32,
    _prepare=_prep_bf16,
    zero=0.0,
)


# ---- int8 -----------------------------------------------------------------
# Symmetric per-tensor quantization, int32 accumulate with real wraparound.

def _mac_int8(acc, a, b):
    return _wrap_int32(acc + a * b)


def _prep_int8(arr):
    amax = float(np.max(np.abs(arr))) if arr.size else 0.0
    scale = (amax / 127.0) if amax > 0 else 1.0
    q = np.clip(np.rint(arr / scale), -127, 127).astype(np.int8)
    return q, scale


INT8 = NumericFormat(
    name="int8",
    operand_bits=8,
    accum_bits=32,
    is_integer=True,
    mac=_mac_int8,
    _prepare=_prep_int8,
    zero=0,
)


FORMATS = {f.name: f for f in (FP32, BF16, INT8)}


def get_format(name: str) -> NumericFormat:
    try:
        return FORMATS[name.lower()]
    except KeyError:
        raise ValueError(
            f"unknown format {name!r}; choose from {sorted(FORMATS)}"
        ) from None
