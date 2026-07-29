"""A deliberately small memory model -- just enough to feel the memory wall.

The array can retire ``rows * cols`` MACs every cycle.  Whether it *gets* to
is decided here: operand tiles have to arrive from DRAM through a fixed
bytes/cycle pipe, staged in a finite on-chip scratchpad.  Make the scratchpad
too small and tiles you already fetched get evicted before they are reused, so
the same bytes cross the DRAM boundary again and the array starves.

That is the entire compute-vs-memory story in about a hundred lines.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Hashable, Optional

__all__ = ["MemoryConfig", "Scratchpad", "MemoryModel"]


@dataclass(frozen=True)
class MemoryConfig:
    """
    dram_bw_bytes_per_cycle:
        Sustained off-chip bandwidth.  For scale: a 1 GHz array with 16 B/cyc
        is 16 GB/s, which a 32x32 int8 array will out-run without much effort.
    scratchpad_bytes:
        On-chip staging capacity for operand tiles.  Tiles are kept LRU.
    double_buffer:
        Prefetch tile ``i+1`` while tile ``i`` computes.  When on, only the
        *shortfall* (load longer than the previous tile's compute) stalls.
    enabled:
        Off means infinite bandwidth -- the array never waits, which is the
        right baseline for studying pure dataflow efficiency.
    """

    dram_bw_bytes_per_cycle: float = 16.0
    scratchpad_bytes: int = 256 * 1024
    double_buffer: bool = True
    enabled: bool = True


class Scratchpad:
    """LRU tile buffer.  ``fetch`` returns the bytes that had to come from
    DRAM (zero on a hit)."""

    def __init__(self, capacity_bytes: int):
        self.capacity = capacity_bytes
        self._resident: "OrderedDict[Hashable, int]" = OrderedDict()
        self.used = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def fetch(self, key: Hashable, nbytes: int) -> int:
        if key in self._resident:
            self._resident.move_to_end(key)
            self.hits += 1
            return 0
        self.misses += 1
        if nbytes > self.capacity:
            # Tile does not fit at all; it streams straight through.
            return nbytes
        while self.used + nbytes > self.capacity and self._resident:
            _, evicted = self._resident.popitem(last=False)
            self.used -= evicted
            self.evictions += 1
        self._resident[key] = nbytes
        self.used += nbytes
        return nbytes

    def reset(self) -> None:
        self._resident.clear()
        self.used = self.hits = self.misses = self.evictions = 0


@dataclass
class MemoryModel:
    """Turns tile fetches into stall cycles."""

    config: MemoryConfig = field(default_factory=MemoryConfig)
    pad: Scratchpad = field(init=False)
    dram_bytes: int = 0
    stall_cycles: int = 0
    _pending_load: int = 0     # load cycles accumulated, not yet settled
    _overlap_budget: int = 0   # compute cycles still available to hide behind

    def __post_init__(self) -> None:
        self.pad = Scratchpad(self.config.scratchpad_bytes)

    def reset(self) -> None:
        self.pad.reset()
        self.dram_bytes = 0
        self.stall_cycles = 0
        self._pending_load = 0
        self._overlap_budget = 0

    def _charge(self, nbytes: int) -> int:
        cycles = math.ceil(nbytes / self.config.dram_bw_bytes_per_cycle)
        self._pending_load += cycles
        return cycles

    def request(self, *fetches) -> int:
        """Register the operand tiles a tile-step needs.

        ``fetches`` are ``(key, nbytes)`` pairs.  Load cycles *accumulate*
        until :meth:`settle`, because every byte a tile needs contends for the
        same pipe -- charging each fetch its own prefetch window would let the
        model transfer more bytes than the bus can carry.
        """
        if not self.config.enabled:
            return 0
        miss_bytes = sum(self.pad.fetch(key, nbytes) for key, nbytes in fetches)
        self.dram_bytes += miss_bytes
        return self._charge(miss_bytes)

    def writeback(self, nbytes: int) -> None:
        """Results going back off-chip.

        Writebacks cost bandwidth exactly like fetches do.  Skipping that is a
        tempting simplification and a wrong one: it lets total DRAM traffic
        exceed ``bandwidth x cycles``, which puts the operating point *above*
        its own roofline -- a physical impossibility that shows up immediately
        the moment you plot it.
        """
        if self.config.enabled:
            self.dram_bytes += nbytes
            self._charge(nbytes)

    def grant_overlap(self, compute_cycles: int) -> None:
        """Open a prefetch window worth ``compute_cycles`` of array work.

        Call this once per completed tile.  Everything requested before the
        next tile runs competes for this one window -- which is what makes deep
        tiles genuinely better than skinny ones rather than just nominally so.
        """
        self._overlap_budget = max(0, compute_cycles)

    def settle(self, overlap_cycles: Optional[int] = None) -> int:
        """Turn accumulated load cycles into stall cycles.

        Without double buffering the load is fully exposed.  With it, the load
        eats into the current prefetch window and only the overhang stalls -- a
        tile that computes for 12 cycles cannot hide a 40-cycle fetch.
        """
        if not self.config.enabled:
            return 0
        load, self._pending_load = self._pending_load, 0
        if not self.config.double_buffer:
            stall = load
        else:
            if overlap_cycles is not None:
                self._overlap_budget = max(self._overlap_budget, overlap_cycles)
            hidden = min(load, self._overlap_budget)
            self._overlap_budget -= hidden
            stall = load - hidden
        self.stall_cycles += stall
        return stall
