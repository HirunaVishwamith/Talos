"""Processing element microarchitecture.

One PE is a multiplier, an accumulator, a handful of registers and enough
control to know whether the data on its input ports is valid.  Everything
interesting about a systolic array is emergent from replicating this and
wiring the ports together, so this file is deliberately the smallest and most
hackable one in the project.

Port map (all edges are registered -- one hop costs exactly one cycle)::

              in_b / in_psum   (north)
                     |
                     v
      in_a  ---->  [ PE ]  ---->  out_a    (west -> east)
                     |
                     v
              out_b / out_psum  (south)

``None`` on a port means *bubble*: no valid data this cycle.  That is what
makes the reported utilization honest -- an idle PE is idle because nothing
arrived, not because we decided to call it idle.

Dataflow modes
--------------
``OS`` (output stationary)
    ``in_a`` and ``in_b`` are both streaming operands.  The product lands in
    the PE's own ``psum`` register; both operands are forwarded onward.

``WS`` (weight / input stationary)
    ``weight`` is resident.  ``in_a`` streams west->east, partial sums stream
    north->south: ``out_psum = in_psum + in_a * weight``.
"""

from __future__ import annotations

from dataclasses import dataclass

from .datatypes import NumericFormat

__all__ = ["PEConfig", "ProcessingElement"]


@dataclass(frozen=True)
class PEConfig:
    """Per-PE microarchitectural knobs.

    zero_skip:
        Gate the multiplier when either operand is zero.  Saves "energy"
        (tracked as ``mac_skipped``) and models sparsity-aware PEs.  It does
        *not* buy cycles -- the PE is still clocked, which is exactly the
        lesson: unstructured sparsity in a systolic array saves power, not
        time, unless you also change the schedule.
    double_buffer_weights:
        Give the PE a shadow weight register so the next tile's weights can be
        shifted in underneath the current tile's compute.
    mac_latency:
        Fixed at 1 for now.  Deeper MAC pipelines would need the runners to
        add matching skew, so the value is validated rather than honoured.
    """

    zero_skip: bool = False
    double_buffer_weights: bool = False
    mac_latency: int = 1

    def __post_init__(self) -> None:
        if self.mac_latency != 1:
            raise NotImplementedError(
                "mac_latency > 1 requires re-skewing the tile schedules"
            )


class ProcessingElement:
    """A single MAC cell.  Registers are plain attributes so you can poke at
    them from a debugger or a notebook while the array is mid-flight."""

    __slots__ = (
        "row", "col", "fmt", "cfg",
        # architectural registers
        "weight", "weight_shadow", "psum",
        # input latches (written by neighbours at the end of last cycle)
        "in_a", "in_b", "in_psum",
        # output latches (read by neighbours during the next commit)
        "out_a", "out_b", "out_psum",
        # instrumentation
        "mac_ops", "mac_skipped", "busy_cycles", "active",
    )

    def __init__(self, row: int, col: int, fmt: NumericFormat, cfg: PEConfig):
        self.row = row
        self.col = col
        self.fmt = fmt
        self.cfg = cfg
        self.reset()

    # -- lifecycle ---------------------------------------------------------

    def reset(self) -> None:
        self.weight = None
        self.weight_shadow = None
        self.psum = self.fmt.zero
        self.in_a = self.in_b = self.in_psum = None
        self.out_a = self.out_b = self.out_psum = None
        self.mac_ops = 0
        self.mac_skipped = 0
        self.busy_cycles = 0
        self.active = False

    def clear_psum(self) -> None:
        self.psum = self.fmt.zero

    def clear_ports(self) -> None:
        self.in_a = self.in_b = self.in_psum = None
        self.out_a = self.out_b = self.out_psum = None
        self.active = False

    # -- one clock ---------------------------------------------------------

    def compute_os(self) -> None:
        """Output-stationary: accumulate locally, forward both operands."""
        a, b = self.in_a, self.in_b
        self.out_a, self.out_b = a, b
        self.out_psum = None

        if a is None or b is None:
            self.active = False
            return

        self.busy_cycles += 1
        if self.cfg.zero_skip and (a == 0 or b == 0):
            self.mac_skipped += 1
            self.active = False
            return

        self.psum = self.fmt.mac(self.psum, a, b)
        self.mac_ops += 1
        self.active = True

    def compute_ws(self) -> None:
        """Weight-stationary: stream activations east, partial sums south."""
        a = self.in_a
        self.out_a = a
        self.out_b = None

        # Two ways to be a pass-through this cycle: no activation arrived, or
        # we hold no weight at all (a PE outside the loaded tile).  Either way
        # a partial sum may still need to travel south through us -- that is a
        # wire hop, not a MAC, and must not count towards utilization.
        w = self.weight
        if a is None or w is None:
            self.out_psum = self.in_psum
            self.active = False
            return

        # A valid activation means this column position owns a live partial
        # sum; a missing in_psum just means we are the top row.
        base = self.in_psum if self.in_psum is not None else self.fmt.zero

        self.busy_cycles += 1
        if self.cfg.zero_skip and (a == 0 or w == 0):
            self.mac_skipped += 1
            self.out_psum = base
            self.active = False
            return

        self.out_psum = self.fmt.mac(base, a, w)
        self.mac_ops += 1
        self.active = True

    # -- weight plumbing ---------------------------------------------------

    def swap_weights(self) -> None:
        """Promote the shadow register (double-buffered weight load)."""
        if self.weight_shadow is not None:
            self.weight = self.weight_shadow
            self.weight_shadow = None

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"PE({self.row},{self.col}) w={self.weight} psum={self.psum} "
            f"macs={self.mac_ops}"
        )
