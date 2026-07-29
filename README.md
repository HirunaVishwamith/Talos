# Talos

**A bronze mind for silicon.**

In Greek myth, **Talos** was the bronze automaton who guarded Crete — a living
machine of metal, tireless, exact. This project is a cycle-accurate *systolic*
array simulator in the same spirit: a pure-Python mesh of processing elements
that steps one clock at a time, shows you the data wavefront moving through it,
and tells you where the cycles and joules actually went.

| | |
|---|---|
| **GitHub repo** | [`Talos`](https://github.com/HirunaVishwamith/Talos) |
| **Import path** | `mini_tpu` (stable library API) |
| **CLI** | `python3 main.py` · prog name `talos` |
| **UI** | `python3 main.py studio` — Talos Studio in the browser |

No FPGA toolchain, no Verilator, no dependencies beyond **numpy** and
**matplotlib**. Every number comes from a real PE mesh, not a spreadsheet.

![the cockpit](docs/cockpit_os.png)

---

## Quick start

```bash
make install     # editable install + pytest
make studio      # Talos Studio — interactive browser UI
make lessons     # guided micro-experiments
make examples    # library cookbook scripts
make tour        # full CLI guided sequence
make test        # full suite
make             # list every target
```

Or drive it from the shell:

```bash
python3 main.py studio                               # open Talos Studio
python3 main.py lesson list                          # what to try next
python3 main.py run -M 64 -K 64 -N 64 --rows 16 --cols 16 --bw 16 --advise
python3 main.py run --json out/run.json --csv out/run.csv   # research exports
python3 main.py diff --a os --b ws -M 64 -K 64 -N 64 --bw 16
python3 main.py compare -M 64 -K 64 -N 64 --bw 16    # three dataflows
python3 main.py roofline --rows 16 --cols 16         # find the memory wall
python3 main.py explore -M 64 -K 64 -N 64            # Pareto search
python3 main.py silicon --rows 256 --cols 256 --fmt int8 --node 28nm --clock 700
python3 main.py sparsity                             # zero-skip vs 2:4
python3 main.py workload attention --seq 64 --dim 16
python3 main.py run --viz term                       # animation over ssh
python3 main.py run --html run.html                  # shareable Talos player
```

```bash
pip install -e ".[dev]"    # also installs the `talos` console script
talos studio
```

As a library:

```python
import numpy as np
from mini_tpu import HostController, TPUConfig, Dataflow, MemoryConfig
from mini_tpu.advisor import advise_report

host = HostController(TPUConfig(
    rows=16, cols=16, dataflow=Dataflow.WEIGHT_STATIONARY, node="7nm",
    memory=MemoryConfig(dram_bw_bytes_per_cycle=16, enabled=True)))
C, stats = host.matmul(np.random.randn(64, 64), np.random.randn(64, 64))
print(stats.report())
print(advise_report(stats))
```

---

## How the timing model works

Every cycle is two phases, and that is the whole trick:

1. **compute** — every PE reads its input latches, does its MAC, writes its
   output latches. All PEs see the same pre-edge state, so iteration order
   cannot matter.
2. **commit** — output latches are copied into the neighbours' input latches.

One PE-to-PE hop therefore costs exactly one cycle, which is what makes the skew
arithmetic work out:

> An element injected at the west edge of row `i` on cycle `t` reaches PE(i, j)
> on cycle `t + j`. An element injected at the north edge of column `j` on cycle
> `t` reaches PE(i, j) on cycle `t + i`. So to make `A[i,k]` meet `B[k,j]` inside
> PE(i,j), inject them on cycles `k + i` and `k + j`.

Everything else is bookkeeping. You can watch a single PE prove it:

![PE waveform](docs/waveform.png)

*`in_a` and `in_b` arrive together at cycle 2 = k + i + j for PE(1,1), the MAC
enables, the accumulator steps, and at cycle 22 the drain shifts the result out.
This is what a GTKWave trace of the real thing would look like.*

`None` on a wire means **bubble** — no valid data this cycle. That is what makes
utilization honest: an idle PE is idle because nothing arrived, not because we
decided to call it idle. The test suite asserts the array performs *exactly*
`M*K*N` MACs — no more, no fewer — which is the check that catches schedule bugs
that still produce the right answer.

---

## The efficiency waterfall

Utilization tells you that you lost. The waterfall tells you *to what*. Start at
the theoretical floor and add each loss term until you reach the measured cycle
count — nothing hides:

```
  EFFICIENCY WATERFALL     (where the cycles went, from the theoretical floor)

    ideal (every PE, every cycle)          512   15.9%  ###...............
      32,768 MACs / 64 PEs
    + pipeline fill & flush                224    7.0%  #.................
      14 cycles of diagonal per tile pass
    + array padding                          0    0.0%  ..................
      tiles fill 100% of the mesh
    + stationary-operand load                0    0.0%  ..................
    + partial-sum drain                    128    4.0%  #.................
    + DRAM stall                         2,350   73.1%  ##############....
      waiting on 8 B/cycle
    = actual                             3,214  100.0%

    end-to-end efficiency: 15.9%   (6.28x the floor)
```

![waterfall](docs/waterfall.png)

The two idle terms have completely different fixes and are separated on purpose:
**pipeline** idle means data is in flight (fix: deeper tiles), **padding** idle
means the problem does not fill the mesh (fix: a different array shape).

---

## Industry metrics

Cycles are not what a design review argues about. These are.

### Energy, and why data movement wins

```
  ENERGY   (7nm)
    MAC units                 0.121 uJ    3.4%  #...................
    accumulators              0.002 uJ    0.1%  ....................
    PE-to-PE wires            0.010 uJ    0.3%  ....................
    scratchpad                0.050 uJ    1.4%  ....................
    DRAM                      3.047 uJ   87.0%  #################...
    clock + control           0.064 uJ    1.8%  ....................
    leakage                   0.209 uJ    6.0%  #...................
    TOTAL                     3.503 uJ

    energy per MAC             13.362 pJ   (multiplier alone: 0.46 pJ)
    DRAM cost per byte          18.60 pJ   = 40 MACs
    peak efficiency             2.378 TOPS/W  <- the spec-sheet number
    achieved efficiency         0.150 TOPS/W  <- what you actually got
```

![energy](docs/energy.png)

The multipliers — the only part doing useful work — are 3% of the budget. Every
byte you avoid fetching is worth forty multiplies. **That is why dataflow
exists**, and why an accelerator is best understood as a machine for avoiding
memory traffic with a MAC array bolted on.

Note also the 16× gap between peak and achieved efficiency. Every real chip has
that gap; none of them put it on the slide.

### Process node scaling

All factors relative to 45nm (`mini_tpu/power.py`):

| node | logic energy | SRAM energy | **DRAM energy** | area | leakage W/mm² |
|------|------|------|------|------|------|
| 65nm | 2.000 | 1.80 | 1.10 | 2.100 | 0.040 |
| 45nm | 1.000 | 1.00 | 1.00 | 1.000 | 0.050 |
| 28nm | 0.450 | 0.50 | 0.85 | 0.420 | 0.060 |
| 16nm | 0.220 | 0.28 | 0.75 | 0.160 | 0.070 |
| 7nm  | 0.100 | 0.16 | 0.62 | 0.055 | 0.090 |
| 5nm  | 0.075 | 0.13 | 0.58 | 0.035 | 0.100 |

Logic energy falls **13×** from 45nm to 5nm. DRAM energy falls **1.7×**, because
it is dominated by driving signals off-chip across a package and physics does not
care about your transistor pitch. Leakage per mm² goes *up*.

Chase those columns to their conclusion and you have derived the last fifteen
years of accelerator architecture: put more compute on the die, keep the data
on-chip, never touch DRAM if you can help it.

### Against real silicon

```
$ python3 main.py silicon --rows 256 --cols 256 --fmt int8 --node 28nm --clock 700

  chip                      year  node  prec   peak TOPS  W      TOPS/W  norm@28nm  TOPS/mm2
  ------------------------  ----  ----  -----  ---------  -----  ------  ---------  --------
  >> this design (256x256)  -     28nm  int8   91.75      19.76  4.64    4.64       0.862
  TPUv1*                    2016  28nm  int8   92.00      40.0   2.30    2.30       0.278
  Tesla FSD NPU*            2019  14nm  int8   73.60      36.0   2.04    0.86       0.283
  Edge TPU*                 2019  28nm  int8   4.00       2.0    2.00    2.00       -
  H100 SXM                  2022  5nm   bf16   990.00     700.0  1.41    0.24       1.216
  A100 SXM                  2020  7nm   bf16   312.00     400.0  0.78    0.17       0.378
  TPUv3*                    2018  16nm  bf16   123.00     200.0  0.61    0.30       0.176
  Eyeriss                   2016  65nm  int16  0.03       0.3    0.12    0.54       0.003
```

**A validation, not a coincidence:** configure the array as TPUv1 actually was —
256×256 int8 at 700 MHz on 28nm — and the model reports **91.75 peak TOPS**
against the published **92**, and **4.64 TOPS/W** against the real **2.30**. The
throughput is exact arithmetic; the efficiency being 2× optimistic is the honest
signature of a datapath model that has no I/O pads, no DVFS margin, no clock
skew and no buffer hierarchy. There is a test asserting it stays inside 3×.

The `norm@` column divides out the process advantage so what remains is
(mostly) architecture. Note what it does to H100 and A100 — a large part of the
headline efficiency of modern parts is TSMC's, not NVIDIA's.

### Roofline

![roofline](docs/roofline.png)

Points sit under the ceiling because the model is forced to be consistent: a
regression test asserts DRAM traffic never exceeds `bandwidth × cycles`. Getting
that wrong once put operating points *above* their own roofline, which is how
the bug was caught.

---

## The advisor

`--advise` reads the profile and says what to change, quantified. A horoscope
says "you are memory bound". This says:

```
  !! DRAM is 90% of the energy budget
       The multipliers -- the only part doing useful work -- are 3% of it.
       Moving a byte off-chip costs about 19 pJ against roughly 0.46 pJ for
       a MAC, so every avoided fetch is worth ~40 multiplies.
       FIX: This is the reason dataflow exists. Hold whichever operand gets
       reused most, and grow on-chip capacity before you grow bandwidth.

  !! DRAM stalls are 68% of the run
       The array waited 2,350 cycles for operands. With infinite bandwidth
       this run would take 864 cycles instead of 3,214 -- a 3.72x speedup
       you cannot get by touching the array at all.
       FIX: Raise reuse before raising bandwidth: enlarge the scratchpad,
       deepen tiles so each fetch feeds more work, or drop to a narrower
       operand format to halve the bytes.

   ! scratchpad hit rate is only 38%
       20 of 32 tile fetches missed and went to DRAM (24,576 bytes)...
```

It knows about ten failure modes: DRAM stalls, scratchpad thrashing, pipeline
overhead, array under-fill (with a suggested aspect ratio), tiles too short to
amortize the fill, energy dominated by DRAM / leakage / wiring / weight shifting,
precision headroom, unexploited sparsity, and dataflow/shape mismatch. It also
tells you when the configuration is genuinely good.

---

## Two kinds of sparsity

```
$ python3 main.py sparsity

  strategy                 cycles  MACs    skipped  energy uJ  rel err
  -----------------------  ------  ------  -------  ---------  --------
  dense baseline           1,376   65,536  0        0.1549     4.03e-07
  zero-skip, 60% sparse A  1,376   26,048  39,488   0.1299     3.59e-07
  2:4 on random weights      864   32,768  0        0.0832     1.88e+00
  2:4 on prunable weights    864   32,768  0        0.0832     1.45e-01
```

Three lessons in one table:

- **zero-skip** — same cycles, 60% fewer MACs. Unstructured sparsity is an
  *energy* optimization. The systolic schedule is static, so the PE gets clocked
  whether or not it multiplies. This surprises people every time, and it is why
  "90% sparse" models so often run at dense speed.
- **2:4 structured** — half the cycles *and* half the MACs, because the compiler
  was allowed to delete K slices. A schedule change, not a runtime one.
- **the two 2:4 rows** — identical hardware, identical speedup, 13× different
  error. Structured sparsity is free exactly when the weights were already
  redundant and ruinous when they were not. Pruning is a training problem that
  hardware merely cashes in.

The implementation is *block*-structured (the 2-of-4 choice is shared across a
tile's columns) rather than Ampere's per-lane 2:4, because a systolic row is a
shared bus — per-column selection would need all 4 candidates on the wire plus a
mux in every PE. `mini_tpu/sparsity.py` explains the trade and leaves the finer
version as an exercise.

---

## Design space exploration

```
$ python3 main.py explore -M 32 -K 32 -N 32 --bw 16

  30 configurations explored, 10 on the Pareto front for (cycles, energy, area)

  PARETO FRONT  (nothing here is beaten on every axis at once)
    16x16 os int8                    448 cyc     0.129 uJ    0.0777 mm2
    16x16 ws int8                    508 cyc     0.128 uJ    0.0777 mm2
    8x8 os int8                      896 cyc     0.131 uJ    0.0369 mm2
    4x16 ws int8                   1,036 cyc     0.128 uJ    0.0369 mm2

  SINGLE-OBJECTIVE WINNERS
    fewest cycles   16x16 os int8              448
    fewest energy   4x16 ws int8               0.1281
    fewest area     4x4 os int8                0.02675

    ...and they are different designs, which is the whole
    reason this is a search and not a calculation.
```

![pareto](docs/pareto.png)

---

## Watching it run

**The cockpit** (`--viz mpl`) — PE grid with a decaying activity wake so the
wavefront leaves a comet trail, operands entering from the west and north,
phase-banded utilization, work-done-vs-peak, the energy split, and a playhead
over the phase timeline.

![weight-stationary cockpit](docs/cockpit_ws.png)

*Weight-stationary: the timeline strip shows load/compute/load/compute, and the
grid recolours during the load so you can watch the weights march down instead
of seeing dead air.*

**Space-time** (`mini_tpu.plots.plot_spacetime`) — PE index against cycle. If you
only ever look at one figure to understand what a systolic array *is*, look at
this one. Each diagonal stripe is one operand sweeping across the mesh; the slope
is the propagation delay, the width is the tile depth, the gaps are fill and
drain.

![space-time](docs/spacetime.png)

**The terminal** (`--viz term`) — 24-bit colour blocks, a phase timeline and live
counters. No display server, so it always works over ssh.

**Talos Studio** (`python3 main.py studio`) — the product UI. Configure the
array, pick a dataflow, size the GEMM, hit Run. Compare OS·WS·IS in one click,
save/load configs, keep a run history, export JSON. The PE mesh animates in a
polished player with hover inspect, **click-to-pin PE waveforms**, Teach mode,
efficiency waterfall, energy breakdown, and bottleneck insights. Pure stdlib
HTTP — no extra packages. Dense fp32 results are checked against NumPy before
the player opens.

**Standalone player** (`--html run.html`) — one self-contained file, no Python
needed on the receiving end. Canvas mesh renderer with activity trails, scrubber,
speed pills, keyboard shortcuts, theme toggle, PE inspector, Teach mode, and the
full analysis rail. Small enough to email or drop on a static host.

**Research exports** — `--json` / `--csv` for notebooks and spreadsheets;
`diff` for A-vs-B when you flip one knob; `lesson` for guided micro-experiments.

Also available: `plot_timeline` (profiler-style trace), `plot_pe_waveform`,
`plot_roofline`, `plot_waterfall`, `plot_energy`, `plot_pareto`,
`plot_dataflow_comparison`, and `save_all` to write the lot.

---

## Dataflows

| | array dims mean | host loops over | pays for |
|---|---|---|---|
| **output stationary** (`os`) | (M_tile, N_tile) | K in chunks, accumulated in-PE | draining psums out the south edge |
| **weight stationary** (`ws`) | (K_tile, N_tile) | M streamed through | shifting weights in from the north |
| **input stationary** (`is`) | (K_tile, M_tile) | N streamed through | same, but the *activation* tile is resident |

Output-stationary pins the *output* tile to the array, so K is free to be huge.
The other two pin K to the array's row count and accumulate across K-tiles. That
asymmetry drives most of the cycle-count differences.

Input-stationary is the exact transpose-dual of weight-stationary — the same PE
datapath holding `Aᵀ` and streaming `Bᵀ`. The architecture is identical; what
changes is which operand gets reused, and therefore which problem shapes it
suits.

```
  (64x64) @ (64x64)  on a 16x16 array, fp32, 7nm, DRAM 16.0 B/cyc
  dataflow  cycles  util%  MAC/cyc  stall  load  drain  psum hops  reuse  energy uJ
  --------  ------  -----  -------  -----  ----  -----  ---------  -----  ---------
  os        3,628   28.2   72.26    1,868  0     256    65,536      8.00  1.3648
  ws        3,598   28.5   72.86    1,838  256   0      245,760    12.80  1.3307
  is        3,598   28.5   72.86    1,838  256   0      245,760    12.80  1.3307
```

![dataflow comparison](docs/dataflow_compare.png)

Output-stationary moves ~3.7× fewer partial sums (it never moves them during a
tile at all), but gets 8.0 MACs per operand fetched against weight-stationary's
12.8 — and reuse is what decides the stall count. With perfect memory all three
tie on a square problem; the moment DRAM is finite they separate.

---

## What's modelled

**PE microarchitecture** (`pe.py`) — MAC, weight register, shadow weight
register, accumulator, input/output latches, per-PE instrumentation. The smallest
file in the project on purpose: it's the thing to mutate first.

- `zero_skip` — gate the multiplier on zero operands. Energy, not cycles.
- `double_buffer_weights` — shadow register so the next tile's weights shift in
  under the current tile's compute; the host checks the overlap was long enough
  and charges the shortfall if not.

**Numeric formats** (`datatypes.py`) — the MAC semantics genuinely change:
`fp32` (FMA-style single-rounded accumulate), `bf16` (real round-to-nearest-even
truncation to 8 mantissa bits, fp32 accumulate), `int8` (symmetric per-tensor
quantization, int32 accumulate with real two's-complement wraparound).

**Memory hierarchy** (`memory.py`) — bandwidth-limited DRAM behind an LRU
scratchpad, with a single prefetch window per tile that all of that tile's
fetches must share.

```
  8x8 os array, fp32, (32x32) @ (32x32), scratchpad 4,096 B
  B/cyc  cycles  stall   stall%  util%  bw used%  AI    ridge  bound by  TOPS/W
  -----  ------  ------  ------  -----  --------  ----  -----  --------  ------
  1      24,704  23,840  97      2.1    99        2.67  128.0  memory    0.089
  8       3,214   2,350  73      15.9   96        2.67  16.0   memory    0.126
  32      1,006     142  14      50.9   76        2.67  4.0    memory    0.131
  64        896      32   4      57.1   43        2.67  2.0    compute   0.132
```

**Energy and area** (`power.py`) — per-op picojoules anchored on Horowitz
(ISSCC 2014), PE area anchored on TPUv1's MXU, seven process nodes, leakage
proportional to area and wall time, and an explicit `uncore_fraction` for the
clock tree and control that datapath-only models silently omit.

**Physical costs usually hand-waved** — psum drain (R cycles), weight shift-in
(R cycles, and R²·C register writes), pipeline fill and drain per tile, and
PE-to-PE wire transfers counted individually.

**Workloads** (`workloads.py`) — GEMM, MLP, attention head, im2col conv. They
exist to make shape sensitivity concrete. One attention head at `seq=64, dim=16`:

```
  gemm  shape     cycles  util%
  0     64x16x64     992   25.8   <- QK^T: short, wide
  1     64x64x16     440   58.2   <- PV:   tall, narrow
```

Two GEMMs of the *same* head, 2.3× apart in utilization, because their aspect
ratios are opposites and one array cannot suit both.

## What's not modelled

Worth knowing before you quote a number at someone:

- **Clock rate and area closure.** Cycles are exact; the TOPS figure is cycles ×
  a clock you assert. Nothing here says the design closes timing.
- **Absolute watts are ±2×.** The ratios are the point. The TPUv1 check above
  shows the model running ~2× optimistic, and the reasons why.
- **MAC pipeline depth** is fixed at 1. `PEConfig(mac_latency=2)` raises
  `NotImplementedError` rather than quietly lying — deeper pipelines need
  matching re-skew in the schedulers.
- **DRAM** is a flat bytes/cycle pipe: no banks, rows, refresh or latency.
- **Cross-K-tile accumulation** happens on the host for the streaming dataflows.
  (`run_ws_tile(psum_seed=...)` chains it through the array if you want to
  explore that.)
- **No RTL.** This is an architectural model, not a synthesizable design.

---

## Module map

```
mini_tpu/
  datatypes.py   numeric formats and MAC semantics
  pe.py          one processing element -- mutate this first
  array.py       the R x C mesh, wiring, two-phase clock, frame capture
  dataflow.py    tile schedulers (the skew arithmetic)
  memory.py      bandwidth-limited DRAM + LRU scratchpad
  host.py        tiling and orchestration for a full matmul
  metrics.py     waterfall, utilization, roofline, TOPS/W, MFU
  power.py       energy and area models, process-node scaling
  silicon.py     TPUv1, TPUv3, A100, H100, Edge TPU, Tesla FSD, Eyeriss
  sparsity.py    structured 2:4 pruning (the kind that saves cycles)
  advisor.py     bottleneck diagnosis with quantified fixes
  explore.py     design space search and Pareto fronts
  viz.py         live cockpit + terminal animation
  plots.py       roofline, waterfall, space-time, waveform, energy, Pareto
  webexport.py   Talos player (standalone interactive HTML)
  studio.py      Talos Studio local web UI
  export.py      JSON/CSV stats + run diffs
  workloads.py   GEMM, MLP, attention head, im2col conv
  cli.py         command line front end
examples/        library cookbook scripts
tests/           numerics, MAC accounting, parameter sweeps, viz, exports
tools/           build_docs.py regenerates every figure
.github/         CI (pytest on Python 3.10 & 3.12)
```

---

## Name

**Talos** (Τάλως) — in myth, a bronze giant forged to protect Crete, circling the
island three times a day. A machine of metal that never slept. Fitting for a
simulator whose job is to *be* the machine: step the mesh, count every MAC, and
guard the truth of the schedule.

Suggested GitHub repository name: **`talos`**.

---

## Things to try

Each is a one-flag experiment with a result worth thinking about:

```bash
# Aspect ratio: same 256 PEs, very different behaviour on a skinny GEMM
make run ROWS=16 COLS=16 M=128 K=8 N=128
make run ROWS=4  COLS=64 M=128 K=8 N=128

# The cost of a real psum drain
python3 main.py run -M 64 -K 64 -N 64 --k-tile 4      # drain every 4 K
python3 main.py run -M 64 -K 64 -N 64                 # drain once per tile

# Deep tiles hide prefetch; skinny ones cannot
python3 main.py run --dataflow ws --bw 8 --stream-tile 4
python3 main.py run --dataflow ws --bw 8 --stream-tile 64

# Where the scratchpad stops helping
python3 main.py roofline --sram 1024
python3 main.py roofline --sram 262144

# Precision, all the way down
for f in fp32 bf16 int8; do python3 main.py run --fmt $f --bw 8 --advise; done

# The same design on twenty years of process technology
for n in 65nm 45nm 28nm 16nm 7nm 5nm; do python3 main.py run --node $n --bw 8; done

# Scaling sweep
make bench M=128 K=128 N=128 FMT=int8
```

And the ones that need a code change, in rough order of how much fun they are:

- Implement Ampere-style **per-lane 2:4** — wide activation bus, a mux in every
  PE — and measure whether the wire energy eats the 2×.
- Add an **output accumulator buffer** at the south edge so the streaming
  dataflows stop accumulating K-tiles on the host.
- Implement a fourth dataflow: **row-stationary** (Eyeriss-style).
- Make `mac_latency` real by re-skewing the runners, then see what it costs.
- Add **DRAM banks and row-buffer locality** so tiling order affects latency,
  not just bandwidth.
- Port `ProcessingElement` to SystemVerilog and check the cycle counts against
  Verilator.

---

## Sources

The energy, area and silicon numbers are order-of-magnitude teaching values
anchored to public data — good to roughly ±2×, and flagged in-file where they are
estimates:

- Horowitz, *"Computing's Energy Problem (and what we can do about it)"*,
  ISSCC 2014 — per-op energy at 45nm.
- Jouppi et al., *"In-Datacenter Performance Analysis of a Tensor Processing
  Unit"*, ISCA 2017 — TPUv1 geometry, clock, power and die area.
- Chen, Emer, Sze, *"Eyeriss"*, ISSCC/ISCA 2016 — row-stationary dataflow and
  the normalized data-movement energy ratios.
- NVIDIA A100 and H100 architecture whitepapers — dense tensor-core throughput,
  TDP, die area, HBM bandwidth.

See `mini_tpu/power.py` and `mini_tpu/silicon.py` for exactly which number came
from where, and `silicon.py`'s header for why cross-chip TOPS/W comparisons need
every one of those qualifiers.

