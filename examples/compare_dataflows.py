#!/usr/bin/env python3
"""Head-to-head OS / WS / IS on one problem — who wins, and why."""

import numpy as np
from mini_tpu import HostController, TPUConfig, Dataflow, MemoryConfig
from mini_tpu.export import export_csv, diff_report

rng = np.random.default_rng(1)
A = rng.standard_normal((64, 64))
B = rng.standard_normal((64, 64))
mem = MemoryConfig(dram_bw_bytes_per_cycle=16, scratchpad_bytes=65536, enabled=True)

runs = []
for df in Dataflow:
    host = HostController(TPUConfig(
        rows=16, cols=16, dataflow=df, node="7nm", memory=mem))
    _, st = host.matmul(A, B)
    runs.append(st)
    print(f"  {df.value:4}  {st.total_cycles:6,} cyc  "
          f"util {100*st.utilization:5.1f}%  "
          f"{st.achieved_tops_per_w:.3f} TOPS/W")

best = min(runs, key=lambda s: s.total_cycles)
print(f"\n  fastest: {best.dataflow} ({best.total_cycles:,} cycles)")
print(diff_report(runs[0], runs[1], name_a="OS", name_b="WS"))
export_csv(runs, "out/example_dataflows.csv",
           labels=[s.dataflow for s in runs])
print("wrote out/example_dataflows.csv")
