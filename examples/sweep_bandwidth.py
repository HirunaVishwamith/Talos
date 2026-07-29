#!/usr/bin/env python3
"""Find the memory wall: sweep DRAM B/cyc and watch util climb then plateau."""

import numpy as np
from mini_tpu import HostController, TPUConfig, MemoryConfig, Dataflow
from mini_tpu.export import export_csv

rng = np.random.default_rng(2)
A = rng.standard_normal((64, 64))
B = rng.standard_normal((64, 64))

print(f"  {'B/cyc':>8} {'cycles':>10} {'stall%':>8} {'util%':>8} {'bound':>10}")
print("  " + "-" * 48)
runs, labels = [], []
for bw in [1, 2, 4, 8, 16, 32, 64, 128]:
    host = HostController(TPUConfig(
        rows=16, cols=16, dataflow=Dataflow.OUTPUT_STATIONARY, node="7nm",
        memory=MemoryConfig(dram_bw_bytes_per_cycle=bw, enabled=True)))
    _, st = host.matmul(A, B)
    stall_pct = 100 * st.stall_cycles / max(st.total_cycles, 1)
    bound = "memory" if st.is_memory_bound else "compute"
    print(f"  {bw:>8g} {st.total_cycles:>10,} {stall_pct:>7.0f}% "
          f"{100*st.utilization:>7.1f}% {bound:>10}")
    runs.append(st)
    labels.append(f"bw={bw}")

export_csv(runs, "out/example_bw_sweep.csv", labels=labels)
print("\nwrote out/example_bw_sweep.csv")
