#!/usr/bin/env python3
"""Minimal library use of Talos — run a GEMM and print the report."""

import numpy as np
from mini_tpu import HostController, TPUConfig, Dataflow, MemoryConfig
from mini_tpu.advisor import advise_report
from mini_tpu.export import export_json

rng = np.random.default_rng(0)
A = rng.standard_normal((64, 64))
B = rng.standard_normal((64, 64))

host = HostController(TPUConfig(
    rows=16, cols=16,
    dataflow=Dataflow.WEIGHT_STATIONARY,
    node="7nm",
    memory=MemoryConfig(dram_bw_bytes_per_cycle=16, enabled=True),
))
C, stats = host.matmul(A, B)

print(stats.report())
print(advise_report(stats, config=host.config))
export_json(stats, "out/example_quickstart.json")
print("wrote out/example_quickstart.json")
assert np.allclose(C, A @ B, atol=1e-3)
print("matches numpy ✓")
