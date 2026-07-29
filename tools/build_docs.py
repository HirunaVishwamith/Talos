#!/usr/bin/env python3
"""Regenerate every figure the README references.  `make docs` runs this."""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mini_tpu import (                   # noqa: E402
    Dataflow, HostController, MemoryConfig, SparsityConfig, TPUConfig,
    get_format,
)
from mini_tpu.explore import DesignSpace, explore   # noqa: E402
from mini_tpu.plots import (              # noqa: E402
    plot_dataflow_comparison, plot_energy, plot_pareto, plot_pe_waveform,
    plot_roofline, plot_spacetime, plot_timeline, plot_waterfall,
)
from mini_tpu.viz import Dashboard        # noqa: E402
from mini_tpu.webexport import export_html  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(1)


def mem(bw=8.0, sram=4096):
    return MemoryConfig(dram_bw_bytes_per_cycle=bw, scratchpad_bytes=sram,
                        enabled=True)


def run(A, B, **kw):
    host = HostController(TPUConfig(**kw))
    _, st = host.matmul(A, B)
    return host, st


def emit(name, fn):
    """Call fn(path); it may return a Figure or just write the file."""
    path = os.path.join(OUT, name)
    fn(path)
    plt.close("all")
    print(f"  {path}")


print("building figures ...")

# --- small run, for the cockpit stills and the mechanism plots -------------
A8, B8 = rng.standard_normal((8, 8)), rng.standard_normal((8, 8))
host_os, st_os = run(A8, B8, rows=8, cols=8, record=True, memory=mem())
host_ws, st_ws = run(rng.standard_normal((16, 16)), rng.standard_normal((16, 16)),
                     rows=8, cols=8, record=True,
                     dataflow=Dataflow.WEIGHT_STATIONARY, memory=mem())

emit("cockpit_os.png",
     lambda p: Dashboard(host_os.frames, st_os).save_still(p, index=14))
emit("cockpit_ws.png",
     lambda p: Dashboard(host_ws.frames, st_ws).save_still(p, index=40))
emit("waveform.png", lambda p: plot_pe_waveform(host_os.frames, 1, 1, p))

# --- a longer run for the analysis plots ----------------------------------
A32, B32 = rng.standard_normal((32, 32)), rng.standard_normal((32, 32))
host32, st32 = run(A32, B32, rows=8, cols=8, record=True, memory=mem())
emit("waterfall.png", lambda p: plot_waterfall(st32, p))
emit("energy.png", lambda p: plot_energy(st32, p))
emit("spacetime.png", lambda p: plot_spacetime(host32.frames, st32, p))
emit("timeline.png", lambda p: plot_timeline(host32.frames, st32, p))

# --- dataflow comparison and roofline -------------------------------------
runs = [run(A32, B32, rows=8, cols=8, dataflow=df, memory=mem())[1]
        for df in Dataflow]
emit("dataflow_compare.png", lambda p: plot_dataflow_comparison(runs, p))
emit("roofline.png", lambda p: plot_roofline(runs, p))

# --- design space ---------------------------------------------------------
results = explore(A32, B32,
                  DesignSpace(array_shapes=((4, 4), (8, 8), (16, 16),
                                            (4, 16), (16, 4)),
                              dataflows=("os", "ws", "is"),
                              formats=("fp32", "int8")),
                  progress=False)
emit("pareto.png", lambda p: plot_pareto(results, p))

# --- interactive page -----------------------------------------------------
host_html, st_html = run(rng.standard_normal((16, 16)),
                         rng.standard_normal((16, 16)),
                         rows=8, cols=8, record=True,
                         dataflow=Dataflow.WEIGHT_STATIONARY, memory=mem())
export_html(host_html.frames, st_html, os.path.join(OUT, "run.html"))
print(f"  {OUT}/run.html")

print("done")
