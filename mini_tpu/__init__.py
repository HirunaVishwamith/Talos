"""Talos: a cycle-accurate, parametric systolic array in pure Python.

Product name: **Talos** — a bronze mind for silicon.
(In myth, the bronze automaton who guarded Crete.)
Package import path remains ``mini_tpu`` for stability.

Quick start::

    from mini_tpu import HostController, TPUConfig, Dataflow
    import numpy as np

    host = HostController(TPUConfig(rows=8, cols=8,
                                    dataflow=Dataflow.WEIGHT_STATIONARY))
    C, stats = host.matmul(np.random.randn(32, 32), np.random.randn(32, 32))
    print(stats.report())

Interactive UI::

    python3 main.py studio          # Talos Studio in the browser
    python3 main.py run --html out.html

Module map:

``datatypes``  numeric formats (fp32 / bf16 / int8) and MAC semantics
``pe``         one processing element -- the thing to mutate first
``array``      the R x C mesh, wiring, and the two-phase clock
``dataflow``   tile schedulers (the skew arithmetic)
``memory``     bandwidth-limited DRAM + LRU scratchpad
``host``       tiling and orchestration for a full matmul
``metrics``    utilization, the efficiency waterfall, industry metrics
``power``      energy and area models, process-node scaling
``silicon``    real accelerators to compare against
``sparsity``   structured 2:4 pruning (the kind that saves cycles)
``advisor``    bottleneck diagnosis with quantified fixes
``explore``    design space search and Pareto fronts
``viz``        live matplotlib cockpit + terminal animation
``plots``      static analysis figures (roofline, waterfall, space-time)
``webexport``  standalone Talos player (self-contained HTML)
``studio``     interactive local web UI
``export``     JSON/CSV stats export and run diffs
``workloads``  GEMM, MLP, attention head, im2col conv
"""

from .advisor import Insight, advise_report, diagnose
from .array import Dataflow, Frame, SystolicArray
from .datatypes import BF16, FP32, INT8, NumericFormat, get_format
from .dataflow import run_is_tile, run_os_tile, run_tile, run_ws_tile
from .host import HostController, TPUConfig
from .memory import MemoryConfig, MemoryModel
from .metrics import RunStats, aggregate
from .pe import PEConfig, ProcessingElement
from .power import NODES, AreaModel, EnergyModel, TechNode, get_node
from .silicon import CHIPS, Chip, DesignPoint, get_chip
from .sparsity import SparsityConfig
from .workloads import WORKLOADS, run_workload

__version__ = "2.2.0"
__product__ = "Talos"

from .export import stats_to_dict, export_json, export_csv, diff_stats, diff_report  # noqa: E402

__all__ = [
    "Dataflow", "Frame", "SystolicArray",
    "NumericFormat", "FP32", "BF16", "INT8", "get_format",
    "run_tile", "run_os_tile", "run_ws_tile", "run_is_tile",
    "HostController", "TPUConfig",
    "MemoryConfig", "MemoryModel",
    "RunStats", "aggregate",
    "PEConfig", "ProcessingElement",
    "WORKLOADS", "run_workload",
    "NODES", "TechNode", "EnergyModel", "AreaModel", "get_node",
    "CHIPS", "Chip", "DesignPoint", "get_chip",
    "SparsityConfig",
    "Insight", "diagnose", "advise_report",
    "stats_to_dict", "export_json", "export_csv", "diff_stats", "diff_report",
    "__version__", "__product__",
]
