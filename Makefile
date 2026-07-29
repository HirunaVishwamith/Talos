# Talos -- cycle-accurate systolic array simulator
#          (bronze automaton of Crete; a pure-Python PE mesh)
#
#   make            list the targets
#   make studio     open the interactive web UI
#   make test       run the suite
#   make docs       regenerate every figure and the interactive page
#   make tour       run the whole guided sequence end to end

PYTHON  ?= python3
PIP     ?= $(PYTHON) -m pip
PYTEST  ?= $(PYTHON) -m pytest
MAIN    ?= $(PYTHON) main.py
DOCS    ?= docs
OUT     ?= out
# Headless-safe figure backend for gif/docs/plots (override if you have a display).
export MPLBACKEND ?= Agg

# Defaults for the ad-hoc targets; override on the command line, e.g.
#   make run ROWS=16 COLS=16 M=128 K=128 N=128 FMT=int8 BW=16
ROWS    ?= 8
COLS    ?= 8
M       ?= 64
K       ?= 64
N       ?= 64
FMT     ?= fp32
NODE    ?= 7nm
DF      ?= os
BW      ?= 16
SRAM    ?= 65536
ARGS    ?=

ARRAY := --rows $(ROWS) --cols $(COLS) --fmt $(FMT) --node $(NODE) --dataflow $(DF)
PROB  := -M $(M) -K $(K) -N $(N)
MEM   := --bw $(BW) --sram $(SRAM)

.DEFAULT_GOAL := help
.PHONY: help install test test-fast test-core test-analysis check \
        demo term run advise compare roofline explore silicon sparsity \
        workloads gif html studio docs plots tour bench lessons examples \
        clean distclean

# ---------------------------------------------------------------- meta

help:
	@echo ""
	@echo "  Talos  —  a bronze mind for silicon"
	@echo "  ------------------------------------------------------------------"
	@echo "  setup"
	@echo "    make install        install numpy, matplotlib, pytest"
	@echo ""
	@echo "  UI"
	@echo "    make studio         open Talos Studio in the browser"
	@echo "    make html           standalone interactive player page"
	@echo "    make demo           live matplotlib cockpit (needs a display)"
	@echo "    make term           terminal animation (ssh-safe; LOOP=1 to loop)"
	@echo "    make gif            render $(OUT)/talos.gif"
	@echo "    make plots          waveforms + analysis figures -> $(OUT)/plots/"
	@echo "    make docs           regenerate every README figure in $(DOCS)/"
	@echo ""
	@echo "  verify"
	@echo "    make test           full suite"
	@echo "    make test-fast      skip the plot/export rendering tests"
	@echo "    make check          byte-compile every module"
	@echo ""
	@echo "  explore  (all accept ROWS= COLS= M= K= N= FMT= NODE= DF= BW= SRAM=)"
	@echo "    make run            one GEMM, full report"
	@echo "    make advise         ...plus the bottleneck analysis"
	@echo "    make compare        all three dataflows head to head"
	@echo "    make roofline       sweep DRAM bandwidth"
	@echo "    make explore        design space search + Pareto front"
	@echo "    make silicon        compare against TPUv1, A100, Eyeriss..."
	@echo "    make sparsity       zero-skip vs structured 2:4"
	@echo "    make workloads      GEMM, MLP, attention head, conv2d"
	@echo "    make bench          scaling sweep across array sizes"
	@echo ""
	@echo "    make tour           run the guided sequence end to end"
	@echo "    make lessons        list + run guided micro-experiments"
	@echo "    make examples       run library cookbook scripts"
	@echo "    make clean          remove generated artifacts"
	@echo ""

install:
	$(PIP) install --quiet -e ".[dev]"
	@echo "ready -- try 'make studio', 'make lessons', or 'make tour'"

# ---------------------------------------------------------------- verify

test:
	$(PYTEST) tests/ -q

test-fast:
	$(PYTEST) tests/ -q -k "not plot and not html and not cockpit and not render"

test-core:
	$(PYTEST) tests/test_mini_tpu.py -q

test-analysis:
	$(PYTEST) tests/test_analysis.py -q

check:
	$(PYTHON) -m compileall -q mini_tpu main.py tests && echo "all modules compile"

# ---------------------------------------------------------------- explore

run:
	$(MAIN) run $(ARRAY) $(PROB) $(MEM) $(ARGS)

advise:
	$(MAIN) run $(ARRAY) $(PROB) $(MEM) --advise $(ARGS)

compare:
	$(MAIN) compare $(ARRAY) $(PROB) $(MEM) $(ARGS)

roofline:
	$(MAIN) roofline $(ARRAY) $(PROB) --sram $(SRAM) $(ARGS)

explore:
	$(MAIN) explore $(PROB) --node $(NODE) --bw $(BW) --sram $(SRAM) $(ARGS)

silicon:
	$(MAIN) silicon --rows 256 --cols 256 --fmt int8 --node 28nm --clock 700 \
		-M 128 -K 128 -N 128 $(ARGS)

sparsity:
	$(MAIN) sparsity $(ARRAY) $(ARGS)

workloads:
	@for w in gemm mlp attention conv2d; do \
		echo ""; echo "=== $$w ==="; \
		$(MAIN) workload $$w $(ARRAY) $(MEM) || exit 1; \
	done

bench:
	@echo ""
	@echo "  scaling a $(M)x$(K)x$(N) GEMM across array sizes ($(FMT), $(NODE))"
	@echo ""
	@printf "  %-9s %10s %8s %9s %10s %10s\n" array cycles util% "MAC/cyc" "energy uJ" "TOPS/W"
	@printf "  %-9s %10s %8s %9s %10s %10s\n" --------- ---------- -------- --------- ---------- ----------
	@for s in 4 8 16 32; do \
		$(PYTHON) -c "import sys; sys.argv=['x']; \
from mini_tpu import HostController, TPUConfig, MemoryConfig, Dataflow, get_format; \
import numpy as np; r=np.random.default_rng(0); \
h=HostController(TPUConfig(rows=$$s, cols=$$s, fmt=get_format('$(FMT)'), node='$(NODE)', \
  dataflow=Dataflow('$(DF)'), memory=MemoryConfig(dram_bw_bytes_per_cycle=$(BW), \
  scratchpad_bytes=$(SRAM), enabled=True))); \
_,st=h.matmul(r.standard_normal(($(M),$(K))), r.standard_normal(($(K),$(N)))); \
print('  %-9s %10s %8.1f %9.2f %10.4f %10.3f' % ('$${s}x$${s}', format(st.total_cycles,','), \
  100*st.utilization, st.macs_per_cycle, st.energy.total/1e6, st.achieved_tops_per_w))"; \
	done
	@echo ""

# ---------------------------------------------------------------- visuals

demo:
	$(MAIN) demo $(ARRAY) $(PROB) $(MEM) --viz mpl --loop $(ARGS)

# Terminal animation.  Default is one pass so CI/scripts finish; LOOP=1 loops.
term:
	$(MAIN) demo $(ARRAY) $(PROB) $(MEM) --viz term --fps 10 \
		$(if $(filter 1,$(LOOP)),--loop,) $(ARGS)

$(OUT):
	@mkdir -p $(OUT)

gif: $(OUT)
	$(MAIN) run --rows 8 --cols 8 -M 8 -K 8 -N 8 --bw 8 --sram 4096 \
		--viz mpl --save $(OUT)/talos.gif --fps 8 --max-frames 6000
	@echo "wrote $(OUT)/talos.gif"

html: $(OUT)
	$(MAIN) run $(ARRAY) -M 16 -K 16 -N 16 $(MEM) --html $(OUT)/talos.html
	@echo "open $(OUT)/talos.html in a browser"

studio:
	$(MAIN) studio --port 8765 $(ARGS)

# PE waveform + waterfall, energy, spacetime, timeline for the current knobs.
plots: $(OUT)
	@mkdir -p $(OUT)/plots
	$(MAIN) run $(ARRAY) $(PROB) $(MEM) --plots $(OUT)/plots $(ARGS)
	@echo "open $(OUT)/plots/  (waveform.png, waterfall.png, spacetime.png, ...)"

docs:
	@mkdir -p $(DOCS)
	$(PYTHON) tools/build_docs.py $(DOCS)
	@test -f $(DOCS)/waveform.png && test -f $(DOCS)/spacetime.png && \
		echo "docs ok: waveform, spacetime, cockpit, energy, ..."

# ---------------------------------------------------------------- tour

tour:
	@echo ""; echo "############ 1. one GEMM, with the bottleneck analysis"
	@$(MAIN) run --rows 8 --cols 8 -M 64 -K 64 -N 64 --bw 8 --sram 4096 --advise
	@echo ""; echo "############ 2. the three dataflows, under memory pressure"
	@$(MAIN) compare --rows 16 --cols 16 -M 64 -K 64 -N 64 --bw 16
	@echo ""; echo "############ 3. where the memory wall is"
	@$(MAIN) roofline --rows 16 --cols 16 -M 64 -K 64 -N 64 --sram 8192
	@echo ""; echo "############ 4. two kinds of sparsity, two different prizes"
	@$(MAIN) sparsity
	@echo ""; echo "############ 5. searching the design space"
	@$(MAIN) explore -M 32 -K 32 -N 32 --bw 16
	@echo ""; echo "############ 6. how it stacks up against real silicon"
	@$(MAIN) silicon --rows 256 --cols 256 --fmt int8 --node 28nm --clock 700 \
		-M 128 -K 128 -N 128
	@echo ""; echo "############ done -- 'make docs' for the figures"

lessons:
	@$(MAIN) lesson list
	@echo ""; echo "############ lesson: dataflow"
	@$(MAIN) lesson dataflow
	@echo ""; echo "############ lesson: precision"
	@$(MAIN) lesson precision

examples: $(OUT)
	$(PYTHON) examples/quickstart.py
	$(PYTHON) examples/compare_dataflows.py
	$(PYTHON) examples/sweep_bandwidth.py

# ---------------------------------------------------------------- clean

clean:
	rm -rf $(OUT) .pytest_cache
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name '*.pyc' -delete
	@echo "cleaned"

distclean: clean
	rm -f $(DOCS)/*.png $(DOCS)/*.gif $(DOCS)/*.html
	@echo "removed generated docs too"
