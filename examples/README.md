# Talos examples

Small scripts that show the library API. From the repo root:

```bash
pip install -e .
mkdir -p out
python examples/quickstart.py
python examples/compare_dataflows.py
python examples/sweep_bandwidth.py
```

| Script | What it teaches |
|--------|-----------------|
| `quickstart.py` | one matmul, report, advisor, JSON export, numpy check |
| `compare_dataflows.py` | OS vs WS vs IS under memory pressure |
| `sweep_bandwidth.py` | roofline intuition via a DRAM bandwidth sweep |

CLI equivalents:

```bash
python main.py lesson list
python main.py lesson dataflow
python main.py lesson memory-wall
python main.py run -M 64 -K 64 -N 64 --json out/run.json --advise
python main.py studio
```
