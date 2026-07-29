"""JSON/CSV export, run diffs, studio compare, lessons."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mini_tpu import (
    Dataflow, HostController, MemoryConfig, TPUConfig,
    export_csv, export_json, stats_to_dict, diff_stats, diff_report,
)
from mini_tpu.cli import main
from mini_tpu.studio import run_compare, run_stats_only, run_simulation


def _run(**kw):
    cfg = TPUConfig(
        rows=kw.get("rows", 4), cols=kw.get("cols", 4),
        dataflow=Dataflow(kw.get("dataflow", "os")),
        memory=MemoryConfig(
            dram_bw_bytes_per_cycle=kw.get("bw", 8), enabled=True),
    )
    rng = np.random.default_rng(0)
    A = rng.standard_normal((8, 8))
    B = rng.standard_normal((8, 8))
    return HostController(cfg).matmul(A, B)[1]


def test_stats_to_dict_and_json(tmp_path):
    st = _run()
    d = stats_to_dict(st, label="t")
    assert d["work"]["mac_ops"] == 8 * 8 * 8
    assert d["cycles"]["total"] == st.total_cycles
    path = export_json(st, str(tmp_path / "r.json"), label="t")
    loaded = json.loads(Path(path).read_text())
    assert loaded["label"] == "t"
    assert loaded["efficiency"]["utilization"] == pytest.approx(
        st.utilization, rel=1e-5, abs=1e-5)


def test_export_csv(tmp_path):
    a, b = _run(dataflow="os"), _run(dataflow="ws")
    path = export_csv([a, b], str(tmp_path / "r.csv"), labels=["os", "ws"])
    text = Path(path).read_text()
    assert "dataflow" in text and "os" in text and "ws" in text


def test_diff_stats_and_report():
    a, b = _run(dataflow="os"), _run(dataflow="ws")
    d = diff_stats(a, b)
    assert "delta" in d and "cycles" in d["delta"]
    rep = diff_report(a, b, name_a="OS", name_b="WS")
    assert "RUN DIFF" in rep and "cycles" in rep


def test_cli_json_and_diff(tmp_path, capsys):
    j = tmp_path / "out.json"
    assert main(["run", "-M", "8", "-K", "8", "-N", "8", "--rows", "4",
                 "--cols", "4", "--bw", "8", "--json", str(j)]) == 0
    assert j.exists()
    assert main(["diff", "--a", "os", "--b", "ws", "-M", "8", "-K", "8",
                 "-N", "8", "--rows", "4", "--cols", "4", "--bw", "8"]) == 0
    out = capsys.readouterr().out
    assert "RUN DIFF" in out


def test_cli_lesson_list(capsys):
    assert main(["lesson", "list"]) == 0
    assert "dataflow" in capsys.readouterr().out


def test_studio_stats_and_compare():
    cfg = {"rows": 4, "cols": 4, "M": 8, "K": 8, "N": 8, "bw": 8, "seed": 0}
    st = run_stats_only(cfg)
    assert st["work"]["mac_ops"] == 512
    cmp_ = run_compare(cfg)
    assert cmp_["fastest"] in ("os", "ws", "is")
    assert len(cmp_["rows"]) == 3
    assert "html" in cmp_ and "Talos" in cmp_["html"]
    assert cmp_["meta"]["macOps"] == 512


def test_studio_run_still_correct():
    p = run_simulation({"rows": 4, "cols": 4, "M": 8, "K": 8, "N": 8,
                        "dataflow": "ws", "bw": 8, "seed": 0})
    assert p["meta"]["correct"] is True
    assert p["meta"]["macOps"] == 512
