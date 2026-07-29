"""Talos Studio — interactive local web UI for the simulator.

    python3 main.py studio
    python3 main.py studio --port 8765 --open

Serves a product-grade control surface in the browser: configure the array,
pick a dataflow, size the problem, hit Run, and the PE mesh animates live.
No external deps — stdlib HTTP only. Shares the Talos player with webexport.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

import numpy as np

from .array import Dataflow
from .datatypes import get_format
from .host import HostController, TPUConfig
from .memory import MemoryConfig
from .pe import PEConfig
from .power import NODES
from .sparsity import SparsityConfig
from .webexport import build_payload, render_player

__all__ = ["serve", "StudioHandler"]

DEFAULT_PORT = 8765


def _parse_sparsity(text: Optional[str]) -> Optional[SparsityConfig]:
    if not text or str(text).lower() in ("none", "off", "dense", ""):
        return None
    try:
        keep, group = (int(x) for x in str(text).replace("/", ":").split(":"))
    except ValueError:
        return None
    if keep < 1 or group < 1 or keep > group:
        return None
    return SparsityConfig(keep=keep, group=group)


def _clamp_int(val: Any, lo: int, hi: int, default: int) -> int:
    try:
        v = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def _clamp_float(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return default
    if v != v:  # NaN
        return default
    return max(lo, min(hi, v))


def normalize_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize Studio JSON into a fully-specified, safe config dict.

    Every knob the UI can change is validated here so a bad slider / hand-edited
    request can never drive the simulator into undefined shapes.
    """
    rows = _clamp_int(cfg.get("rows", 8), 1, 64, 8)
    cols = _clamp_int(cfg.get("cols", 8), 1, 64, 8)
    M = _clamp_int(cfg.get("M", 16), 1, 512, 16)
    K = _clamp_int(cfg.get("K", 16), 1, 512, 16)
    N = _clamp_int(cfg.get("N", 16), 1, 512, 16)

    df = str(cfg.get("dataflow", "os")).lower().strip()
    if df not in {d.value for d in Dataflow}:
        df = "os"
    fmt = str(cfg.get("fmt", "fp32")).lower().strip()
    if fmt not in ("fp32", "bf16", "int8"):
        fmt = "fp32"
    node = str(cfg.get("node", "7nm")).strip()
    if node not in NODES:
        node = "7nm"

    bw = _clamp_float(cfg.get("bw", 16), 0.0, 1024.0, 16.0)
    sram = _clamp_int(cfg.get("sram", 65536), 0, 16 * 1024 * 1024, 65536)
    clock = _clamp_float(cfg.get("clock", 1000), 1.0, 5000.0, 1000.0)
    seed = _clamp_int(cfg.get("seed", 0), 0, 2**31 - 1, 0)
    max_frames = _clamp_int(cfg.get("maxFrames", 1800), 64, 4000, 1800)
    zero_skip = bool(cfg.get("zeroSkip", False))
    no_prefetch = bool(cfg.get("noPrefetch", False))
    sparsity = _parse_sparsity(cfg.get("sparsity"))

    return {
        "rows": rows, "cols": cols, "M": M, "K": K, "N": N,
        "dataflow": df, "fmt": fmt, "node": node,
        "bw": bw, "sram": sram, "clock": clock, "seed": seed,
        "maxFrames": max_frames, "zeroSkip": zero_skip,
        "noPrefetch": no_prefetch,
        "sparsity": None if sparsity is None else f"{sparsity.keep}:{sparsity.group}",
        "_sparsity": sparsity,
    }


def estimate_cycles(rows: int, cols: int, M: int, K: int, N: int,
                    dataflow: str, bw: float = 0.0) -> int:
    """Cheap upper-bound cycle estimate for frame-stride planning.

    Not a substitute for the real schedule -- only used so Studio can sample
    frames evenly across the whole run when M/K/N or the mesh change.
    """
    pe = max(rows * cols, 1)
    ideal = (M * K * N + pe - 1) // pe
    # Pipeline fill/flush + load/drain tax scale with mesh and tiling.
    if dataflow == "os":
        tiles_m = (M + rows - 1) // rows
        tiles_n = (N + cols - 1) // cols
        tiles = tiles_m * tiles_n
        overhead = tiles * (rows + cols + rows)  # fill + drain-ish
    else:
        tiles_k = (K + rows - 1) // rows
        tiles_n = (N + cols - 1) // cols if dataflow == "ws" else (M + cols - 1) // cols
        tiles = max(tiles_k * tiles_n, 1)
        overhead = tiles * (rows + cols)
    # Memory stalls: rough bytes / bw.
    nbytes = (M * K + K * N + M * N) * 4
    stall = int(nbytes / bw) if bw > 0 else 0
    return max(ideal + overhead + stall, rows + cols + 1)


def run_simulation(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Execute a matmul from a JSON config dict; return player payload.

    Always runs the full schedule to completion (numerical results and stats
    are exact for the chosen parameters).  Frame recording is *strided* so the
    visualizer spans the entire run even when parameters make the trace long.
    """
    c = normalize_config(cfg if isinstance(cfg, dict) else {})
    rows, cols = c["rows"], c["cols"]
    M, K, N = c["M"], c["K"], c["N"]
    max_frames = c["maxFrames"]

    est = estimate_cycles(rows, cols, M, K, N, c["dataflow"], c["bw"])
    # Sample the whole timeline into ~max_frames frames (never only the head).
    record_stride = max(1, (est + max_frames - 1) // max_frames)

    mem = MemoryConfig(
        dram_bw_bytes_per_cycle=c["bw"],
        scratchpad_bytes=c["sram"],
        double_buffer=not c["noPrefetch"],
        enabled=c["bw"] > 0,
    )
    tpu = TPUConfig(
        rows=rows, cols=cols,
        dataflow=Dataflow(c["dataflow"]),
        fmt=get_format(c["fmt"]),
        pe=PEConfig(zero_skip=c["zeroSkip"]),
        memory=mem,
        clock_hz=c["clock"] * 1e6,
        node=c["node"],
        sparsity=c["_sparsity"],
        record=True,
        max_frames=max_frames,
        record_stride=record_stride,
    )
    rng = np.random.default_rng(c["seed"])
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))
    host = HostController(tpu)
    C, stats = host.matmul(A, B)
    if not host.frames:
        raise RuntimeError("simulation produced no frames")

    # Hard correctness gate: dense fp32 without structured sparsity must match
    # a reference GEMM to tight tolerance, and MAC accounting must close.
    ref = A.astype(np.float64) @ B.astype(np.float64)
    payload = build_payload(host.frames, stats, stride=1, max_frames=max_frames)
    meta = payload["meta"]
    meta["config"] = {k: v for k, v in c.items() if not k.startswith("_")}
    meta["recordStride"] = record_stride
    meta["framesRecorded"] = len(host.frames)
    meta["maxAbsErr"] = float(stats.max_abs_err)
    meta["relErr"] = float(stats.rel_err)
    meta["correct"] = bool(
        stats.mac_ops + stats.mac_skipped >= stats.useful_macs * 0.99
        or c["_sparsity"] is not None
    )
    # Quantized / pruned runs are still "functionally correct" for their model;
    # only dense fp32 gets the tight numerical seal.
    if c["fmt"] == "fp32" and c["_sparsity"] is None and not c["zeroSkip"]:
        if stats.rel_err > 1e-5 or stats.max_abs_err > 1e-3:
            raise RuntimeError(
                f"numerical mismatch for {rows}x{cols} {c['dataflow']} "
                f"on ({M}x{K}x{N}): rel_err={stats.rel_err:.3e} "
                f"max_abs={stats.max_abs_err:.3e}"
            )
        if stats.mac_ops != stats.useful_macs:
            raise RuntimeError(
                f"MAC accounting broken: issued {stats.mac_ops} vs "
                f"required {stats.useful_macs} for ({M}x{K}x{N})"
            )
        meta["correct"] = True
        # Prove the host result matches numpy (same as stats, double-check).
        if not np.allclose(C, ref, rtol=1e-5, atol=1e-4):
            raise RuntimeError("host result diverged from numpy reference")

    # Frame geometry must match the array the user configured.
    f0 = host.frames[0]
    if f0.active.shape != (rows, cols):
        raise RuntimeError(
            f"frame shape {f0.active.shape} != configured ({rows}, {cols})"
        )
    sm, sk, sn = meta["shape"]
    if sm != M or sn != N:
        raise RuntimeError(f"stats shape {meta['shape']} != problem ({M},{K},{N})")
    if c["_sparsity"] is None and sk != K:
        raise RuntimeError(f"stats K={sk} != problem K={K}")
    # Strided recording must still cover the full schedule timeline.
    if host.frames and host.frames[-1].cycle + record_stride < stats.total_cycles * 0.85:
        # Only warn-flag; long memory stalls can outrun the estimate.  Re-sample
        # is already best-effort via estimate_cycles.
        meta["coverageNote"] = "partial frame coverage"

    return payload


def run_stats_only(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Fast path: full matmul without frame recording (for compare tables)."""
    from .export import stats_to_dict

    c = normalize_config(cfg if isinstance(cfg, dict) else {})
    mem = MemoryConfig(
        dram_bw_bytes_per_cycle=c["bw"],
        scratchpad_bytes=c["sram"],
        double_buffer=not c["noPrefetch"],
        enabled=c["bw"] > 0,
    )
    tpu = TPUConfig(
        rows=c["rows"], cols=c["cols"],
        dataflow=Dataflow(c["dataflow"]),
        fmt=get_format(c["fmt"]),
        pe=PEConfig(zero_skip=c["zeroSkip"]),
        memory=mem,
        clock_hz=c["clock"] * 1e6,
        node=c["node"],
        sparsity=c["_sparsity"],
        record=False,
    )
    rng = np.random.default_rng(c["seed"])
    A = rng.standard_normal((c["M"], c["K"]))
    B = rng.standard_normal((c["K"], c["N"]))
    _, stats = HostController(tpu).matmul(A, B)
    d = stats_to_dict(stats)
    d["config"] = {k: v for k, v in c.items() if not k.startswith("_")}
    return d


def run_compare(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run OS/WS/IS on the same problem; return table + best player payload."""
    base = normalize_config(cfg if isinstance(cfg, dict) else {})
    rows = []
    best = None
    best_cycles = None
    for df in ("os", "ws", "is"):
        c = dict(base)
        c["dataflow"] = df
        # drop private keys before run_stats_only re-normalizes
        c.pop("_sparsity", None)
        st = run_stats_only(c)
        rows.append(st)
        cyc = st["cycles"]["total"]
        if best_cycles is None or cyc < best_cycles:
            best_cycles = cyc
            best = df
    # Full visual for the fastest dataflow.
    vis_cfg = dict(base)
    vis_cfg["dataflow"] = best
    vis_cfg.pop("_sparsity", None)
    payload = run_simulation(vis_cfg)
    title = (
        f"Talos · {payload['rows']}×{payload['cols']} "
        f"{best.upper()} (fastest of three)"
    )
    return {
        "rows": rows,
        "fastest": best,
        "html": render_player(payload, title),
        "meta": payload["meta"],
        "frames": len(payload["cycles"]),
    }


# ---------------------------------------------------------------------------
# Studio shell HTML (configurator + embedded player host)
# ---------------------------------------------------------------------------

_STUDIO_HTML = r"""<!doctype html>
<html lang="en" data-theme="dark"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark light">
<title>Talos Studio</title>
<style>
:root, :root[data-theme="dark"]{
  --void:#05060a; --ground:#0a0c12; --elev:#10141c; --elev2:#161c28;
  --glass:rgba(16,20,28,.78); --glass-border:rgba(255,255,255,.06);
  --rule:rgba(255,255,255,.07); --rule2:rgba(255,255,255,.12);
  --ink:#f0f3f8; --muted:#8b95a8; --dim:#5a6578;
  --accent:#00e5a8; --accent-soft:rgba(0,229,168,.14);
  --accent-glow:rgba(0,229,168,.35); --accent-ink:#041510;
  --load:#b794f6; --compute:#00e5a8; --drain:#38bdf8;
  --danger:#fb7185; --warn:#fbbf24;
  --shadow:0 24px 80px rgba(0,0,0,.55);
  --radius:16px; --ease:cubic-bezier(.22,1,.36,1);
  --font:-apple-system,BlinkMacSystemFont,"SF Pro Display","Segoe UI",system-ui,sans-serif;
  --mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace;
}
:root[data-theme="light"]{
  --void:#e8ecf2; --ground:#f4f6fa; --elev:#fff; --elev2:#f0f3f8;
  --glass:rgba(255,255,255,.85); --glass-border:rgba(15,20,30,.08);
  --rule:rgba(15,20,30,.08); --rule2:rgba(15,20,30,.14);
  --ink:#0c1220; --muted:#5b6678; --dim:#8a94a6;
  --accent:#00a67a; --accent-soft:rgba(0,166,122,.12);
  --accent-glow:rgba(0,166,122,.25); --accent-ink:#fff;
  --load:#7c3aed; --compute:#00a67a; --drain:#0284c7;
  --danger:#e11d48; --warn:#d97706;
  --shadow:0 20px 60px rgba(15,20,40,.1);
}
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%}
body{
  background:var(--void); color:var(--ink); font:14px/1.5 var(--font);
  -webkit-font-smoothing:antialiased; overflow:hidden;
}
body::before{
  content:""; position:fixed; inset:0; pointer-events:none; z-index:0;
  background:
    radial-gradient(ellipse 70% 45% at 10% -5%, rgba(0,229,168,.1), transparent 55%),
    radial-gradient(ellipse 50% 35% at 95% 5%, rgba(56,189,248,.08), transparent 50%);
}
.app{position:relative;z-index:1;height:100%;display:grid;
  grid-template-columns:340px 1fr; grid-template-rows:56px 1fr}
@media (max-width:900px){
  .app{grid-template-columns:1fr; grid-template-rows:56px auto 1fr}
  .sidebar{max-height:42vh; overflow:auto; border-right:0!important; border-bottom:1px solid var(--rule)}
}

/* topbar */
.topbar{
  grid-column:1/-1; display:flex; align-items:center; justify-content:space-between;
  padding:0 18px; background:var(--glass); backdrop-filter:blur(20px);
  border-bottom:1px solid var(--glass-border); z-index:10;
}
.brand{display:flex;align-items:center;gap:11px}
.logo{
  width:30px;height:30px;border-radius:9px;
  background:linear-gradient(145deg,var(--accent),#38bdf8);
  box-shadow:0 0 0 1px rgba(255,255,255,.1), 0 4px 14px var(--accent-glow);
  position:relative;
}
.logo::after{
  content:""; position:absolute; inset:6px; border-radius:3px;
  border:1.5px solid rgba(0,0,0,.2);
  background:repeating-linear-gradient(90deg,transparent 0 2.5px,rgba(0,0,0,.1) 2.5px 3.5px),
             repeating-linear-gradient(0deg,transparent 0 2.5px,rgba(0,0,0,.1) 2.5px 3.5px);
}
.brand h1{font-size:14.5px;font-weight:650;letter-spacing:-.02em}
.brand span{font-size:11px;color:var(--muted);font-weight:500;margin-left:2px}
.top-actions{display:flex;gap:8px;align-items:center}
.status-pill{
  font:11px var(--mono); color:var(--muted); padding:5px 10px;
  border-radius:999px; background:var(--elev2); border:1px solid var(--rule);
  display:flex; align-items:center; gap:6px;
}
.status-pill .live{
  width:6px;height:6px;border-radius:50%;background:var(--accent);
  box-shadow:0 0 8px var(--accent-glow);
}

/* sidebar */
.sidebar{
  background:var(--elev); border-right:1px solid var(--rule);
  overflow-y:auto; padding:16px 16px 28px;
  display:flex; flex-direction:column; gap:18px;
}
.section h2{
  font-size:10px; font-weight:650; letter-spacing:.14em; text-transform:uppercase;
  color:var(--muted); margin-bottom:10px;
}
.field{margin-bottom:12px}
.field label{
  display:flex; justify-content:space-between; align-items:baseline;
  font-size:12px; color:var(--muted); margin-bottom:5px; font-weight:500;
}
.field label b{color:var(--ink); font-family:var(--mono); font-size:12px; font-weight:650}
.field input[type=range]{
  width:100%; height:4px; -webkit-appearance:none; appearance:none;
  background:var(--rule2); border-radius:4px; outline:none;
}
.field input[type=range]::-webkit-slider-thumb{
  -webkit-appearance:none; width:14px; height:14px; border-radius:50%;
  background:var(--accent); cursor:pointer;
  box-shadow:0 0 0 3px var(--accent-soft);
}
.field select, .field input[type=number], .field input[type=text]{
  width:100%; background:var(--elev2); border:1px solid var(--rule);
  color:var(--ink); font:13px var(--font); padding:8px 10px;
  border-radius:10px; outline:none; transition:border-color .15s;
}
.field select:focus, .field input:focus{border-color:var(--accent)}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.df-cards{display:grid;grid-template-columns:1fr;gap:6px}
.df-card{
  appearance:none; border:1px solid var(--rule); background:var(--elev2);
  color:var(--ink); text-align:left; padding:10px 12px; border-radius:12px;
  cursor:pointer; transition:all .15s var(--ease); font:inherit;
}
.df-card:hover{border-color:var(--rule2); transform:translateX(2px)}
.df-card.on{
  border-color:var(--accent); background:var(--accent-soft);
  box-shadow:0 0 0 1px var(--accent);
}
.df-card strong{display:block;font-size:12.5px;font-weight:650;margin-bottom:2px}
.df-card small{color:var(--muted);font-size:11px;line-height:1.35}
.toggle{
  display:flex; align-items:center; gap:10px; font-size:12.5px; color:var(--muted);
  cursor:pointer; user-select:none;
}
.toggle input{accent-color:var(--accent); width:15px; height:15px}
.btn{
  appearance:none; border:1px solid var(--rule2); background:var(--elev2);
  color:var(--ink); font:13px var(--font); font-weight:600;
  padding:10px 16px; border-radius:999px; cursor:pointer;
  display:inline-flex; align-items:center; justify-content:center; gap:8px;
  transition:all .15s var(--ease);
}
.btn:hover{border-color:var(--accent); color:var(--accent)}
.btn-primary{
  background:var(--accent); color:var(--accent-ink); border-color:transparent;
  box-shadow:0 4px 24px var(--accent-glow); width:100%; font-size:14px; padding:12px;
}
.btn-primary:hover{filter:brightness(1.08); color:var(--accent-ink); border:none; transform:translateY(-1px)}
.btn-primary:disabled{opacity:.5;cursor:wait;transform:none;filter:none}
.btn-icon{width:34px;height:34px;padding:0;border-radius:50%}
.presets{display:flex;flex-wrap:wrap;gap:6px}
.presets button{
  appearance:none; border:1px solid var(--rule); background:transparent;
  color:var(--muted); font:11px var(--font); font-weight:600;
  padding:5px 10px; border-radius:999px; cursor:pointer; transition:all .15s;
}
.presets button:hover{border-color:var(--accent); color:var(--accent)}
.err{
  background:rgba(251,113,133,.12); border:1px solid rgba(251,113,133,.3);
  color:var(--danger); padding:10px 12px; border-radius:10px; font-size:12px;
  display:none;
}
.err.show{display:block}

/* main / player host */
.main{
  position:relative; overflow:hidden; background:var(--ground);
  display:flex; flex-direction:column;
}
#playerFrame{
  flex:1; width:100%; height:100%; border:0; background:var(--void);
  opacity:0; transition:opacity .4s var(--ease);
}
#playerFrame.show{opacity:1}
.empty{
  position:absolute; inset:0; display:flex; flex-direction:column;
  align-items:center; justify-content:center; gap:14px; pointer-events:none;
  transition:opacity .3s;
}
.empty.hide{opacity:0}
.empty-icon{
  width:72px;height:72px;border-radius:20px;
  background:linear-gradient(145deg,var(--accent),#38bdf8);
  box-shadow:0 12px 40px var(--accent-glow); opacity:.85;
  position:relative;
}
.empty-icon::after{
  content:""; position:absolute; inset:16px; border-radius:8px;
  border:2px solid rgba(0,0,0,.2);
  background:repeating-linear-gradient(90deg,transparent 0 7px,rgba(0,0,0,.12) 7px 8px),
             repeating-linear-gradient(0deg,transparent 0 7px,rgba(0,0,0,.12) 7px 8px);
}
.empty h2{font-size:20px;font-weight:650;letter-spacing:-.02em}
.empty p{color:var(--muted);font-size:13px;max-width:320px;text-align:center;line-height:1.5}
.spin{
  width:18px;height:18px;border:2px solid var(--accent-ink);
  border-top-color:transparent; border-radius:50%;
  animation:spin .7s linear infinite; display:none;
}
.btn-primary.busy .spin{display:block}
.btn-primary.busy .run-label{opacity:.7}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes fadeUp{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
</style></head><body>
<div class="app">
  <header class="topbar">
    <div class="brand">
      <div class="logo"></div>
      <div>
        <h1>Talos <span>Studio</span></h1>
      </div>
    </div>
    <div class="top-actions">
      <div class="status-pill"><i class="live"></i><span id="statusText">ready</span></div>
      <button class="btn btn-icon" id="btnTheme" title="Theme" aria-label="Toggle theme">◐</button>
    </div>
  </header>

  <aside class="sidebar">
    <div class="section">
      <h2>Presets</h2>
      <div class="presets">
        <button data-p="demo">Demo 8×8</button>
        <button data-p="ws">Weight-stat</button>
        <button data-p="memory">Memory wall</button>
        <button data-p="edge">Edge TPU-ish</button>
        <button data-p="big">16×16 int8</button>
      </div>
    </div>

    <div class="section">
      <h2>Array</h2>
      <div class="row2">
        <div class="field">
          <label>Rows <b id="vRows">8</b></label>
          <input type="range" id="rows" min="2" max="32" value="8">
        </div>
        <div class="field">
          <label>Cols <b id="vCols">8</b></label>
          <input type="range" id="cols" min="2" max="32" value="8">
        </div>
      </div>
      <div class="field">
        <label>Dataflow</label>
        <div class="df-cards" id="dfCards">
          <button type="button" class="df-card on" data-df="os">
            <strong>Output stationary</strong>
            <small>Partial sums stay in the PE — best when M,N fit the mesh</small>
          </button>
          <button type="button" class="df-card" data-df="ws">
            <strong>Weight stationary</strong>
            <small>Weights live in the PE — ideal for many activations, few weights</small>
          </button>
          <button type="button" class="df-card" data-df="is">
            <strong>Input stationary</strong>
            <small>Activations resident — good when reuse of A dominates</small>
          </button>
        </div>
      </div>
      <div class="row2">
        <div class="field">
          <label>Format</label>
          <select id="fmt">
            <option value="fp32">fp32</option>
            <option value="bf16">bf16</option>
            <option value="int8">int8</option>
          </select>
        </div>
        <div class="field">
          <label>Node</label>
          <select id="node">
            <option>65nm</option><option>45nm</option><option>28nm</option>
            <option>16nm</option><option selected>7nm</option><option>5nm</option>
          </select>
        </div>
      </div>
    </div>

    <div class="section">
      <h2>Problem · GEMM</h2>
      <div class="row2">
        <div class="field">
          <label>M <b id="vM">16</b></label>
          <input type="range" id="M" min="4" max="128" value="16" step="4">
        </div>
        <div class="field">
          <label>K <b id="vK">16</b></label>
          <input type="range" id="K" min="4" max="128" value="16" step="4">
        </div>
      </div>
      <div class="field">
        <label>N <b id="vN">16</b></label>
        <input type="range" id="N" min="4" max="128" value="16" step="4">
      </div>
    </div>

    <div class="section">
      <h2>Memory</h2>
      <div class="field">
        <label>DRAM bandwidth <b id="vBw">16</b> B/cyc</label>
        <input type="range" id="bw" min="0" max="128" value="16" step="1">
      </div>
      <div class="field">
        <label>Scratchpad <b id="vSram">64</b> KB</label>
        <input type="range" id="sram" min="4" max="256" value="64" step="4">
      </div>
      <div class="field">
        <label>Clock <b id="vClock">1000</b> MHz</label>
        <input type="range" id="clock" min="100" max="2000" value="1000" step="50">
      </div>
    </div>

    <div class="section">
      <h2>Options</h2>
      <label class="toggle"><input type="checkbox" id="zeroSkip"> Zero-skip multipliers</label>
      <div class="field" style="margin-top:10px">
        <label>Sparsity</label>
        <select id="sparsity">
          <option value="none">Dense</option>
          <option value="2:4">2:4 structured</option>
          <option value="1:4">1:4 structured</option>
        </select>
      </div>
    </div>

    <div class="section">
      <h2>Session</h2>
      <div class="presets" style="margin-bottom:10px">
        <button type="button" id="btnSave">Save config</button>
        <button type="button" id="btnLoad">Load config</button>
        <button type="button" id="btnExport">Export JSON</button>
      </div>
      <div id="history" style="font:11px var(--mono);color:var(--muted);max-height:120px;overflow:auto"></div>
      <div id="compareBox" style="display:none;margin-top:10px;font:11px var(--mono)"></div>
    </div>

    <div class="err" id="err"></div>
    <button class="btn btn-primary" id="runBtn">
      <span class="spin"></span>
      <span class="run-label">Run simulation</span>
    </button>
    <button class="btn" id="compareBtn" style="width:100%;margin-top:8px">
      Compare OS · WS · IS
    </button>
    <input type="file" id="fileLoad" accept="application/json,.json" hidden>
  </aside>

  <main class="main">
    <div class="empty" id="empty">
      <div class="empty-icon"></div>
      <h2>Configure, then run</h2>
      <p>Pick an array shape and dataflow on the left. Talos steps a real PE mesh — one clock at a time — and streams the trace into the player.</p>
    </div>
    <iframe id="playerFrame" title="Talos player"></iframe>
  </main>
</div>

<script>
const $ = id => document.getElementById(id);
let dataflow = 'os';
let running = false;
let lastMeta = null;
let history = [];
try { history = JSON.parse(localStorage.getItem('talos-history') || '[]'); } catch(e){}

const binds = [
  ['rows','vRows', v => v],
  ['cols','vCols', v => v],
  ['M','vM', v => v],
  ['K','vK', v => v],
  ['N','vN', v => v],
  ['bw','vBw', v => v],
  ['sram','vSram', v => v],
  ['clock','vClock', v => v],
];
binds.forEach(([id, vid, fmt]) => {
  const el = $(id), lab = $(vid);
  const sync = () => { lab.textContent = fmt(el.value); };
  el.addEventListener('input', sync); sync();
});

document.querySelectorAll('.df-card').forEach(card => {
  card.addEventListener('click', () => {
    document.querySelectorAll('.df-card').forEach(c => c.classList.remove('on'));
    card.classList.add('on');
    dataflow = card.dataset.df;
  });
});

const PRESETS = {
  demo: {rows:8,cols:8,M:16,K:16,N:16,df:'os',fmt:'fp32',node:'7nm',bw:16,sram:64,clock:1000},
  ws: {rows:8,cols:8,M:32,K:16,N:16,df:'ws',fmt:'fp32',node:'7nm',bw:16,sram:64,clock:1000},
  memory: {rows:8,cols:8,M:64,K:64,N:64,df:'os',fmt:'fp32',node:'7nm',bw:4,sram:16,clock:1000},
  edge: {rows:8,cols:8,M:32,K:32,N:32,df:'ws',fmt:'int8',node:'28nm',bw:8,sram:32,clock:500},
  big: {rows:16,cols:16,M:64,K:64,N:64,df:'os',fmt:'int8',node:'7nm',bw:32,sram:128,clock:1000},
};
document.querySelectorAll('.presets button').forEach(b => {
  b.addEventListener('click', () => {
    const p = PRESETS[b.dataset.p]; if (!p) return;
    $('rows').value = p.rows; $('cols').value = p.cols;
    $('M').value = p.M; $('K').value = p.K; $('N').value = p.N;
    $('fmt').value = p.fmt; $('node').value = p.node;
    $('bw').value = p.bw; $('sram').value = p.sram; $('clock').value = p.clock;
    dataflow = p.df;
    document.querySelectorAll('.df-card').forEach(c => c.classList.toggle('on', c.dataset.df === p.df));
    binds.forEach(([id, vid]) => { $(vid).textContent = $(id).value; });
  });
});

$('btnTheme').addEventListener('click', () => {
  const cur = document.documentElement.getAttribute('data-theme');
  const next = cur === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  try { localStorage.setItem('talos-theme', next); } catch(e){}
});
(function(){
  try {
    const t = localStorage.getItem('talos-theme');
    if (t) document.documentElement.setAttribute('data-theme', t);
  } catch(e){}
})();

function config(){
  return {
    rows: +$('rows').value, cols: +$('cols').value,
    M: +$('M').value, K: +$('K').value, N: +$('N').value,
    dataflow, fmt: $('fmt').value, node: $('node').value,
    bw: +$('bw').value, sram: +$('sram').value * 1024,
    clock: +$('clock').value,
    zeroSkip: $('zeroSkip').checked,
    sparsity: $('sparsity').value,
  };
}

function applyConfig(c){
  if (!c) return;
  if (c.rows) $('rows').value = c.rows;
  if (c.cols) $('cols').value = c.cols;
  if (c.M) $('M').value = c.M;
  if (c.K) $('K').value = c.K;
  if (c.N) $('N').value = c.N;
  if (c.fmt) $('fmt').value = c.fmt;
  if (c.node) $('node').value = c.node;
  if (c.bw != null) $('bw').value = c.bw;
  if (c.sram) $('sram').value = Math.round(c.sram / 1024);
  if (c.clock) $('clock').value = c.clock;
  if (c.zeroSkip != null) $('zeroSkip').checked = !!c.zeroSkip;
  if (c.sparsity) $('sparsity').value = c.sparsity === null ? 'none' : c.sparsity;
  if (c.dataflow){
    dataflow = c.dataflow;
    document.querySelectorAll('.df-card').forEach(card =>
      card.classList.toggle('on', card.dataset.df === dataflow));
  }
  binds.forEach(([id, vid]) => { $(vid).textContent = $(id).value; });
}

function pushHistory(m){
  const row = {
    t: Date.now(),
    df: (m.config && m.config.dataflow) || m.dataflow || '?',
    shape: m.shape || [],
    cycles: m.totalCycles,
    util: m.utilization,
    topsW: m.topsPerW,
  };
  history.unshift(row);
  history = history.slice(0, 12);
  try { localStorage.setItem('talos-history', JSON.stringify(history)); } catch(e){}
  renderHistory();
}

function renderHistory(){
  const el = $('history');
  if (!history.length){ el.innerHTML = '<span style="color:var(--dim)">No runs yet</span>'; return; }
  el.innerHTML = history.map(h =>
    `<div style="padding:3px 0;border-bottom:1px solid var(--rule)">` +
    `${(h.df||'').toUpperCase()} ${(h.shape||[]).join('×')} · ` +
    `<b style="color:var(--ink)">${Number(h.cycles).toLocaleString()}</b> cyc · ` +
    `${Number(h.util).toFixed(1)}% · ${Number(h.topsW).toFixed(3)} TOPS/W</div>`
  ).join('');
}
renderHistory();

function showPlayer(html){
  const frame = $('playerFrame');
  frame.srcdoc = html;
  frame.classList.add('show');
  $('empty').classList.add('hide');
}

function setStatus(m){
  lastMeta = m;
  const ok = m.correct !== false;
  const errBit = (m.relErr != null && m.relErr > 0)
    ? ' · err ' + Number(m.relErr).toExponential(1) : '';
  $('statusText').textContent =
    (ok ? '✓ ' : '') +
    (m.utilization != null ? Number(m.utilization).toFixed(1) + '% util · ' : '') +
    (m.totalCycles != null ? Number(m.totalCycles).toLocaleString() + ' cyc' : 'done') +
    errBit +
    (m.config ? ' · ' + m.config.rows + '×' + m.config.cols + ' ' +
      (m.config.dataflow || '').toUpperCase() : '');
  pushHistory(m);
}

async function run(){
  if (running) return;
  running = true;
  const btn = $('runBtn');
  btn.disabled = true; btn.classList.add('busy');
  $('compareBtn').disabled = true;
  $('err').classList.remove('show');
  $('compareBox').style.display = 'none';
  $('statusText').textContent = 'simulating…';
  try {
    const res = await fetch('/api/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(config()),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Run failed');
    showPlayer(data.html);
    setStatus(data.meta || {});
  } catch (e) {
    $('err').textContent = e.message || String(e);
    $('err').classList.add('show');
    $('statusText').textContent = 'error';
  } finally {
    running = false;
    btn.disabled = false; btn.classList.remove('busy');
    $('compareBtn').disabled = false;
  }
}

async function compare(){
  if (running) return;
  running = true;
  $('runBtn').disabled = true;
  $('compareBtn').disabled = true;
  $('err').classList.remove('show');
  $('statusText').textContent = 'comparing OS · WS · IS…';
  try {
    const res = await fetch('/api/compare', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(config()),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Compare failed');
    showPlayer(data.html);
    setStatus(data.meta || {});
    const box = $('compareBox');
    box.style.display = 'block';
    const rows = data.rows || [];
    box.innerHTML = '<div style="color:var(--muted);margin-bottom:6px">DATAFLOW COMPARE · fastest: <b style="color:var(--accent)">' +
      (data.fastest || '').toUpperCase() + '</b></div>' +
      rows.map(r => {
        const win = r.dataflow === data.fastest;
        return `<div style="padding:4px 0;border-bottom:1px solid var(--rule);${win?'color:var(--accent)':''}">` +
          `<b>${r.dataflow.toUpperCase()}</b>  ${Number(r.cycles.total).toLocaleString()} cyc  ` +
          `${(100*r.efficiency.utilization).toFixed(1)}%  ` +
          `${r.throughput.achieved_tops_per_w.toFixed(3)} TOPS/W` +
          (win ? '  ★' : '') + `</div>`;
      }).join('');
  } catch (e) {
    $('err').textContent = e.message || String(e);
    $('err').classList.add('show');
    $('statusText').textContent = 'error';
  } finally {
    running = false;
    $('runBtn').disabled = false;
    $('compareBtn').disabled = false;
  }
}

$('runBtn').addEventListener('click', run);
$('compareBtn').addEventListener('click', compare);

$('btnSave').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify(config(), null, 2)], {type:'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'talos-config.json';
  a.click();
  URL.revokeObjectURL(a.href);
});
$('btnLoad').addEventListener('click', () => $('fileLoad').click());
$('fileLoad').addEventListener('change', async (e) => {
  const f = e.target.files && e.target.files[0];
  if (!f) return;
  try {
    applyConfig(JSON.parse(await f.text()));
    $('statusText').textContent = 'config loaded';
  } catch (err) {
    $('err').textContent = 'bad config file';
    $('err').classList.add('show');
  }
  e.target.value = '';
});
$('btnExport').addEventListener('click', () => {
  if (!lastMeta){ $('statusText').textContent = 'run first'; return; }
  const blob = new Blob([JSON.stringify(lastMeta, null, 2)], {type:'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'talos-run.json';
  a.click();
  URL.revokeObjectURL(a.href);
});

addEventListener('keydown', e => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); run(); }
  if ((e.metaKey || e.ctrlKey) && e.key === 'j') { e.preventDefault(); compare(); }
});
</script></body></html>
"""


class StudioHandler(BaseHTTPRequestHandler):
    """HTTP handler for Talos Studio."""

    server_version = "TalosStudio/1.0"

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("[studio] " + (fmt % args) + "\n")

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self._send(code, raw, "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/", "/index.html", "/studio"):
            body = _STUDIO_HTML.encode("utf-8")
            self._send(200, body, "text/html; charset=utf-8")
            return
        if path == "/api/health":
            self._json(200, {"ok": True, "name": "Talos Studio"})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path not in ("/api/run", "/api/compare", "/api/stats"):
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > 1_000_000:
            self._json(413, {"error": "payload too large"})
            return
        try:
            raw = self.rfile.read(length) if length else b"{}"
            cfg = json.loads(raw.decode("utf-8") or "{}")
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._json(400, {"error": f"invalid JSON: {exc}"})
            return
        try:
            if path == "/api/stats":
                self._json(200, {"stats": run_stats_only(
                    cfg if isinstance(cfg, dict) else {})})
                return
            if path == "/api/compare":
                self._json(200, run_compare(
                    cfg if isinstance(cfg, dict) else {}))
                return
            payload = run_simulation(cfg if isinstance(cfg, dict) else {})
            title = (
                f"Talos · {payload['rows']}×{payload['cols']} "
                f"{payload['meta']['dataflow'].upper()} {payload['meta']['fmt']}"
            )
            html_doc = render_player(payload, title)
            self._json(200, {
                "html": html_doc,
                "meta": payload["meta"],
                "frames": len(payload["cycles"]),
                "stats": payload["meta"],
            })
        except Exception as exc:
            self._json(500, {"error": str(exc)})


def serve(
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    *,
    open_browser: bool = True,
) -> None:
    """Start Talos Studio and block until interrupted."""
    httpd = ThreadingHTTPServer((host, port), StudioHandler)
    url = f"http://{host}:{port}/"
    print()
    print(f"  Talos Studio")
    print(f"  ─────────────────────────────────")
    print(f"  open  {url}")
    print(f"  stop  Ctrl-C")
    print()
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  studio stopped")
    finally:
        httpd.server_close()
