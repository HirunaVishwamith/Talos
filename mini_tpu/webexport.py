"""Export a run as a single self-contained HTML page — the Talos player.

One file, no Python, no install, opens in any browser. Frame data is quantized
to bytes and base64'd; the player (canvas renderer, scrubber, speed control,
keyboard shortcuts, PE inspector, animated metrics) is pure inline CSS/JS.

    from mini_tpu.webexport import export_html
    export_html(host.frames, stats, "run.html")
"""

from __future__ import annotations

import base64
import html
import json
import os
from typing import Optional, Sequence

import numpy as np

from .array import Dataflow, Frame
from .metrics import RunStats

__all__ = ["export_html", "build_payload"]


def _quantize(arrays, vmax: float) -> str:
    """Pack a list of (R,C) float arrays into base64 bytes, 0..255."""
    stack = np.stack([np.abs(np.nan_to_num(a)) for a in arrays])
    q = np.clip(stack / max(vmax, 1e-12), 0, 1) * 255.0
    return base64.b64encode(q.astype(np.uint8).tobytes()).decode("ascii")


def _bits(arrays) -> str:
    stack = np.stack([np.asarray(a, dtype=np.uint8) for a in arrays])
    return base64.b64encode(stack.tobytes()).decode("ascii")


def build_payload(
    frames: Sequence[Frame],
    stats: RunStats,
    *,
    stride: int = 1,
    max_frames: int = 2400,
) -> dict:
    """Build the JSON payload the player consumes. Used by export and studio."""
    if not frames:
        raise ValueError("no frames recorded -- use TPUConfig(record=True)")
    frames = list(frames)[::max(1, stride)][:max_frames]
    rows, cols = frames[0].active.shape
    is_os = stats.dataflow == Dataflow.OUTPUT_STATIONARY.value

    heat, load_flags = [], []
    for f in frames:
        if f.phase == "load":
            heat.append(np.nan_to_num(f.weight))
            load_flags.append(1)
        else:
            heat.append(f.psum if is_os else np.nan_to_num(f.b_in))
            load_flags.append(0)

    def robust(vals):
        v = np.abs(np.concatenate([np.asarray(a).ravel() for a in vals]))
        v = v[np.isfinite(v)]
        return float(np.percentile(v, 99)) if v.size else 1.0

    compute_heat = [h for h, l in zip(heat, load_flags) if not l] or heat
    load_heat = [h for h, l in zip(heat, load_flags) if l] or [np.zeros((rows, cols))]
    vmax_c, vmax_l = robust(compute_heat), robust(load_heat)

    norm = [h / (vmax_l if l else vmax_c) for h, l in zip(heat, load_flags)]

    insights = []
    try:
        from .advisor import diagnose
        for ins in diagnose(stats)[:6]:
            insights.append({
                "severity": ins.severity,
                "title": ins.title,
                "detail": ins.detail,
                "fix": ins.fix,
            })
    except Exception:
        pass

    return {
        "rows": rows, "cols": cols,
        "cycles": [int(f.cycle) for f in frames],
        "tiles": [int(f.tile) for f in frames],
        "phases": [f.phase for f in frames],
        "heat": _quantize(norm, 1.0),
        "active": _bits([f.active for f in frames]),
        "west": _bits([np.isfinite(f.west_inject) for f in frames]),
        "north": _bits([np.isfinite(f.north_inject) for f in frames]),
        "aIn": _bits([np.isfinite(f.a_in) for f in frames]),
        "bIn": _bits([np.isfinite(f.b_in) for f in frames]),
        "values": [[round(float(v), 3) for v in h.reshape(-1)] for h in heat]
                  if rows * cols <= 256 else None,
        "meta": {
            "dataflow": stats.dataflow, "fmt": stats.fmt, "node": stats.node,
            "shape": list(stats.shape),
            "totalCycles": int(stats.total_cycles),
            "totalTiles": int(stats.tiles),
            "utilization": round(100 * stats.utilization, 2),
            "occupancy": round(100 * stats.mean_occupancy, 2),
            "macOps": int(stats.mac_ops),
            "usefulMacs": int(stats.useful_macs),
            "macsPerCycle": round(stats.macs_per_cycle, 3),
            "peakTops": round(stats.peak_tops, 4),
            "achievedTops": round(stats.achieved_tops, 4),
            "topsPerW": round(stats.achieved_tops_per_w, 4),
            "peakTopsPerW": round(stats.peak_tops_per_w, 4),
            "areaMm2": round(stats.area.total_mm2, 5) if stats.area else 0,
            "energyUj": round(stats.energy.total / 1e6, 5) if stats.energy else 0,
            "energyPerMacPj": round(stats.energy_per_mac_pj, 3),
            "stall": int(stats.stall_cycles),
            "loadCycles": int(stats.load_cycles),
            "drainCycles": int(stats.drain_cycles),
            "computeCycles": int(stats.compute_cycles),
            "mfu": round(100 * stats.mfu, 2),
            "arithIntensity": round(stats.arithmetic_intensity, 3),
            "isMemoryBound": bool(stats.is_memory_bound),
            "operandReuse": round(stats.operand_reuse, 2),
            "bwUtil": round(100 * stats.bandwidth_utilization, 1),
            "clockMhz": round(stats.clock_hz / 1e6, 1),
            "energyParts": ({k: round(v / 1e6, 6)
                             for k, v in stats.energy.components().items()
                             if v > 0} if stats.energy else {}),
            "waterfall": [[lbl, int(c)] for lbl, c, _ in stats.waterfall()],
            "insights": insights,
            "maxAbsErr": float(stats.max_abs_err),
            "relErr": float(stats.rel_err),
            "macSkipped": int(stats.mac_skipped),
        },
    }


def export_html(
    frames: Sequence[Frame],
    stats: RunStats,
    path: str,
    *,
    stride: int = 1,
    title: Optional[str] = None,
    max_frames: int = 2400,
) -> str:
    """Write ``path`` as a standalone animated page.  Returns the path."""
    payload = build_payload(frames, stats, stride=stride, max_frames=max_frames)
    rows, cols = payload["rows"], payload["cols"]

    page_title = title or (
        f"Talos · {rows}×{cols} {stats.dataflow.upper()} {stats.fmt}"
    )
    doc = render_player(payload, page_title)

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return path


def render_player(payload: dict, page_title: str = "Talos") -> str:
    """Render the full HTML document for a payload dict."""
    doc = _TEMPLATE.replace("__TITLE__", html.escape(page_title))
    doc = doc.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    return doc


# ---------------------------------------------------------------------------
# Talos player — product-grade instrument surface.
#
# Design register: Apple clarity × NVIDIA luminosity. Deep void ground, soft
# glass panels, mint accent for life/activity, violet for loads, sky for drain.
# Self-contained: no webfonts, no CDN, no external anything.
# ---------------------------------------------------------------------------

_TEMPLATE = r"""<!doctype html>
<html lang="en" data-theme="dark"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="color-scheme" content="dark light">
<meta name="description" content="Talos — cycle-accurate systolic array visualization">
<title>__TITLE__</title>
<style>
:root, :root[data-theme="dark"]{
  --void:#05060a; --ground:#0a0c12; --elev:#10141c; --elev2:#161c28;
  --glass:rgba(16,20,28,.72); --glass-border:rgba(255,255,255,.06);
  --rule:rgba(255,255,255,.07); --rule2:rgba(255,255,255,.12);
  --ink:#f0f3f8; --muted:#8b95a8; --dim:#5a6578; --faint:#3a4456;
  --accent:#00e5a8; --accent-soft:rgba(0,229,168,.14);
  --accent-glow:rgba(0,229,168,.35); --accent-ink:#041510;
  --load:#b794f6; --compute:#00e5a8; --drain:#38bdf8;
  --west:#60a5fa; --north:#fbbf24; --mac:#00e5a8;
  --danger:#fb7185; --warn:#fbbf24; --ok:#00e5a8; --info:#38bdf8;
  --screen:#03040a; --shadow:0 24px 80px rgba(0,0,0,.55);
  --radius:16px; --radius-sm:10px; --radius-xs:6px;
  --ease:cubic-bezier(.22,1,.36,1); --spring:cubic-bezier(.34,1.4,.64,1);
  --font:-apple-system,BlinkMacSystemFont,"SF Pro Display","Segoe UI",system-ui,sans-serif;
  --mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace;
}
:root[data-theme="light"]{
  --void:#e8ecf2; --ground:#f4f6fa; --elev:#ffffff; --elev2:#f0f3f8;
  --glass:rgba(255,255,255,.78); --glass-border:rgba(15,20,30,.08);
  --rule:rgba(15,20,30,.08); --rule2:rgba(15,20,30,.14);
  --ink:#0c1220; --muted:#5b6678; --dim:#8a94a6; --faint:#b4bcc9;
  --accent:#00a67a; --accent-soft:rgba(0,166,122,.12);
  --accent-glow:rgba(0,166,122,.25); --accent-ink:#fff;
  --load:#7c3aed; --compute:#00a67a; --drain:#0284c7;
  --west:#2563eb; --north:#d97706; --mac:#00a67a;
  --danger:#e11d48; --warn:#d97706; --ok:#00a67a; --info:#0284c7;
  --screen:#e4e9f0; --shadow:0 20px 60px rgba(15,20,40,.1);
}
*{box-sizing:border-box;margin:0;padding:0}
html{color-scheme:dark light;height:100%}
body{
  min-height:100%; background:var(--void); color:var(--ink);
  font:14px/1.5 var(--font); font-variant-numeric:tabular-nums;
  -webkit-font-smoothing:antialiased; -moz-osx-font-smoothing:grayscale;
  overflow-x:hidden;
}
body::before{
  content:""; position:fixed; inset:0; pointer-events:none; z-index:0;
  background:
    radial-gradient(ellipse 80% 50% at 15% -10%, rgba(0,229,168,.09), transparent 55%),
    radial-gradient(ellipse 60% 40% at 90% 0%, rgba(56,189,248,.07), transparent 50%),
    radial-gradient(ellipse 50% 30% at 50% 100%, rgba(183,148,246,.05), transparent 45%);
}
:root[data-theme="light"] body::before{
  background:
    radial-gradient(ellipse 80% 50% at 15% -10%, rgba(0,166,122,.08), transparent 55%),
    radial-gradient(ellipse 60% 40% at 90% 0%, rgba(2,132,199,.06), transparent 50%);
}
#app{position:relative;z-index:1;min-height:100vh;display:flex;flex-direction:column}

/* ---- splash ---- */
#splash{
  position:fixed; inset:0; z-index:100; display:flex; align-items:center;
  justify-content:center; flex-direction:column; gap:18px;
  background:var(--void); transition:opacity .7s var(--ease), visibility .7s;
}
#splash.gone{opacity:0;visibility:hidden;pointer-events:none}
.splash-mark{
  width:64px;height:64px;border-radius:18px;position:relative;
  background:linear-gradient(145deg,var(--accent),#38bdf8 70%);
  box-shadow:0 0 0 1px rgba(255,255,255,.12), 0 12px 40px var(--accent-glow);
  animation:float 2.4s var(--ease) infinite alternate;
}
.splash-mark::after{
  content:""; position:absolute; inset:14px; border-radius:8px;
  border:2px solid rgba(0,0,0,.25);
  background:repeating-linear-gradient(90deg,transparent,transparent 6px,rgba(0,0,0,.12) 6px,rgba(0,0,0,.12) 7px),
             repeating-linear-gradient(0deg,transparent,transparent 6px,rgba(0,0,0,.12) 6px,rgba(0,0,0,.12) 7px);
}
.splash-name{
  font-size:28px; font-weight:650; letter-spacing:-.03em;
  background:linear-gradient(180deg,var(--ink),var(--muted));
  -webkit-background-clip:text; background-clip:text; color:transparent;
}
.splash-sub{color:var(--muted); font-size:13px; letter-spacing:.04em}
.splash-bar{
  width:120px;height:2px;background:var(--rule);border-radius:2px;overflow:hidden;margin-top:6px
}
.splash-bar i{
  display:block;height:100%;width:0;background:var(--accent);
  animation:loadbar 1.1s var(--ease) forwards;
}
@keyframes float{to{transform:translateY(-6px)}}
@keyframes loadbar{to{width:100%}}
@keyframes fadeUp{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
@keyframes pulseRing{0%{box-shadow:0 0 0 0 var(--accent-glow)}70%{box-shadow:0 0 0 10px transparent}100%{box-shadow:0 0 0 0 transparent}}
@keyframes countPop{from{transform:scale(.92);opacity:.4}to{transform:scale(1);opacity:1}}

/* ---- top bar ---- */
.topbar{
  display:flex; align-items:center; justify-content:space-between; gap:16px;
  padding:14px 22px; position:sticky; top:0; z-index:40;
  background:var(--glass); backdrop-filter:blur(20px) saturate(1.4);
  -webkit-backdrop-filter:blur(20px) saturate(1.4);
  border-bottom:1px solid var(--glass-border);
}
.brand{display:flex;align-items:center;gap:12px;min-width:0}
.logo{
  width:34px;height:34px;border-radius:10px;flex:none;
  background:linear-gradient(145deg,var(--accent),#38bdf8);
  box-shadow:0 0 0 1px rgba(255,255,255,.1), 0 4px 16px var(--accent-glow);
  position:relative;
}
.logo::after{
  content:""; position:absolute; inset:7px; border-radius:4px;
  border:1.5px solid rgba(0,0,0,.22);
  background:repeating-linear-gradient(90deg,transparent 0 3px,rgba(0,0,0,.1) 3px 4px),
             repeating-linear-gradient(0deg,transparent 0 3px,rgba(0,0,0,.1) 3px 4px);
}
.brand h1{font-size:15px;font-weight:650;letter-spacing:-.02em;line-height:1.15}
.brand .sub{font-size:11px;color:var(--muted);letter-spacing:.02em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:42vw}
.top-actions{display:flex;align-items:center;gap:8px;flex:none}

/* ---- buttons ---- */
.btn{
  appearance:none; border:1px solid var(--rule2); background:var(--elev2);
  color:var(--ink); font:inherit; font-size:12.5px; font-weight:550;
  padding:7px 14px; border-radius:999px; cursor:pointer;
  display:inline-flex; align-items:center; gap:7px;
  transition:transform .15s var(--ease), background .15s, border-color .15s, box-shadow .2s;
  letter-spacing:.01em;
}
.btn:hover{border-color:var(--accent); color:var(--accent); transform:translateY(-1px)}
.btn:active{transform:translateY(0) scale(.98)}
.btn:focus-visible{outline:2px solid var(--accent); outline-offset:2px}
.btn-primary{
  background:var(--accent); color:var(--accent-ink); border-color:transparent;
  box-shadow:0 4px 20px var(--accent-glow);
}
.btn-primary:hover{background:var(--ink); color:var(--void); border-color:transparent; box-shadow:0 6px 28px var(--accent-glow)}
.btn-ghost{background:transparent}
.btn-icon{width:36px;height:36px;padding:0;justify-content:center;border-radius:50%}
.btn svg{width:15px;height:15px;flex:none}
.btn-play{
  width:44px;height:44px;border-radius:50%; padding:0; justify-content:center;
  background:var(--accent); color:var(--accent-ink); border:none;
  box-shadow:0 4px 24px var(--accent-glow);
}
.btn-play:hover{transform:scale(1.06); color:var(--accent-ink); border:none}
.btn-play.playing{animation:pulseRing 2s infinite}

/* ---- hero metrics ---- */
.hero{
  display:grid; grid-template-columns:repeat(5,1fr); gap:10px;
  padding:18px 22px 8px;
  animation:fadeUp .6s var(--ease) both;
}
@media (max-width:900px){.hero{grid-template-columns:repeat(3,1fr)}}
@media (max-width:560px){.hero{grid-template-columns:repeat(2,1fr)}}
.metric{
  background:var(--elev); border:1px solid var(--glass-border);
  border-radius:var(--radius-sm); padding:14px 16px 12px;
  position:relative; overflow:hidden;
  transition:border-color .2s, transform .2s var(--ease), box-shadow .2s;
}
.metric:hover{border-color:var(--rule2); transform:translateY(-2px); box-shadow:var(--shadow)}
.metric::before{
  content:""; position:absolute; top:0; left:0; right:0; height:2px;
  background:linear-gradient(90deg,var(--accent),transparent);
  opacity:.7;
}
.metric .lab{
  font-size:10px; font-weight:600; letter-spacing:.12em; text-transform:uppercase;
  color:var(--muted); margin-bottom:6px;
}
.metric .val{
  font-size:22px; font-weight:650; letter-spacing:-.03em; line-height:1.1;
  font-feature-settings:"tnum";
}
.metric .val small{font-size:12px;font-weight:500;color:var(--muted);margin-left:3px;letter-spacing:0}
.metric .hint{font-size:11px;color:var(--dim);margin-top:4px}

/* ---- main layout ---- */
.stage{
  display:grid; grid-template-columns:minmax(0,1.35fr) minmax(300px,.85fr);
  gap:16px; padding:10px 22px 22px; flex:1; align-items:start;
  animation:fadeUp .7s .08s var(--ease) both;
}
@media (max-width:980px){.stage{grid-template-columns:1fr}}

.panel{
  background:var(--elev); border:1px solid var(--glass-border);
  border-radius:var(--radius); box-shadow:var(--shadow);
  overflow:hidden;
}
.panel-head{
  display:flex; align-items:center; justify-content:space-between; gap:12px;
  padding:14px 18px; border-bottom:1px solid var(--rule);
}
.panel-head h2{
  font-size:11px; font-weight:650; letter-spacing:.14em; text-transform:uppercase;
  color:var(--muted);
}
.panel-body{padding:16px 18px 18px}
.badge{
  font-size:10px; font-weight:650; letter-spacing:.08em; text-transform:uppercase;
  padding:4px 9px; border-radius:999px; background:var(--accent-soft); color:var(--accent);
}
.badge.load{background:rgba(183,148,246,.15);color:var(--load)}
.badge.compute{background:var(--accent-soft);color:var(--compute)}
.badge.drain{background:rgba(56,189,248,.15);color:var(--drain)}

/* ---- canvas viewport ---- */
.viewport{position:relative}
.canvas-wrap{
  position:relative; background:var(--screen); border-radius:var(--radius-sm);
  overflow:hidden; border:1px solid var(--rule);
}
.canvas-wrap::after{
  content:""; position:absolute; inset:0; pointer-events:none;
  background:radial-gradient(ellipse at center, transparent 40%, rgba(0,0,0,.35) 100%);
  mix-blend-mode:multiply;
}
:root[data-theme="light"] .canvas-wrap::after{mix-blend-mode:multiply;opacity:.4}
/* auto (not pixelated): PE value glyphs must stay sharp under HiDPI scale */
#grid{display:block;width:auto;max-width:100%;height:auto;
  image-rendering:auto;cursor:crosshair;margin:0 auto}
#tooltip{
  position:absolute; pointer-events:none; z-index:5;
  background:var(--elev2); border:1px solid var(--rule2); color:var(--ink);
  font:11px/1.4 var(--mono); padding:8px 10px; border-radius:8px;
  box-shadow:var(--shadow); opacity:0; transform:translateY(4px);
  transition:opacity .12s; max-width:200px;
}
#tooltip.show{opacity:1;transform:none}
#tooltip b{color:var(--accent);font-weight:650}

/* ---- transport ---- */
.transport{
  margin-top:14px; display:flex; flex-direction:column; gap:12px;
}
.strip-wrap{position:relative;border-radius:8px;overflow:hidden;border:1px solid var(--rule);cursor:pointer}
#tl{display:block;width:100%;height:28px;image-rendering:auto}
.playhead{
  position:absolute; top:0; bottom:0; width:2px; background:var(--ink);
  box-shadow:0 0 10px var(--accent-glow); pointer-events:none;
  transition:left .05s linear;
}
.playhead::before{
  content:""; position:absolute; top:-3px; left:-4px;
  border-left:5px solid transparent; border-right:5px solid transparent;
  border-top:6px solid var(--ink);
}
.controls{
  display:flex; align-items:center; gap:10px; flex-wrap:wrap;
}
.scrub{
  flex:1; min-width:120px; height:4px; -webkit-appearance:none; appearance:none;
  background:var(--rule2); border-radius:4px; outline:none; cursor:pointer;
}
.scrub::-webkit-slider-thumb{
  -webkit-appearance:none; width:14px; height:14px; border-radius:50%;
  background:var(--accent); box-shadow:0 0 0 3px var(--accent-soft), 0 2px 8px var(--accent-glow);
  cursor:grab; transition:transform .15s var(--spring);
}
.scrub::-webkit-slider-thumb:hover{transform:scale(1.2)}
.scrub::-moz-range-thumb{
  width:14px; height:14px; border:0; border-radius:50%;
  background:var(--accent); cursor:grab;
}
.state-line{
  font:12px/1.3 var(--mono); color:var(--muted); min-width:0;
  display:flex; flex-wrap:wrap; gap:6px 14px; align-items:center;
}
.state-line b{color:var(--ink);font-weight:600}
.speed-pills{display:flex;gap:4px;background:var(--elev2);padding:3px;border-radius:999px;border:1px solid var(--rule)}
.speed-pills button{
  appearance:none; border:0; background:transparent; color:var(--muted);
  font:11px/1 var(--mono); font-weight:600; padding:5px 9px; border-radius:999px;
  cursor:pointer; transition:all .15s;
}
.speed-pills button.on{background:var(--accent);color:var(--accent-ink)}
.legend{
  display:flex; flex-wrap:wrap; gap:14px; margin-top:4px;
  font-size:11px; color:var(--muted);
}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{width:8px;height:8px;border-radius:2px;flex:none}
.caption{
  margin-top:10px; font-size:12.5px; color:var(--muted); line-height:1.55;
  min-height:2.6em; max-width:68ch;
}

/* ---- util chart ---- */
#util{display:block;width:100%;height:110px;image-rendering:auto;border-radius:8px;background:var(--screen);border:1px solid var(--rule)}

/* ---- tabs ---- */
.tabs{display:flex;gap:4px;padding:0 4px;border-bottom:1px solid var(--rule);background:var(--elev)}
.tab{
  appearance:none; border:0; background:transparent; color:var(--muted);
  font:12px/1 var(--font); font-weight:600; letter-spacing:.04em;
  padding:12px 14px; cursor:pointer; position:relative; transition:color .15s;
}
.tab:hover{color:var(--ink)}
.tab.on{color:var(--accent)}
.tab.on::after{
  content:""; position:absolute; left:12px; right:12px; bottom:0; height:2px;
  background:var(--accent); border-radius:2px 2px 0 0;
  box-shadow:0 0 12px var(--accent-glow);
}
.tab-panel{display:none;padding:16px 18px 18px}
.tab-panel.on{display:block;animation:fadeUp .35s var(--ease)}

/* ---- waterfall / energy ---- */
.wf-row{display:flex;align-items:center;gap:10px;margin:7px 0;font-size:12px}
.wf-lab{width:118px;color:var(--muted);flex:none;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.wf-track{flex:1;height:8px;background:var(--rule);border-radius:4px;overflow:hidden}
.wf-fill{height:100%;border-radius:4px;display:block;transition:width .6s var(--ease)}
.wf-val{width:58px;text-align:right;flex:none;font:12px var(--mono);font-weight:600}
.wf-total{border-top:1px solid var(--rule);padding-top:8px;margin-top:6px}
.wf-total .wf-lab,.wf-total .wf-val{color:var(--ink)}

.ebar{display:flex;height:22px;border-radius:8px;overflow:hidden;border:1px solid var(--rule);margin-bottom:12px}
.ebar span{min-width:0;transition:width .6s var(--ease)}
.elist{display:flex;flex-direction:column;gap:6px;font-size:12px}
.elist div{display:flex;align-items:center;gap:8px}
.elist .pct{margin-left:auto;font:12px var(--mono);font-weight:600}

table.metrics{width:100%;border-collapse:collapse;font-size:12.5px}
table.metrics td{padding:8px 0;border-bottom:1px solid var(--rule)}
table.metrics tr:last-child td{border-bottom:0}
table.metrics td:first-child{color:var(--muted)}
table.metrics td:last-child{text-align:right;font-weight:600;font-family:var(--mono);font-size:12px}

/* ---- insights ---- */
.insight{
  border:1px solid var(--rule); border-radius:var(--radius-sm);
  padding:12px 14px; margin-bottom:10px;
  background:linear-gradient(135deg,var(--elev2),var(--elev));
  transition:border-color .2s, transform .2s var(--ease);
}
.insight:hover{border-color:var(--rule2);transform:translateX(2px)}
.insight .sev{
  font-size:10px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;
  margin-bottom:4px;
}
.insight .sev.critical{color:var(--danger)}
.insight .sev.warning{color:var(--warn)}
.insight .sev.info{color:var(--info)}
.insight .sev.good{color:var(--ok)}
.insight h3{font-size:13px;font-weight:650;letter-spacing:-.01em;margin-bottom:4px}
.insight p{font-size:12px;color:var(--muted);line-height:1.5}
.insight .fix{
  margin-top:8px; padding:8px 10px; border-radius:8px;
  background:var(--accent-soft); color:var(--accent); font-size:11.5px; line-height:1.45;
}
.insight .fix strong{font-weight:700}

/* ---- ring gauge ---- */
.gauge-row{display:flex;gap:18px;align-items:center;margin-bottom:16px}
.gauge{position:relative;width:88px;height:88px;flex:none}
.gauge svg{transform:rotate(-90deg)}
.gauge circle{fill:none;stroke-width:7;stroke-linecap:round}
.gauge .bg{stroke:var(--rule)}
.gauge .fg{stroke:var(--accent);stroke-dasharray:239;stroke-dashoffset:239;
  transition:stroke-dashoffset 1s var(--ease); filter:drop-shadow(0 0 6px var(--accent-glow))}
.gauge .num{
  position:absolute; inset:0; display:flex; flex-direction:column;
  align-items:center; justify-content:center; text-align:center;
}
.gauge .num b{font-size:18px;font-weight:700;letter-spacing:-.03em}
.gauge .num span{font-size:9px;color:var(--muted);letter-spacing:.08em;text-transform:uppercase;font-weight:600}
.gauge-meta{flex:1;min-width:0}
.gauge-meta .row{display:flex;justify-content:space-between;font-size:12px;padding:5px 0;border-bottom:1px solid var(--rule)}
.gauge-meta .row:last-child{border:0}
.gauge-meta .k{color:var(--muted)}
.gauge-meta .v{font-weight:600;font-family:var(--mono);font-size:11.5px}

/* ---- modal / help ---- */
.modal-bg{
  position:fixed; inset:0; z-index:80; background:rgba(0,0,0,.55);
  backdrop-filter:blur(8px); display:none; align-items:center; justify-content:center;
  padding:24px;
}
.modal-bg.open{display:flex;animation:fadeUp .25s var(--ease)}
.modal{
  background:var(--elev); border:1px solid var(--glass-border); border-radius:20px;
  max-width:440px; width:100%; padding:28px; box-shadow:var(--shadow);
}
.modal h2{font-size:18px;font-weight:650;letter-spacing:-.02em;margin-bottom:6px}
.modal p.lead{color:var(--muted);font-size:13px;margin-bottom:18px}
.kbd-grid{display:grid;grid-template-columns:auto 1fr;gap:8px 14px;font-size:13px}
.kbd-grid kbd{
  font:11px var(--mono); font-weight:600; padding:3px 8px;
  border:1px solid var(--rule2); border-radius:6px; background:var(--elev2);
  color:var(--ink); min-width:28px; text-align:center;
}
.kbd-grid span{color:var(--muted);align-self:center}
.modal .close-row{margin-top:22px;display:flex;justify-content:flex-end}

/* ---- footer ---- */
footer{
  padding:14px 22px 22px; color:var(--dim); font-size:11.5px;
  display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap;
  border-top:1px solid var(--rule); margin-top:auto;
}
footer a{color:var(--muted);text-decoration:none}
footer a:hover{color:var(--accent)}
.dot{width:6px;height:6px;border-radius:50%;background:var(--accent);display:inline-block;margin-right:6px;box-shadow:0 0 8px var(--accent-glow)}

@media (prefers-reduced-motion:reduce){
  *,*::before,*::after{animation-duration:.01ms!important;transition-duration:.01ms!important}
}
</style></head><body>
<div id="splash">
  <div class="splash-mark"></div>
  <div class="splash-name">Talos</div>
  <div class="splash-sub">A bronze mind for silicon · cycle-accurate array studio</div>
  <div class="splash-bar"><i></i></div>
</div>

<div id="app">
  <header class="topbar">
    <div class="brand">
      <div class="logo" aria-hidden="true"></div>
      <div>
        <h1>Talos</h1>
        <div class="sub" id="spec"></div>
      </div>
    </div>
    <div class="top-actions">
      <button class="btn btn-ghost" id="btnTeach" title="Teach mode">Teach</button>
      <button class="btn btn-ghost btn-icon" id="btnTheme" title="Toggle theme" aria-label="Toggle theme">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>
      </button>
      <button class="btn btn-ghost" id="btnHelp" title="Keyboard shortcuts">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:14px;height:14px"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
        Keys
      </button>
    </div>
  </header>
  <div id="teachBanner" style="display:none;padding:10px 22px;background:var(--accent-soft);border-bottom:1px solid var(--rule);font-size:12.5px;color:var(--ink);line-height:1.45"></div>

  <section class="hero" id="hero"></section>

  <div class="stage">
    <section class="panel viewport">
      <div class="panel-head">
        <h2>Processing element mesh</h2>
        <span class="badge" id="phaseBadge">compute</span>
      </div>
      <div class="panel-body">
        <div class="canvas-wrap">
          <canvas id="grid"></canvas>
          <div id="tooltip"></div>
        </div>
        <div class="transport">
          <div class="strip-wrap" id="strip">
            <canvas id="tl"></canvas>
            <div class="playhead" id="head"></div>
          </div>
          <div class="controls">
            <button class="btn-play" id="play" aria-label="Play/Pause" title="Space">
              <svg id="iconPlay" viewBox="0 0 24 24" width="18" height="18" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>
              <svg id="iconPause" viewBox="0 0 24 24" width="18" height="18" fill="currentColor" style="display:none"><path d="M6 5h4v14H6zm8 0h4v14h-4z"/></svg>
            </button>
            <button class="btn btn-ghost btn-icon" id="stepBack" title="Previous cycle">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="15 18 9 12 15 6"/></svg>
            </button>
            <button class="btn btn-ghost btn-icon" id="step" title="Next cycle">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="9 18 15 12 9 6"/></svg>
            </button>
            <input type="range" class="scrub" id="scrub" min="0" value="0" aria-label="Scrub cycle">
            <button class="btn btn-ghost btn-icon" id="reset" title="Restart (0)">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>
            </button>
            <div class="speed-pills" id="speeds" role="group" aria-label="Playback speed">
              <button data-s="0.5">0.5×</button>
              <button data-s="1" class="on">1×</button>
              <button data-s="2">2×</button>
              <button data-s="4">4×</button>
              <button data-s="8">8×</button>
            </div>
          </div>
          <div class="state-line" id="state"></div>
          <div class="legend">
            <span><i class="sw" style="background:var(--load)"></i>weight load</span>
            <span><i class="sw" style="background:var(--compute)"></i>compute</span>
            <span><i class="sw" style="background:var(--drain)"></i>psum drain</span>
            <span><i class="sw" style="background:var(--west)"></i>west operand</span>
            <span><i class="sw" style="background:var(--north)"></i>north operand</span>
            <span><i class="sw" style="background:var(--mac);box-shadow:0 0 6px var(--accent-glow)"></i>MAC active</span>
          </div>
          <p class="caption" id="caption"></p>
        </div>
      </div>
    </section>

    <aside class="panel">
      <div class="tabs" role="tablist">
        <button class="tab on" data-tab="overview" role="tab">Overview</button>
        <button class="tab" data-tab="efficiency" role="tab">Efficiency</button>
        <button class="tab" data-tab="energy" role="tab">Energy</button>
        <button class="tab" data-tab="insights" role="tab">Insights</button>
        <button class="tab" data-tab="pe" role="tab">PE</button>
      </div>
      <div class="tab-panel on" id="tab-overview">
        <div class="gauge-row">
          <div class="gauge">
            <svg width="88" height="88" viewBox="0 0 88 88">
              <circle class="bg" cx="44" cy="44" r="38"/>
              <circle class="fg" id="utilRing" cx="44" cy="44" r="38"/>
            </svg>
            <div class="num"><b id="utilNum">0</b><span>util</span></div>
          </div>
          <div class="gauge-meta" id="overviewMeta"></div>
        </div>
        <h2 style="font-size:10px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:650;margin:4px 0 10px">Utilization timeline</h2>
        <canvas id="util"></canvas>
        <table class="metrics" id="metrics" style="margin-top:14px"></table>
      </div>
      <div class="tab-panel" id="tab-efficiency">
        <h2 style="font-size:10px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:650;margin-bottom:10px">Where the cycles went</h2>
        <div id="wf"></div>
      </div>
      <div class="tab-panel" id="tab-energy">
        <div class="ebar" id="ebar"></div>
        <div class="elist" id="elist"></div>
        <table class="metrics" id="energyMeta" style="margin-top:14px"></table>
      </div>
      <div class="tab-panel" id="tab-insights">
        <div id="insights"></div>
      </div>
      <div class="tab-panel" id="tab-pe">
        <h2 style="font-size:10px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:650;margin-bottom:8px">PE inspector</h2>
        <p id="pePick" style="font-size:12px;color:var(--muted);margin-bottom:10px">Click a cell in the mesh to pin a PE and view its waveform.</p>
        <canvas id="peWave" style="width:100%;height:140px;display:block;background:var(--screen);border:1px solid var(--rule);border-radius:8px"></canvas>
        <table class="metrics" id="peMeta" style="margin-top:12px"></table>
      </div>
    </aside>
  </div>

  <footer>
    <div><span class="dot"></span><span id="footLeft"></span></div>
    <div id="footRight">Talos · every value from a real PE mesh, one clock at a time</div>
  </footer>
</div>

<div class="modal-bg" id="helpModal" role="dialog" aria-modal="true" aria-labelledby="helpTitle">
  <div class="modal">
    <h2 id="helpTitle">Keyboard shortcuts</h2>
    <p class="lead">Navigate the mesh the way you would a waveform viewer.</p>
    <div class="kbd-grid">
      <kbd>Space</kbd><span>Play / pause</span>
      <kbd>→</kbd><span>Step forward one cycle</span>
      <kbd>←</kbd><span>Step back one cycle</span>
      <kbd>↑</kbd><span>Double playback speed</span>
      <kbd>↓</kbd><span>Halve playback speed</span>
      <kbd>0</kbd><span>Restart from cycle 0</span>
      <kbd>?</kbd><span>Show this help</span>
      <kbd>T</kbd><span>Toggle light / dark theme</span>
    </div>
    <div class="close-row"><button class="btn btn-primary" id="helpClose">Got it</button></div>
  </div>
</div>

<script>
const D = __DATA__;
const M = D.meta, R = D.rows, C = D.cols, N = D.cycles.length, RC = R * C;
const b64 = s => { const bin = atob(s), a = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i); return a; };
const heat = b64(D.heat), active = b64(D.active);
const aIn = b64(D.aIn), bIn = b64(D.bIn);
const west = b64(D.west), north = b64(D.north);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const nf = n => n.toLocaleString();
const clamp = (v,a,b) => Math.max(a, Math.min(b, v));

/* magma heat ramp — data, not chrome */
const STOPS = [[0,[8,6,20]],[.2,[48,12,80]],[.4,[120,28,100]],
  [.58,[190,50,80]],[.75,[240,110,45]],[.9,[252,190,70]],[1,[254,252,200]]];
function ramp(t){
  t = clamp(t,0,1);
  for (let i = 0; i < STOPS.length - 1; i++){
    const [t0,c0] = STOPS[i], [t1,c1] = STOPS[i+1];
    if (t <= t1){ const f = (t - t0) / Math.max(t1 - t0, 1e-9);
      return [0,1,2].map(k => Math.round(c0[k] + (c1[k] - c0[k]) * f)); }
  }
  return STOPS[STOPS.length-1][1];
}
const phaseColour = p => css('--' + (p === 'compute' ? 'compute' : p)) || '#888';
const CAPTIONS = {
  load: 'Cell colour is the magnitude of the resident weight — the stationary operand shifting in from the north edge, one row per cycle. This is the tax you pay so compute can reuse data for free.',
  compute_os: 'Cell colour is the accumulator filling in place. Output-stationary keeps the partial sum inside each PE — you are watching each answer assemble where it lives.',
  compute_stream: 'Cell colour is the partial sum in transit, sweeping south toward the drain. Streaming dataflows hold nothing; the wavefront is the work.',
  drain: 'Partial sums are shifting out the south edge. Explicit drain costs R cycles per tile — the price of reading results without dual-ported register files.',
};

/* ---- canvas setup (HiDPI-sharp PE labels) ---- */
const grid = document.getElementById('grid');
const gx = grid.getContext('2d', { alpha: false, desynchronized: true });
const PAD = 28;
let CELL = 40, cssW = 0, cssH = 0, dpr = 1;

/** Match backing store to device pixels so text is not CSS-upscaled mush. */
function layoutGrid(){
  const wrap = grid.parentElement;
  const maxW = Math.max(wrap ? wrap.clientWidth : 0, 280);
  dpr = Math.min(window.devicePixelRatio || 1, 3);
  /* Prefer roomy cells when values are present so glyphs have ink to work with */
  const minCell = D.values ? 36 : 24;
  const maxCell = D.values ? 80 : 64;
  CELL = Math.max(minCell, Math.min(maxCell,
    Math.floor((maxW - PAD) / Math.max(C, 1))));
  cssW = C * CELL + PAD;
  cssH = R * CELL + PAD;
  grid.style.width = cssW + 'px';
  grid.style.height = cssH + 'px';
  grid.width = Math.round(cssW * dpr);
  grid.height = Math.round(cssH * dpr);
  gx.setTransform(dpr, 0, 0, dpr, 0, 0);
  gx.imageSmoothingEnabled = true;
  if ('imageSmoothingQuality' in gx) gx.imageSmoothingQuality = 'high';
}

function fmtPE(v){
  const a = Math.abs(v);
  if (a >= 1e4 || (a > 0 && a < 0.01)) return v.toExponential(1);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

let trail = new Float32Array(RC);
let idx = 0, playing = true, speed = 1, lastDrawn = -1;
let hoverPE = null, pinnedPE = null, teach = false;

function draw(i){
  const base = i * RC;
  if (i === lastDrawn + 1){ for (let p = 0; p < RC; p++) trail[p] *= 0.58; }
  else if (i !== lastDrawn){ trail.fill(0); }
  for (let p = 0; p < RC; p++) if (active[base + p]) trail[p] = 1;
  lastDrawn = i;

  const macCol = css('--mac'), westCol = css('--west'), northCol = css('--north');
  const screen = css('--screen');
  gx.fillStyle = screen; gx.fillRect(0, 0, cssW, cssH);

  /* subtle grid lattice */
  gx.strokeStyle = 'rgba(255,255,255,0.03)'; gx.lineWidth = 1;
  for (let r = 0; r <= R; r++){
    gx.beginPath(); gx.moveTo(PAD, PAD + r * CELL); gx.lineTo(PAD + C * CELL, PAD + r * CELL); gx.stroke();
  }
  for (let c = 0; c <= C; c++){
    gx.beginPath(); gx.moveTo(PAD + c * CELL, PAD); gx.lineTo(PAD + c * CELL, PAD + R * CELL); gx.stroke();
  }

  const showVals = !!(D.values && CELL >= 32);
  const fontPx = Math.max(11, Math.min(15, Math.round(CELL * 0.26)));
  /* System mono stack — never use a CSS var token as a font family name */
  const valFont = '600 ' + fontPx + 'px ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace';

  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++){
    const p = r * C + c, x = PAD + c * CELL, y = PAD + r * CELL;
    const gap = Math.max(2, Math.floor(CELL * 0.07));
    const s = CELL - gap;
    const [rr,gg,bb] = ramp(heat[base + p] / 255);
    const isAct = active[base + p];

    /* soft glow under active cells */
    if (isAct || trail[p] > 0.15){
      gx.fillStyle = `rgba(${rr},${gg},${bb},${0.12 + 0.2 * trail[p]})`;
      gx.beginPath();
      gx.roundRect ? gx.roundRect(x - 2, y - 2, s + 4, s + 4, 4) : gx.rect(x-2,y-2,s+4,s+4);
      gx.fill();
    }

    gx.fillStyle = `rgb(${rr},${gg},${bb})`;
    if (gx.roundRect){ gx.beginPath(); gx.roundRect(x, y, s, s, Math.min(5, CELL*0.12)); gx.fill(); }
    else gx.fillRect(x, y, s, s);

    if (trail[p] > 0.02){
      gx.globalAlpha = 0.35 * trail[p];
      gx.fillStyle = macCol;
      if (gx.roundRect){ gx.beginPath(); gx.roundRect(x, y, s, s, Math.min(5, CELL*0.12)); gx.fill(); }
      else gx.fillRect(x, y, s, s);
      gx.globalAlpha = 1;
    }
    if (isAct){
      gx.strokeStyle = macCol; gx.lineWidth = 2;
      if (gx.roundRect){ gx.beginPath(); gx.roundRect(x + 1, y + 1, s - 2, s - 2, Math.min(4, CELL*0.1)); gx.stroke(); }
      else gx.strokeRect(x + 1, y + 1, s - 2, s - 2);
    }
    if (hoverPE && hoverPE.r === r && hoverPE.c === c){
      gx.strokeStyle = css('--ink'); gx.lineWidth = 1.5;
      gx.strokeRect(x - 1, y - 1, s + 2, s + 2);
    }
    if (aIn[base + p]){
      gx.fillStyle = westCol;
      gx.beginPath();
      gx.moveTo(x + 2, y + s/2 - 4); gx.lineTo(x + 8, y + s/2); gx.lineTo(x + 2, y + s/2 + 4);
      gx.closePath(); gx.fill();
    }
    if (bIn[base + p]){
      gx.fillStyle = northCol;
      gx.beginPath();
      gx.moveTo(x + s/2 - 4, y + 2); gx.lineTo(x + s/2, y + 8); gx.lineTo(x + s/2 + 4, y + 2);
      gx.closePath(); gx.fill();
    }
    if (showVals){
      const v = D.values[i][p];
      if (Math.abs(v) > 1e-9){
        const label = fmtPE(v);
        const cx = x + s / 2, cy = y + s / 2;
        gx.font = valFont;
        gx.textAlign = 'center';
        gx.textBaseline = 'middle';
        /* hairline shadow for contrast on both light and dark heat cells */
        gx.lineWidth = Math.max(2.5, fontPx * 0.22);
        gx.strokeStyle = heat[base + p] > 140
          ? 'rgba(252,253,255,0.55)' : 'rgba(5,8,14,0.55)';
        gx.lineJoin = 'round';
        gx.strokeText(label, cx, cy);
        gx.fillStyle = heat[base + p] > 140 ? '#0a0c12' : '#f4f7fc';
        gx.fillText(label, cx, cy);
      }
    }
  }
  /* injection rails */
  for (let r = 0; r < R; r++) if (west[i * R + r]){
    gx.fillStyle = westCol;
    gx.shadowColor = westCol; gx.shadowBlur = 8;
    gx.fillRect(4, PAD + r * CELL + 4, 14, CELL - 10);
    gx.shadowBlur = 0;
  }
  for (let c = 0; c < C; c++) if (north[i * C + c]){
    gx.fillStyle = northCol;
    gx.shadowColor = northCol; gx.shadowBlur = 8;
    gx.fillRect(PAD + c * CELL + 4, 4, CELL - 10, 14);
    gx.shadowBlur = 0;
  }

  const ph = D.phases[i];
  const badge = document.getElementById('phaseBadge');
  badge.textContent = ph;
  badge.className = 'badge ' + ph;

  document.getElementById('state').innerHTML =
    `<span>cycle <b>${nf(D.cycles[i])}</b> <span style="color:var(--dim)">/</span> ${nf(M.totalCycles)}</span>` +
    `<span>tile <b>${D.tiles[i]}</b></span>` +
    `<span>frame <b>${i + 1}</b>/${N}</span>` +
    `<span>${speed}×</span>`;
  document.getElementById('head').style.left = (100 * i / Math.max(N - 1, 1)) + '%';
  document.getElementById('scrub').value = i;

  let cap = CAPTIONS[ph] || CAPTIONS.compute_stream;
  if (ph === 'compute')
    cap = M.dataflow === 'os' ? CAPTIONS.compute_os : CAPTIONS.compute_stream;
  document.getElementById('caption').textContent = cap;
  if (teach){
    const tb = document.getElementById('teachBanner');
    const tips = {
      load: 'TEACH · Weight load: stationary operands march down from the north. No MACs yet — this is pure tax so later cycles can reuse for free.',
      compute: 'TEACH · Compute: west×north meet inside each PE after skew delay t+i+j. Green outline = MAC this cycle. Bubbles (idle cells) are honest idle time.',
      drain: 'TEACH · Drain: results shift out the south edge (R cycles). Explicit drain is the price of reading without dual-ported accumulators.',
    };
    tb.textContent = tips[ph] || tips.compute;
  }
  drawUtil(i);
  if (pinnedPE) drawPEWave(pinnedPE.r, pinnedPE.c, i);
  updateIcons();
}

function drawPEWave(r, c, cur){
  const cv = document.getElementById('peWave');
  if (!cv) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const Wcss = Math.max(cv.clientWidth, 200), Hcss = 140;
  cv.width = Math.round(Wcss * dpr); cv.height = Math.round(Hcss * dpr);
  cv.style.height = Hcss + 'px';
  const cx = cv.getContext('2d');
  cx.setTransform(dpr, 0, 0, dpr, 0, 0);
  cx.fillStyle = css('--screen'); cx.fillRect(0, 0, Wcss, Hcss);
  const p = r * C + c;
  const act = new Float32Array(N), ain = new Float32Array(N);
  for (let i = 0; i < N; i++){
    act[i] = active[i * RC + p];
    ain[i] = aIn[i * RC + p];
  }
  const drawLine = (arr, colour, y0, y1) => {
    cx.beginPath();
    for (let x = 0; x < Wcss; x++){
      const i = Math.floor(x / Math.max(Wcss - 1, 1) * (N - 1));
      const y = y1 - arr[i] * (y1 - y0);
      x ? cx.lineTo(x, y) : cx.moveTo(x, y);
    }
    cx.strokeStyle = colour; cx.lineWidth = 1.5; cx.stroke();
  };
  drawLine(act, css('--compute'), 10, Hcss * 0.45);
  drawLine(ain, css('--west'), Hcss * 0.55, Hcss - 10);
  const px = cur / Math.max(N - 1, 1) * Wcss;
  cx.strokeStyle = css('--accent'); cx.beginPath();
  cx.moveTo(px, 0); cx.lineTo(px, Hcss); cx.stroke();
  cx.fillStyle = css('--muted'); cx.font = '10px ui-monospace,monospace';
  cx.fillText('MAC enable', 8, 12);
  cx.fillText('A valid (west)', 8, Hcss * 0.55 + 10);
  document.getElementById('pePick').innerHTML =
    `Pinned <b style="color:var(--accent)">PE(${r},${c})</b> · green = MAC, blue = west operand present`;
  const macs = act.reduce((s, v) => s + v, 0);
  document.getElementById('peMeta').innerHTML = [
    ['PE', `(${r}, ${c})`],
    ['MAC cycles (recorded)', macs],
    ['Current phase', D.phases[cur]],
    ['Current cycle', nf(D.cycles[cur])],
  ].map(([k,v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('');
}

/* ---- PE tooltip ---- */
const tip = document.getElementById('tooltip');
grid.addEventListener('mousemove', e => {
  const rect = grid.getBoundingClientRect();
  /* Map through CSS box → logical canvas coords (not raw buffer pixels) */
  const mx = (e.clientX - rect.left) * (cssW / Math.max(rect.width, 1)) - PAD;
  const my = (e.clientY - rect.top) * (cssH / Math.max(rect.height, 1)) - PAD;
  const c = Math.floor(mx / CELL), r = Math.floor(my / CELL);
  if (r < 0 || c < 0 || r >= R || c >= C){
    hoverPE = null; tip.classList.remove('show'); draw(idx); return;
  }
  const changed = !hoverPE || hoverPE.r !== r || hoverPE.c !== c;
  hoverPE = {r, c};
  const p = r * C + c, base = idx * RC;
  const val = D.values ? fmtPE(D.values[idx][p]) : (heat[base + p] / 255).toFixed(2);
  const act = active[base + p] ? 'MAC' : 'idle';
  tip.innerHTML = `<b>PE(${r},${c})</b><br>value ${val}<br>state <b>${act}</b>` +
    (aIn[base+p] ? '<br>← A in' : '') + (bIn[base+p] ? '<br>↓ B in' : '') +
    '<br><span style="color:var(--dim)">click to pin</span>';
  tip.style.left = (e.clientX - rect.left + 14) + 'px';
  tip.style.top = (e.clientY - rect.top + 14) + 'px';
  tip.classList.add('show');
  if (changed) draw(idx);
});
grid.addEventListener('mouseleave', () => {
  hoverPE = null; tip.classList.remove('show'); draw(idx);
});
grid.addEventListener('click', e => {
  const rect = grid.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * (cssW / Math.max(rect.width, 1)) - PAD;
  const my = (e.clientY - rect.top) * (cssH / Math.max(rect.height, 1)) - PAD;
  const c = Math.floor(mx / CELL), r = Math.floor(my / CELL);
  if (r < 0 || c < 0 || r >= R || c >= C) return;
  pinnedPE = {r, c};
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('on'));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('on'));
  const tab = document.querySelector('.tab[data-tab="pe"]');
  if (tab) tab.classList.add('on');
  document.getElementById('tab-pe').classList.add('on');
  drawPEWave(r, c, idx);
});

/* ---- phase strip ---- */
const tl = document.getElementById('tl'), tx = tl.getContext('2d');
function drawTL(){
  tl.width = Math.max(tl.clientWidth, 1); tl.height = 28;
  for (let x = 0; x < tl.width; x++){
    const i = Math.floor(x / Math.max(tl.width - 1, 1) * (N - 1));
    tx.fillStyle = phaseColour(D.phases[i]);
    tx.fillRect(x, 0, 1, 28);
  }
  /* subtle vignette */
  const g = tx.createLinearGradient(0, 0, 0, 28);
  g.addColorStop(0, 'rgba(0,0,0,.15)'); g.addColorStop(.5, 'transparent'); g.addColorStop(1, 'rgba(0,0,0,.2)');
  tx.fillStyle = g; tx.fillRect(0, 0, tl.width, 28);
}
document.getElementById('strip').addEventListener('click', e => {
  const rect = e.currentTarget.getBoundingClientRect();
  const t = (e.clientX - rect.left) / rect.width;
  idx = clamp(Math.round(t * (N - 1)), 0, N - 1);
  playing = false; draw(idx);
});

/* ---- utilization ---- */
const util = document.getElementById('util'), ux = util.getContext('2d');
const actPer = new Float32Array(N);
for (let i = 0; i < N; i++){
  let s = 0; const b = i * RC;
  for (let p = 0; p < RC; p++) s += active[b + p];
  actPer[i] = s / RC;
}
const meanUtil = actPer.reduce((a, b) => a + b, 0) / Math.max(N, 1);

function drawUtil(cur){
  util.width = Math.max(util.clientWidth, 1); util.height = 110;
  const W = util.width, H = util.height;
  ux.fillStyle = css('--screen'); ux.fillRect(0, 0, W, H);
  ux.globalAlpha = 0.14;
  for (let x = 0; x < W; x++){
    const i = Math.floor(x / Math.max(W - 1, 1) * (N - 1));
    ux.fillStyle = phaseColour(D.phases[i]); ux.fillRect(x, 0, 1, H);
  }
  ux.globalAlpha = 1;
  ux.strokeStyle = css('--rule'); ux.lineWidth = 1;
  for (let q = 1; q < 4; q++){
    ux.beginPath(); ux.moveTo(0, H * q / 4); ux.lineTo(W, H * q / 4); ux.stroke();
  }
  const line = css('--compute');
  /* fill */
  ux.beginPath(); ux.moveTo(0, H);
  for (let x = 0; x < W; x++){
    const i = Math.floor(x / Math.max(W - 1, 1) * (N - 1));
    ux.lineTo(x, H - actPer[i] * H * 0.92);
  }
  ux.lineTo(W, H); ux.closePath();
  const grad = ux.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, line); grad.addColorStop(1, 'transparent');
  ux.globalAlpha = 0.25; ux.fillStyle = grad; ux.fill(); ux.globalAlpha = 1;
  /* stroke */
  ux.beginPath();
  for (let x = 0; x < W; x++){
    const i = Math.floor(x / Math.max(W - 1, 1) * (N - 1));
    const y = H - actPer[i] * H * 0.92;
    x ? ux.lineTo(x, y) : ux.moveTo(x, y);
  }
  ux.strokeStyle = line; ux.lineWidth = 1.8; ux.lineJoin = 'round'; ux.stroke();
  /* mean */
  ux.strokeStyle = css('--accent'); ux.setLineDash([4, 4]); ux.lineWidth = 1;
  ux.beginPath(); ux.moveTo(0, H - meanUtil * H * 0.92);
  ux.lineTo(W, H - meanUtil * H * 0.92); ux.stroke(); ux.setLineDash([]);
  const px = cur / Math.max(N - 1, 1) * W;
  ux.strokeStyle = css('--ink'); ux.lineWidth = 1.5; ux.globalAlpha = 0.7;
  ux.beginPath(); ux.moveTo(px, 0); ux.lineTo(px, H); ux.stroke();
  ux.globalAlpha = 1;
  ux.fillStyle = css('--muted'); ux.font = '600 10px ' + (css('--mono').split(',')[0] || 'monospace');
  ux.fillText('mean ' + (meanUtil * 100).toFixed(1) + '%', 8, 14);
}

/* ---- static UI ---- */
const EPAL = ['--drain','--north','--west','--compute','--load','--accent','--dim','--warn'];
const WPAL = ['--compute','--west','--load','--drain','--north','--accent','--warn'];

function animateCount(el, target, decimals, suffix){
  const start = performance.now(), dur = 900;
  const from = 0;
  function tick(now){
    const t = clamp((now - start) / dur, 0, 1);
    const e = 1 - Math.pow(1 - t, 3);
    const v = from + (target - from) * e;
    el.innerHTML = (decimals ? v.toFixed(decimals) : nf(Math.round(v))) +
      (suffix ? ' <small>' + suffix + '</small>' : '');
    if (t < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

(function initUI(){
  /* hero metrics */
  const heroes = [
    ['Cycles', M.totalCycles, 0, '', M.isMemoryBound ? 'memory-bound' : 'compute-bound'],
    ['Utilization', M.utilization, 1, '%', M.mfu.toFixed(1) + '% MFU'],
    ['Efficiency', M.topsPerW, 3, 'TOPS/W', 'peak ' + M.peakTopsPerW.toFixed(2)],
    ['Energy', M.energyUj, 3, 'µJ', M.energyPerMacPj.toFixed(2) + ' pJ/MAC'],
    ['Area', M.areaMm2, 3, 'mm²', R + '×' + C + ' mesh'],
  ];
  document.getElementById('hero').innerHTML = heroes.map(([lab, , , , hint], i) =>
    `<div class="metric"><div class="lab">${lab}</div><div class="val" id="h${i}">—</div><div class="hint">${hint}</div></div>`
  ).join('');
  setTimeout(() => {
    heroes.forEach(([,,dec,suf], i) => {
      const el = document.getElementById('h' + i);
      animateCount(el, heroes[i][1], dec, suf);
    });
  }, 400);

  /* util ring */
  const circ = 2 * Math.PI * 38;
  const ring = document.getElementById('utilRing');
  ring.style.strokeDasharray = circ;
  ring.style.strokeDashoffset = circ;
  setTimeout(() => {
    ring.style.strokeDashoffset = circ * (1 - M.utilization / 100);
    document.getElementById('utilNum').textContent = M.utilization.toFixed(0) + '%';
  }, 500);

  document.getElementById('overviewMeta').innerHTML = [
    ['Achieved', M.achievedTops.toFixed(4) + ' TOPS'],
    ['Peak', M.peakTops.toFixed(4) + ' TOPS'],
    ['MAC / cycle', M.macsPerCycle.toFixed(2)],
    ['Bound by', M.isMemoryBound ? 'memory' : 'compute'],
  ].map(([k,v]) => `<div class="row"><span class="k">${k}</span><span class="v">${v}</span></div>`).join('');

  /* energy */
  const parts = Object.entries(M.energyParts).sort((a,b) => b[1] - a[1]);
  const tot = parts.reduce((s, [,v]) => s + v, 0) || 1;
  document.getElementById('ebar').innerHTML = parts.map(([k,v], i) =>
    `<span style="width:${100 * v / tot}%;background:var(${EPAL[i % EPAL.length]})" title="${k}: ${v.toFixed(5)} µJ"></span>`
  ).join('');
  document.getElementById('elist').innerHTML = parts.map(([k,v], i) =>
    `<div><i class="sw" style="background:var(${EPAL[i % EPAL.length]})"></i>
     <span style="color:var(--muted)">${k}</span>
     <span class="pct">${(100 * v / tot).toFixed(1)}%</span></div>`
  ).join('') || '<div style="color:var(--dim)">No energy model data</div>';

  document.getElementById('energyMeta').innerHTML = [
    ['Total energy', M.energyUj.toFixed(4) + ' µJ'],
    ['Energy / MAC', M.energyPerMacPj.toFixed(3) + ' pJ'],
    ['Achieved efficiency', M.topsPerW.toFixed(3) + ' TOPS/W'],
    ['Peak efficiency', M.peakTopsPerW.toFixed(3) + ' TOPS/W'],
  ].map(([k,v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('');

  /* waterfall */
  const wf = M.waterfall, wmax = wf.reduce((s, [,c]) => s + c, 0) || 1;
  document.getElementById('wf').innerHTML = wf.map(([lab, c], i) =>
    `<div class="wf-row"><span class="wf-lab" title="${lab}">${lab}</span>
     <span class="wf-track"><b class="wf-fill" style="width:0%;background:var(${WPAL[i % WPAL.length]})"
       data-w="${100 * c / wmax}"></b></span>
     <span class="wf-val">${nf(c)}</span></div>`
  ).join('') +
    `<div class="wf-row wf-total"><span class="wf-lab">actual</span>
     <span class="wf-track"></span><span class="wf-val">${nf(wmax)}</span></div>`;
  setTimeout(() => {
    document.querySelectorAll('.wf-fill').forEach(el => { el.style.width = el.dataset.w + '%'; });
  }, 600);

  /* metrics table */
  document.getElementById('metrics').innerHTML = [
    ['Problem', M.shape.join(' × ')],
    ['Dataflow', M.dataflow.toUpperCase()],
    ['Format · node', M.fmt + ' · ' + M.node],
    ['Clock', M.clockMhz + ' MHz'],
    ['Tiles', nf(M.totalTiles)],
    ['DRAM stall', nf(M.stall) + ' cyc'],
    ['Tile occupancy', M.occupancy.toFixed(1) + ' %'],
    ['MACs issued', nf(M.macOps)],
    ['MACs required', nf(M.usefulMacs)],
    ['MAC match', (M.macOps + (M.macSkipped||0)) === M.usefulMacs ? 'exact' :
      (M.macOps + ' + ' + (M.macSkipped||0) + ' skip')],
    ['Max |error| vs numpy', (M.maxAbsErr != null ? Number(M.maxAbsErr).toExponential(2) : '—')],
    ['Mean rel error', (M.relErr != null ? Number(M.relErr).toExponential(2) : '—')],
    ['Arithmetic intensity', M.arithIntensity.toFixed(2) + ' FLOP/B'],
    ['Operand reuse', M.operandReuse.toFixed(2) + '×'],
  ].map(([k,v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('');

  /* insights */
  const ins = M.insights || [];
  document.getElementById('insights').innerHTML = ins.length
    ? ins.map(x =>
      `<div class="insight"><div class="sev ${x.severity}">${x.severity}</div>
       <h3>${x.title}</h3><p>${x.detail}</p>
       ${x.fix ? `<div class="fix"><strong>Fix · </strong>${x.fix}</div>` : ''}</div>`
    ).join('')
    : '<p style="color:var(--muted);font-size:13px">No bottleneck insights for this run — utilization looks healthy.</p>';

  document.getElementById('spec').textContent =
    `${R}×${C} mesh · ${M.dataflow.toUpperCase()} · ${M.fmt} · ${M.node} · ` +
    `(${M.shape[0]}×${M.shape[1]}) @ (${M.shape[1]}×${M.shape[2]})`;

  document.getElementById('footLeft').textContent =
    `${N.toLocaleString()} cycles recorded · ${R}×${C} PE mesh`;
})();

/* ---- tabs ---- */
document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('on'));
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('on'));
    tab.classList.add('on');
    document.getElementById('tab-' + tab.dataset.tab).classList.add('on');
    if (tab.dataset.tab === 'overview') { lastDrawn = -1; drawUtil(idx); }
  });
});

/* ---- transport ---- */
const scrub = document.getElementById('scrub');
scrub.max = N - 1;
scrub.addEventListener('input', e => { idx = +e.target.value; playing = false; draw(idx); });

function updateIcons(){
  document.getElementById('iconPlay').style.display = playing ? 'none' : '';
  document.getElementById('iconPause').style.display = playing ? '' : 'none';
  document.getElementById('play').classList.toggle('playing', playing);
}
function togglePlay(){ playing = !playing; updateIcons(); }
function restart(){ idx = 0; trail.fill(0); lastDrawn = -1; draw(idx); }
function setSpeed(s){
  speed = s;
  document.querySelectorAll('#speeds button').forEach(b => {
    b.classList.toggle('on', +b.dataset.s === s);
  });
  draw(idx);
}

document.getElementById('play').addEventListener('click', togglePlay);
document.getElementById('step').addEventListener('click', () => {
  playing = false; idx = Math.min(N - 1, idx + 1); draw(idx);
});
document.getElementById('stepBack').addEventListener('click', () => {
  playing = false; idx = Math.max(0, idx - 1); draw(idx);
});
document.getElementById('reset').addEventListener('click', restart);
document.querySelectorAll('#speeds button').forEach(b => {
  b.addEventListener('click', () => setSpeed(+b.dataset.s));
});

/* theme */
function setTheme(t){
  document.documentElement.setAttribute('data-theme', t);
  try { localStorage.setItem('talos-theme', t); } catch(e){}
  lastDrawn = -1; layoutGrid(); drawTL(); draw(idx);
}
(function(){
  let t = 'dark';
  try { t = localStorage.getItem('talos-theme') || t; } catch(e){}
  document.documentElement.setAttribute('data-theme', t);
})();
document.getElementById('btnTheme').addEventListener('click', () => {
  const cur = document.documentElement.getAttribute('data-theme');
  setTheme(cur === 'dark' ? 'light' : 'dark');
});
document.getElementById('btnTeach').addEventListener('click', () => {
  teach = !teach;
  document.getElementById('teachBanner').style.display = teach ? 'block' : 'none';
  document.getElementById('btnTeach').classList.toggle('btn-primary', teach);
  draw(idx);
});

/* help modal */
const modal = document.getElementById('helpModal');
function openHelp(){ modal.classList.add('open'); }
function closeHelp(){ modal.classList.remove('open'); }
document.getElementById('btnHelp').addEventListener('click', openHelp);
document.getElementById('helpClose').addEventListener('click', closeHelp);
modal.addEventListener('click', e => { if (e.target === modal) closeHelp(); });

/* keys */
addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' && e.key !== ' ') return;
  if (modal.classList.contains('open') && e.key === 'Escape'){ closeHelp(); return; }
  if (e.key === ' ' || e.code === 'Space'){ e.preventDefault(); togglePlay(); }
  else if (e.key === 'ArrowRight'){ playing = false; idx = Math.min(N-1, idx+1); draw(idx); }
  else if (e.key === 'ArrowLeft'){ playing = false; idx = Math.max(0, idx-1); draw(idx); }
  else if (e.key === 'ArrowUp'){ setSpeed(Math.min(16, speed * 2)); }
  else if (e.key === 'ArrowDown'){ setSpeed(Math.max(0.25, speed / 2)); }
  else if (e.key === '0'){ restart(); }
  else if (e.key === '?' || (e.shiftKey && e.key === '/')){ openHelp(); }
  else if (e.key === 't' || e.key === 'T'){
    setTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
  }
  else if (e.key === 'Escape'){ closeHelp(); }
});

if (matchMedia('(prefers-reduced-motion: reduce)').matches) playing = false;

let acc = 0, last = performance.now();
function loop(now){
  const dt = now - last; last = now;
  if (playing){
    acc += dt * speed;
    while (acc > 70){
      acc -= 70; idx = (idx + 1) % N;
      if (idx === 0){ trail.fill(0); lastDrawn = -1; }
      draw(idx);
    }
  }
  requestAnimationFrame(loop);
}
const repaint = () => { layoutGrid(); drawTL(); lastDrawn = -1; draw(idx); };
addEventListener('resize', repaint);

/* splash */
setTimeout(() => {
  document.getElementById('splash').classList.add('gone');
  layoutGrid();
  updateIcons(); drawTL(); draw(0); requestAnimationFrame(loop);
}, 1200);
</script></body></html>
"""
