"""Command line front end for Talos.

    python3 main.py studio                      # interactive web UI
    python3 main.py lesson list                 # guided micro-experiments
    python3 main.py demo                        # live matplotlib cockpit
    python3 main.py run -M 64 -K 64 -N 64 --advise --json out/run.json
    python3 main.py diff --a os --b ws -M 64 -K 64 -N 64 --bw 16
    python3 main.py compare -M 64 -K 64 -N 64 --bw 16
    python3 main.py roofline --rows 16 --cols 16
    python3 main.py explore -M 64 -K 64 -N 64   # Pareto search
    python3 main.py silicon --rows 256 --cols 256 --fmt int8 --node 28nm
    python3 main.py sparsity                    # three sparsity strategies
    python3 main.py workload attention --plots docs/
    python3 main.py run --html run.html         # shareable Talos player page
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

import numpy as np

from .advisor import advise_report
from .array import Dataflow
from .datatypes import get_format
from .host import HostController, TPUConfig
from .memory import MemoryConfig
from .metrics import RunStats
from .pe import PEConfig
from .power import NODES, get_node
from .sparsity import SparsityConfig
from .workloads import WORKLOADS, run_workload


# ---------------------------------------------------------------------------

def parse_sparsity(text: Optional[str]) -> Optional[SparsityConfig]:
    if not text or text.lower() in ("none", "off", "dense"):
        return None
    try:
        keep, group = (int(x) for x in text.replace("/", ":").split(":"))
    except ValueError:
        raise SystemExit(f"--sparsity wants KEEP:GROUP like 2:4, got {text!r}")
    return SparsityConfig(keep=keep, group=group)


def build_config(args) -> TPUConfig:
    mem = MemoryConfig(
        dram_bw_bytes_per_cycle=args.bw,
        scratchpad_bytes=args.sram,
        double_buffer=not args.no_prefetch,
        enabled=args.bw > 0,
    )
    wants_frames = (args.viz != "none" or getattr(args, "html", None)
                    or getattr(args, "plots", None))
    return TPUConfig(
        rows=args.rows, cols=args.cols,
        dataflow=Dataflow(args.dataflow),
        fmt=get_format(args.fmt),
        pe=PEConfig(zero_skip=args.zero_skip,
                    double_buffer_weights=args.double_buffer_weights),
        memory=mem,
        k_tile=args.k_tile,
        stream_tile=args.stream_tile,
        explicit_drain=not args.no_drain,
        clock_hz=args.clock * 1e6,
        node=args.node,
        sparsity=parse_sparsity(args.sparsity),
        record=bool(wants_frames),
        max_frames=args.max_frames,
    )


def emit_outputs(args, host, stats: RunStats) -> None:
    """Everything the user asked to be written or shown, after a run."""
    if getattr(args, "advise", False):
        print(advise_report(stats, config=host.config))

    if getattr(args, "json", None):
        from .export import export_json
        path = export_json(stats, args.json)
        print(f"  wrote {path}")

    if getattr(args, "csv", None):
        from .export import export_csv
        path = export_csv([stats], args.csv)
        print(f"  wrote {path}")

    if getattr(args, "plots", None):
        from .plots import save_all
        written = save_all(stats, host.frames, args.plots)
        print(f"  wrote {len(written)} plots to {args.plots}/")
        for w in written:
            print(f"    {w}")

    if getattr(args, "html", None):
        from .webexport import export_html
        if not host.frames:
            print("  (no frames recorded; skipping HTML export)", file=sys.stderr)
        else:
            path = export_html(host.frames, stats, args.html,
                               stride=max(1, args.stride))
            print(f"  wrote {path}  -- open it in any browser")

    show_viz(args, host.frames, stats)


def show_viz(args, frames, stats: RunStats) -> None:
    if args.viz == "none":
        return
    if not frames:
        print("(nothing recorded to visualize)", file=sys.stderr)
        return
    if args.viz == "term":
        from .viz import play_terminal
        play_terminal(frames, stats, fps=args.fps, stride=args.stride,
                      loop=args.loop)
        return

    from .viz import Dashboard
    dash = Dashboard(frames, stats, stride=args.stride,
                     interval_ms=int(1000 / max(args.fps, 0.1)),
                     trail=args.trail)
    if args.save:
        print(f"rendering {len(dash.frames)} frames -> {args.save} ...")
        if args.save.lower().endswith((".png", ".svg", ".pdf")):
            dash.save_still(args.save)
        else:
            dash.save(args.save, fps=int(args.fps))
        print("done")
    else:
        try:
            dash.show(repeat=args.loop)
        except Exception as exc:                      # no display, usually
            print(f"could not open a window ({exc}).", file=sys.stderr)
            print("try  --viz term  or  --save run.gif  or  --html run.html",
                  file=sys.stderr)


def _problem(args):
    rng = np.random.default_rng(args.seed)
    return (rng.standard_normal((args.M, args.K)),
            rng.standard_normal((args.K, args.N)))


# ---------------------------------------------------------------------------
# subcommands
# ---------------------------------------------------------------------------

def cmd_run(args) -> int:
    host = HostController(build_config(args))
    A, B = _problem(args)
    _, stats = host.matmul(A, B)
    print(stats.report(memory_bw=args.bw if args.bw > 0 else None))
    emit_outputs(args, host, stats)
    return 0


def cmd_demo(args) -> int:
    print(f"Talos demo: {args.rows}x{args.cols} array, "
          f"dataflow={args.dataflow}, {args.M}x{args.K}x{args.N} GEMM")
    return cmd_run(args)


def cmd_studio(args) -> int:
    from .studio import serve
    serve(host=args.host, port=args.port, open_browser=not args.no_open)
    return 0


def cmd_diff(args) -> int:
    """Run the same GEMM twice with one knob flipped; print the delta."""
    from .export import diff_report, export_json

    A, B = _problem(args)
    # Baseline
    args.dataflow = args.a
    cfg_a = build_config(args)
    cfg_a.record = False
    _, st_a = HostController(cfg_a).matmul(A, B)

    # Variant — apply the flipped fields
    args.dataflow = args.b
    if args.b_fmt:
        args.fmt = args.b_fmt
    if args.b_bw is not None:
        args.bw = args.b_bw
    if args.b_rows is not None:
        args.rows = args.b_rows
    if args.b_cols is not None:
        args.cols = args.b_cols
    cfg_b = build_config(args)
    cfg_b.record = False
    _, st_b = HostController(cfg_b).matmul(A, B)

    name_a = f"{st_a.rows}x{st_a.cols} {st_a.dataflow} {st_a.fmt}"
    name_b = f"{st_b.rows}x{st_b.cols} {st_b.dataflow} {st_b.fmt}"
    print(diff_report(st_a, st_b, name_a=name_a, name_b=name_b))
    if args.json:
        base, ext = (args.json, ".json") if not args.json.endswith(".json") \
            else (args.json[:-5], ".json")
        export_json(st_a, f"{base}_a{ext}")
        export_json(st_b, f"{base}_b{ext}")
        print(f"  wrote {base}_a{ext}  {base}_b{ext}")
    return 0


def cmd_lesson(args) -> int:
    """Short guided experiments that teach one idea each."""
    lessons = {
        "skew": {
            "blurb": "Watch skew make A[i,k] meet B[k,j] inside PE(i,j).",
            "cmd": ["run", "--rows", "4", "--cols", "4", "-M", "4", "-K", "4",
                    "-N", "4", "--bw", "0", "--html", "out/lesson_skew.html",
                    "--advise"],
        },
        "memory-wall": {
            "blurb": "Same mesh, starved vs fed — stalls dominate.",
            "cmd": ["diff", "-M", "64", "-K", "64", "-N", "64",
                    "--rows", "8", "--cols", "8", "--a", "os", "--b", "os",
                    "--bw", "64", "--b-bw", "2"],
        },
        "dataflow": {
            "blurb": "OS vs WS vs IS on the same GEMM under memory pressure.",
            "cmd": ["compare", "-M", "64", "-K", "64", "-N", "64",
                    "--rows", "16", "--cols", "16", "--bw", "16"],
        },
        "precision": {
            "blurb": "fp32 vs int8: energy falls, error rises.",
            "cmd": ["diff", "-M", "32", "-K", "32", "-N", "32",
                    "--rows", "8", "--cols", "8", "--a", "os", "--b", "os",
                    "--fmt", "fp32", "--b-fmt", "int8", "--bw", "16"],
        },
        "aspect": {
            "blurb": "Same 64 PEs, square vs skinny — padding vs pipeline.",
            "cmd": ["diff", "-M", "128", "-K", "8", "-N", "128",
                    "--a", "os", "--b", "os",
                    "--rows", "8", "--cols", "8",
                    "--b-rows", "2", "--b-cols", "32", "--bw", "16"],
        },
    }
    if args.name == "list":
        print("\n  Talos lessons\n")
        for k, v in lessons.items():
            print(f"    {k:<14} {v['blurb']}")
        print("\n  run one with:  python3 main.py lesson <name>\n")
        return 0
    if args.name not in lessons:
        print(f"unknown lesson {args.name!r}; try: lesson list", file=sys.stderr)
        return 2
    lesson = lessons[args.name]
    print(f"\n  Lesson · {args.name}\n  {lesson['blurb']}\n")
    return main(lesson["cmd"])


def cmd_compare(args) -> int:
    A, B = _problem(args)
    rows: List[RunStats] = []
    for df in Dataflow:
        args.dataflow = df.value
        cfg = build_config(args)
        cfg.record = False
        _, st = HostController(cfg).matmul(A, B)
        rows.append(st)

    print(f"\n  ({args.M}x{args.K}) @ ({args.K}x{args.N})  on a "
          f"{args.rows}x{args.cols} array, {args.fmt}, {args.node}"
          + (f", DRAM {args.bw} B/cyc" if args.bw > 0 else ", perfect memory"))
    _table(
        ["dataflow", "cycles", "util%", "occ%", "MAC/cyc", "stall", "load",
         "drain", "psum hops", "reuse", "energy uJ", "TOPS/W"],
        [[st.dataflow, f"{st.total_cycles:,}", f"{100 * st.utilization:.1f}",
          f"{100 * st.mean_occupancy:.0f}", f"{st.macs_per_cycle:.2f}",
          f"{st.stall_cycles:,}", f"{st.load_cycles:,}", f"{st.drain_cycles:,}",
          f"{st.hops_psum:,}", f"{st.operand_reuse:.2f}",
          f"{st.energy.total / 1e6:.4f}" if st.energy else "-",
          f"{st.achieved_tops_per_w:.3f}"]
         for st in rows])
    best = min(rows, key=lambda s: s.total_cycles)
    greenest = max(rows, key=lambda s: s.achieved_tops_per_w)
    print(f"\n  fastest:  {best.dataflow}  ({best.total_cycles:,} cycles, "
          f"{100 * best.utilization:.1f}% utilization)")
    print(f"  greenest: {greenest.dataflow}  "
          f"({greenest.achieved_tops_per_w:.3f} TOPS/W)\n")
    if args.plots:
        from .plots import plot_dataflow_comparison, plot_roofline
        plot_dataflow_comparison(rows, f"{args.plots}/dataflow_compare.png")
        print(f"  wrote {args.plots}/dataflow_compare.png")
        if args.bw > 0:
            plot_roofline(rows, f"{args.plots}/roofline.png")
            print(f"  wrote {args.plots}/roofline.png")
    return 0


def cmd_workload(args) -> int:
    host = HostController(build_config(args))
    kwargs = {"seed": args.seed}
    if args.name == "gemm":
        kwargs.update(M=args.M, K=args.K, N=args.N)
    elif args.name == "mlp":
        kwargs.update(batch=args.batch, dims=tuple(args.dims))
    elif args.name == "attention":
        kwargs.update(seq=args.seq, dim=args.dim)
    elif args.name == "conv2d":
        kwargs.update(h=args.hw, w=args.hw, cin=args.cin, cout=args.cout,
                      k=args.ksize)

    res = run_workload(args.name, host, **kwargs)
    if len(res.per_gemm) > 1:
        print(f"\n  {args.name}: {len(res.per_gemm)} GEMMs")
        _table(["gemm", "shape", "cycles", "util%", "occ%", "MAC/cyc"],
               [[str(i), "x".join(map(str, st.shape)), f"{st.total_cycles:,}",
                 f"{100 * st.utilization:.1f}",
                 f"{100 * st.mean_occupancy:.0f}", f"{st.macs_per_cycle:.2f}"]
                for i, st in enumerate(res.per_gemm)])
    print(res.stats.report(memory_bw=args.bw if args.bw > 0 else None))
    print(f"  workload end-to-end max abs error: {res.max_abs_err:.3e}\n")
    # Frames survive only from the final GEMM (each matmul resets the array).
    emit_outputs(args, host, res.per_gemm[-1] if len(res.per_gemm) > 1
                 else res.stats)
    return 0


def cmd_roofline(args) -> int:
    A, B = _problem(args)
    bws = args.sweep or [1, 2, 4, 8, 16, 32, 64, 128, 512]
    print(f"\n  {args.rows}x{args.cols} {args.dataflow} array, "
          f"{args.fmt}, ({args.M}x{args.K}) @ ({args.K}x{args.N})")
    print(f"  scratchpad {args.sram:,} B, "
          f"prefetch {'off' if args.no_prefetch else 'on'}")
    rows, runs = [], []
    for bw in bws:
        args.bw = float(bw)
        cfg = build_config(args)
        cfg.record = False
        _, st = HostController(cfg).matmul(A, B)
        runs.append(st)
        rows.append([f"{bw:g}", f"{st.total_cycles:,}", f"{st.stall_cycles:,}",
                     f"{100 * st.stall_cycles / max(1, st.total_cycles):.0f}",
                     f"{100 * st.utilization:.1f}",
                     f"{100 * st.bandwidth_utilization:.0f}",
                     f"{st.arithmetic_intensity:.2f}",
                     f"{st.roofline_ridge:.1f}",
                     "memory" if st.is_memory_bound else "compute",
                     f"{st.achieved_tops_per_w:.3f}"])
    _table(["B/cyc", "cycles", "stall", "stall%", "util%", "bw used%", "AI",
            "ridge", "bound by", "TOPS/W"], rows)
    if args.plots:
        from .plots import plot_roofline
        plot_roofline(runs, f"{args.plots}/roofline_sweep.png")
        print(f"\n  wrote {args.plots}/roofline_sweep.png")
    print()
    return 0


def cmd_explore(args) -> int:
    from .explore import DesignSpace, explore, explore_report

    A, B = _problem(args)
    shapes = [(1, 64), (4, 16), (8, 8), (16, 4), (64, 1)] if args.wide else \
             [(4, 4), (8, 8), (16, 16), (4, 16), (16, 4)]
    space = DesignSpace(
        array_shapes=shapes,
        dataflows=tuple(args.dataflows),
        formats=tuple(args.formats),
        tile_depths=tuple(args.tile_depths) if args.tile_depths else (None,),
        zero_skip=(False,),
        nodes=(args.node,),
        dram_bw=(args.bw,) if args.bw > 0 else (16.0,),
        scratchpad=(args.sram,),
        clock_hz=args.clock * 1e6,
    )
    print(f"\n  exploring ({args.M}x{args.K}) @ ({args.K}x{args.N}) "
          f"at {args.node}, DRAM {space.dram_bw[0]} B/cyc")
    results = explore(A, B, space)
    print(explore_report(results, tuple(args.objectives)))
    if args.plots:
        from .plots import plot_pareto
        plot_pareto(results, f"{args.plots}/pareto.png",
                    x=args.objectives[1] if len(args.objectives) > 1 else "energy",
                    y=args.objectives[0])
        print(f"\n  wrote {args.plots}/pareto.png")
    print()
    return 0


def cmd_silicon(args) -> int:
    from .silicon import CHIPS, DesignPoint, compare, get_chip, scale_to_match

    A, B = _problem(args)
    cfg = build_config(args)
    cfg.record = False
    host = HostController(cfg)
    _, st = host.matmul(A, B)

    design = DesignPoint(
        name=f"this design ({args.rows}x{args.cols})",
        node=get_node(args.node), precision=args.fmt,
        peak_tops=st.peak_tops, achieved_tops=st.achieved_tops,
        power_w=st.peak_power_w,
        die_mm2=st.area.total_mm2 if st.area else 0.0,
        utilization=st.utilization,
    )
    print()
    print(compare(design, normalize_to=args.normalize_to))
    print()
    target = get_chip(args.against) if args.against else CHIPS["tpuv1"]
    print(scale_to_match(design, target, rows=args.rows, cols=args.cols,
                         clock_hz=cfg.clock_hz))
    print()
    return 0


def cmd_sparsity(args) -> int:
    """Three ways to exploit zeros, and what each one actually buys."""
    rng = np.random.default_rng(args.seed)
    A = rng.standard_normal((args.M, args.K))

    # A dense random matrix has no structure to remove, so pruning it is
    # catastrophic. A *prunable* matrix -- one where most of every group of 4
    # rows carries little energy, as in a trained-then-pruned model -- loses
    # almost nothing. Show both, because the difference is the whole point.
    B_dense = rng.standard_normal((args.K, args.N))
    B_prunable = rng.standard_normal((args.K, args.N))
    mask = np.zeros(args.K)
    for g in range(0, args.K, 4):
        keep = rng.choice(min(4, args.K - g), size=min(2, args.K - g),
                          replace=False)
        mask[g + keep] = 1.0
    B_prunable *= (mask[:, None] * 0.97 + 0.03)   # survivors dominate

    def run(label, B, **kw):
        cfg = TPUConfig(rows=args.rows, cols=args.cols,
                        dataflow=Dataflow(args.dataflow),
                        fmt=get_format(args.fmt), node=args.node,
                        clock_hz=args.clock * 1e6, **kw)
        _, st = HostController(cfg).matmul(A, B)
        return [label, f"{st.total_cycles:,}", f"{st.mac_ops:,}",
                f"{st.mac_skipped:,}",
                f"{st.energy.total / 1e6:.4f}" if st.energy else "-",
                f"{st.rel_err:.2e}"]

    A_sparse = A.copy()
    A_sparse[rng.random(A.shape) < 0.6] = 0.0

    print(f"\n  ({args.M}x{args.K}) @ ({args.K}x{args.N}) on "
          f"{args.rows}x{args.cols} {args.dataflow}, {args.fmt}\n")
    rows = [
        run("dense baseline", B_dense),
        run("2:4 on random weights", B_dense, sparsity=SparsityConfig(2, 4)),
        run("2:4 on prunable weights", B_prunable,
            sparsity=SparsityConfig(2, 4)),
    ]
    # zero-skip needs zeros in the operands to have anything to gate
    cfg = TPUConfig(rows=args.rows, cols=args.cols,
                    dataflow=Dataflow(args.dataflow), fmt=get_format(args.fmt),
                    node=args.node, clock_hz=args.clock * 1e6,
                    pe=PEConfig(zero_skip=True))
    _, zs = HostController(cfg).matmul(A_sparse, B_dense)
    rows.insert(1, ["zero-skip, 60% sparse A", f"{zs.total_cycles:,}",
                    f"{zs.mac_ops:,}", f"{zs.mac_skipped:,}",
                    f"{zs.energy.total / 1e6:.4f}" if zs.energy else "-",
                    f"{zs.rel_err:.2e}"])

    _table(["strategy", "cycles", "MACs", "skipped", "energy uJ", "rel err"],
           rows)
    print("""
  Read the table this way:

    zero-skip      same cycles, fewer MACs.  Unstructured sparsity is an
                   energy optimization.  The schedule is static, so the PE
                   still gets clocked whether or not it multiplies.

    2:4 structured half the cycles and half the MACs -- but only because the
                   compiler was allowed to *delete* K slices, which is a
                   schedule change, not a runtime one.

    the two 2:4    identical hardware, identical speedup, wildly different
    rows           error.  Structured sparsity is free exactly when the
                   weights were already redundant, and ruinous when they
                   were not.  This is why pruning is a training problem
                   that hardware merely cashes in.
""")
    return 0


# ---------------------------------------------------------------------------

def _table(header: List[str], rows: List[List[str]]) -> None:
    widths = [len(h) for h in header]
    for r in rows:
        widths = [max(w, len(c)) for w, c in zip(widths, r)]
    print("  " + "  ".join(h.ljust(w) for h, w in zip(header, widths)))
    print("  " + "  ".join("-" * w for w in widths))
    for r in rows:
        print("  " + "  ".join(c.ljust(w) for c, w in zip(r, widths)))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="talos",
        description="Talos — a bronze mind for silicon. "
                    "Cycle-accurate parametric systolic array simulator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, *, default_shape=(64, 64, 64)):
        g = sp.add_argument_group("array")
        g.add_argument("--rows", type=int, default=8)
        g.add_argument("--cols", type=int, default=8)
        g.add_argument("--dataflow", choices=[d.value for d in Dataflow],
                       default="os", help="which operand stays resident")
        g.add_argument("--fmt", choices=["fp32", "bf16", "int8"], default="fp32")
        g.add_argument("--zero-skip", action="store_true",
                       help="gate the multiplier on zero operands (energy only)")
        g.add_argument("--sparsity", default=None, metavar="KEEP:GROUP",
                       help="structured weight sparsity, e.g. 2:4 (saves cycles)")
        g.add_argument("--double-buffer-weights", action="store_true",
                       help="hide the weight shift-in behind the previous tile")
        g.add_argument("--no-drain", action="store_true",
                       help="peek at psums instead of shifting them out")
        g.add_argument("--clock", type=float, default=1000.0,
                       help="clock in MHz (default 1000)")
        g.add_argument("--node", choices=list(NODES), default="7nm",
                       help="process node for the energy/area model")

        g = sp.add_argument_group("tiling")
        g.add_argument("--k-tile", type=int, default=None,
                       help="output-stationary: K elements folded per pass")
        g.add_argument("--stream-tile", type=int, default=None,
                       help="weight/input-stationary: rows streamed per load")

        g = sp.add_argument_group("memory")
        g.add_argument("--bw", type=float, default=0.0,
                       help="DRAM bytes/cycle (0 = perfect memory, default)")
        g.add_argument("--sram", type=int, default=64 * 1024,
                       help="scratchpad capacity in bytes")
        g.add_argument("--no-prefetch", action="store_true",
                       help="disable operand double buffering")

        g = sp.add_argument_group("problem")
        g.add_argument("-M", type=int, default=default_shape[0])
        g.add_argument("-K", type=int, default=default_shape[1])
        g.add_argument("-N", type=int, default=default_shape[2])
        g.add_argument("--seed", type=int, default=0)

        g = sp.add_argument_group("output")
        g.add_argument("--advise", action="store_true",
                       help="diagnose the bottleneck and say what to change")
        g.add_argument("--json", metavar="PATH",
                       help="write machine-readable run stats as JSON")
        g.add_argument("--csv", metavar="PATH",
                       help="append/write a one-row CSV of headline metrics")
        g.add_argument("--plots", metavar="DIR",
                       help="write analysis figures to this directory")
        g.add_argument("--html", metavar="PATH",
                       help="write a standalone interactive HTML page")
        g.add_argument("--viz", choices=["none", "mpl", "term"], default="none")
        g.add_argument("--save", metavar="PATH",
                       help="write .gif/.mp4 animation or .png still")
        g.add_argument("--stride", type=int, default=1,
                       help="show every Nth cycle")
        g.add_argument("--fps", type=float, default=12.0)
        g.add_argument("--trail", type=float, default=0.62,
                       help="activity wake decay, 0 (off) to 0.95")
        g.add_argument("--loop", action="store_true")
        g.add_argument("--max-frames", type=int, default=6000)

    sp = sub.add_parser("run", help="one GEMM, full report")
    common(sp)
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("demo", help="small GEMM with the live cockpit")
    common(sp, default_shape=(8, 8, 8))
    sp.set_defaults(func=cmd_demo, viz="mpl")

    sp = sub.add_parser("compare", help="same GEMM across all three dataflows")
    common(sp)
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser("workload", help="run a demo workload")
    sp.add_argument("name", choices=sorted(WORKLOADS))
    common(sp)
    sp.add_argument("--batch", type=int, default=32, help="mlp batch size")
    sp.add_argument("--dims", type=int, nargs="+", default=[64, 128, 64, 10])
    sp.add_argument("--seq", type=int, default=32)
    sp.add_argument("--dim", type=int, default=32)
    sp.add_argument("--hw", type=int, default=12)
    sp.add_argument("--cin", type=int, default=8)
    sp.add_argument("--cout", type=int, default=16)
    sp.add_argument("--ksize", type=int, default=3)
    sp.set_defaults(func=cmd_workload)

    sp = sub.add_parser("roofline", help="sweep DRAM bandwidth")
    common(sp)
    sp.add_argument("--sweep", type=float, nargs="+", default=None,
                    help="bandwidths to try, in bytes/cycle")
    sp.set_defaults(func=cmd_roofline)

    sp = sub.add_parser("explore", help="design space search + Pareto front")
    common(sp)
    sp.add_argument("--dataflows", nargs="+", default=["os", "ws", "is"],
                    choices=[d.value for d in Dataflow])
    sp.add_argument("--formats", nargs="+", default=["fp32", "int8"],
                    choices=["fp32", "bf16", "int8"])
    sp.add_argument("--tile-depths", type=int, nargs="+", default=None)
    sp.add_argument("--objectives", nargs="+",
                    default=["cycles", "energy", "area"],
                    choices=["cycles", "energy", "area", "error"])
    sp.add_argument("--wide", action="store_true",
                    help="sweep extreme aspect ratios instead of square-ish")
    sp.set_defaults(func=cmd_explore)

    sp = sub.add_parser("silicon", help="compare against real accelerators")
    common(sp)
    sp.add_argument("--normalize-to", choices=list(NODES), default=None,
                    help="divide out process advantage to this node")
    sp.add_argument("--against", default=None,
                    help="chip to compute a scale-up target against")
    sp.set_defaults(func=cmd_silicon)

    sp = sub.add_parser("sparsity", help="zero-skip vs structured 2:4")
    common(sp, default_shape=(32, 64, 32))
    sp.set_defaults(func=cmd_sparsity)

    sp = sub.add_parser("studio", help="open the interactive Talos web UI")
    sp.add_argument("--host", default="127.0.0.1",
                    help="bind address (default 127.0.0.1)")
    sp.add_argument("--port", type=int, default=8765,
                    help="port (default 8765)")
    sp.add_argument("--no-open", action="store_true",
                    help="do not open a browser automatically")
    sp.set_defaults(func=cmd_studio)

    sp = sub.add_parser("diff", help="A-vs-B comparison when one knob changes")
    common(sp)
    sp.add_argument("--a", default="os", choices=[d.value for d in Dataflow],
                    help="baseline dataflow")
    sp.add_argument("--b", default="ws", choices=[d.value for d in Dataflow],
                    help="variant dataflow")
    sp.add_argument("--b-fmt", default=None, choices=["fp32", "bf16", "int8"],
                    help="override format on the B side only")
    sp.add_argument("--b-bw", type=float, default=None,
                    help="override DRAM B/cyc on the B side only")
    sp.add_argument("--b-rows", type=int, default=None)
    sp.add_argument("--b-cols", type=int, default=None)
    sp.set_defaults(func=cmd_diff)

    sp = sub.add_parser("lesson", help="guided micro-experiments")
    sp.add_argument("name", nargs="?", default="list",
                    help="lesson name, or 'list'")
    sp.set_defaults(func=cmd_lesson)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
