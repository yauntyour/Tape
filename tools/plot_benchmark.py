#!/usr/bin/env python
"""Plot the Tape-vs-PyTorch benchmark.

Input: tools/bench_results.json
    {"meta": {...}, "runs": [{"impl","device","dtype","ms","fwd","bwd","opt",
                              "peak_rss","base_rss","device_peak","losses",...}, ...]}
Multiple runs per configuration are aggregated by median.

Usage:
    python tools/plot_benchmark.py --data tools/bench_results.json \
                                   --out example/benchmark.png
"""
import argparse
import json
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
from matplotlib.patches import Patch

DEVICES = [("cpu", "CPU"), ("cuda", "GPU")]
DTYPES = ["fp32", "bf16"]
IMPLS = ["torch", "tape"]
IMPL_NAME = {"torch": "PyTorch", "tape": "Tape"}

COLOR = {
    ("torch", "cpu"): "#8593a3",
    ("torch", "cuda"): "#4c72b0",
    ("tape", "cpu"): "#e07b39",
    ("tape", "cuda"): "#2a9d5c",
}
COMP_COLOR = {"fwd": "#5b8ff9", "bwd": "#61ddaa", "opt": "#f6bd16"}
TRAIN_GFLOPS = 2 * 3 * (64 * 256 * 512 + 64 * 512 * 512 + 64 * 512 * 4096) / 1e9


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    runs = doc["runs"] if isinstance(doc, dict) else doc
    meta = doc.get("meta", {}) if isinstance(doc, dict) else {}
    groups = {}
    for r in runs:
        groups.setdefault((r["impl"], r["device"], r["dtype"]), []).append(r)
    agg, losses = {}, {}
    for k, v in groups.items():
        agg[k] = {f: statistics.median(x[f] for x in v)
                  for f in ("ms", "fwd", "bwd", "opt", "peak_rss", "base_rss",
                            "device_peak", "state", "params", "grads", "adam")}
        agg[k]["n"] = len(v)
        losses[k] = v[0]["losses"]
    return meta, agg, losses


def bar_labels(ax, bars, fmt="{:.2f}", dy=1.06, color="black", fs=8):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h * dy, fmt.format(h),
                ha="center", va="bottom", fontsize=fs, color=color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="tools/bench_results.json")
    ap.add_argument("--out", default="example/benchmark.png")
    a = ap.parse_args()
    meta, agg, losses = load(a.data)

    keys = [(i, d, t) for d in ("cpu", "cuda") for t in DTYPES for i in IMPLS]
    groups = [(d, t) for d in ("cpu", "cuda") for t in DTYPES]

    fig = plt.figure(figsize=(18.5, 13.0), dpi=100)
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.42, wspace=0.22,
                           left=0.06, right=0.98, top=0.90, bottom=0.08)

    # ---------------------------------------------------------------- latency
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(groups))
    w = 0.36
    for j, impl in enumerate(IMPLS):
        vals = [agg[(impl, d, t)]["ms"] for d, t in groups]
        bars = ax.bar(x + (j - 0.5) * w, vals, w, label=IMPL_NAME[impl],
                      color=[COLOR[(impl, d)] for d, _ in groups],
                      edgecolor="black", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.07, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8)
        if impl == "tape":
            for b, v, (d, t) in zip(bars, vals, groups):
                sp = agg[("torch", d, t)]["ms"] / v
                ax.text(b.get_x() + b.get_width() / 2, v * 1.30, f"{sp:.2f}x",
                        ha="center", va="bottom", fontsize=9,
                        color=COLOR[("tape", d)], fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(0.3, 20)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d.upper()} {t.upper()}" for d, t in groups])
    ax.set_ylabel("ms / training step (log)")
    ax.set_title("Step latency  (labels in bold: Tape speedup vs PyTorch)", fontweight="bold")
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend(frameon=False, loc="upper left")


    # -------------------------------------------------------------- breakdown
    sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1],
                                           hspace=0.55)
    for row, (dev, devname) in enumerate(DEVICES):
        axb = fig.add_subplot(sub[row])
        labels = []
        bottoms = []
        xs = []
        for k, t in enumerate(DTYPES):
            for j, impl in enumerate(IMPLS):
                key = (impl, dev, t)
                pos = k * 2.6 + j * 0.9
                xs.append(pos)
                labels.append(f"{IMPL_NAME[impl]}\n{t}")
                bottom = 0.0
                for comp in ("fwd", "bwd", "opt"):
                    v = agg[key][comp]
                    axb.bar(pos, v, 0.8, bottom=bottom,
                            color=COMP_COLOR[comp], alpha=0.70 if impl == "torch" else 1.0,
                            edgecolor="black", linewidth=0.4)
                    bottom += v
                bottoms.append(bottom)
                axb.text(pos, bottom * 1.02, f"{bottom:.2f}", ha="center",
                         va="bottom", fontsize=7.5)
        axb.set_xticks(xs)
        axb.set_xticklabels(labels, fontsize=7.5)
        axb.set_ylabel(f"{devname} ms", fontsize=9)
        axb.set_title(f"{devname} breakdown  (fwd + bwd + optimizer)",
                      fontsize=10, fontweight="bold")
        axb.grid(axis="y", alpha=0.25)
        if row == 0:
            top_breakdown = axb
    handles = [Patch(facecolor=COMP_COLOR[c], edgecolor="black", label=c)
               for c in ("fwd", "bwd", "opt")]
    top_breakdown.legend(handles=handles, ncol=3, frameon=False,
                         loc="upper right", fontsize=7.5)

    # ----------------------------------------------------------- host memory
    ax = fig.add_subplot(gs[1, 0])
    labels = [f"{i.upper()} {t}" for d, t in groups for i in IMPLS]
    peaks = [agg[(i, d, t)]["peak_rss"] for d, t in groups for i in IMPLS]
    bases = [agg[(i, d, t)]["base_rss"] for d, t in groups for i in IMPLS]
    y = np.arange(len(labels))
    bars = ax.barh(y, peaks, color=[COLOR[(i, d)] for d, t in groups for i in IMPLS],
                   edgecolor="black", linewidth=0.5, alpha=0.85)
    for yy, b, p, base in zip(y, bars, peaks, bases):
        ax.text(p * 1.02, yy, f"{p:.0f} MB (base {base:.0f})", va="center", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlim(10, 3000)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(agg[("tape", "cpu", "fp32")]["state"], color="crimson",
               linestyle="--", linewidth=1)

    ax.set_xlabel("peak host RSS, MB (log)")
    ax.set_title("Process memory  (host RSS; base = runtime after import)",
                 fontweight="bold")
    ax.grid(axis="x", which="both", alpha=0.25)

    # ----------------------------------------------------------- GPU memory
    ax = fig.add_subplot(gs[1, 1])
    gkeys = [(i, t) for t in DTYPES for i in IMPLS]
    gvals = [agg[(i, "cuda", t)]["device_peak"] for i, t in gkeys]
    gbars = ax.bar(np.arange(len(gkeys)), gvals,
                   color=[COLOR[(i, "cuda")] for i, _ in gkeys],
                   edgecolor="black", linewidth=0.6)
    for b, v in zip(gbars, gvals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f} MB",
                ha="center", va="bottom", fontsize=8)
    ax.axhline(agg[("tape", "cpu", "fp32")]["state"], color="crimson",
               linestyle="--", linewidth=1)
    ax.text(0.02, 0.96, "dashed: weights+grads+Adam = 38 MB", color="crimson",
            fontsize=7.5, ha="left", va="top", transform=ax.transAxes)
    ax.set_xticks(np.arange(len(gkeys)))
    ax.set_xticklabels([f"{IMPL_NAME[i]}\n{t}" for i, t in gkeys], fontsize=8)
    ax.set_ylabel("allocated device memory, MB")
    ax.set_ylim(0, 82)
    ax.set_title("GPU memory  (peak allocated by the framework)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------ loss
    ax = fig.add_subplot(gs[2, 0])
    steps = np.arange(1, len(losses[("torch", "cpu", "fp32")]) + 1)
    max_diffs = {}
    for d, devname in DEVICES:
        for t in DTYPES:
            for i in IMPLS:
                ax.plot(steps, losses[(i, d, t)], marker="o" if i == "tape" else None,
                        markersize=2.4, linewidth=1.3, alpha=0.9,
                        color=COLOR[(i, d)], linestyle="-" if t == "fp32" else "--",
                        label=f"{IMPL_NAME[i]} {devname} {t}")
        for t in DTYPES:
            lt = np.array(losses[("torch", d, t)])
            lp = np.array(losses[("tape", d, t)])
            max_diffs[(d, t)] = float(np.max(np.abs(lt - lp)))
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("loss (log)")
    ax.set_title("Loss trajectory  (solid fp32, dashed bf16)", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.5, ncol=2, frameon=False, loc="lower left")
    md32 = max(max_diffs[("cpu", "fp32")], max_diffs[("cuda", "fp32")])
    md16 = max(max_diffs[("cpu", "bf16")], max_diffs[("cuda", "bf16")])
    ax.text(0.98, 0.97, f"max |Tape-PyTorch|: fp32 {md32:.1e}, bf16 {md16:.1e}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color="crimson")

    # Inset: loss parity in absolute terms.
    ins = ax.inset_axes([0.60, 0.52, 0.36, 0.34])
    for d in ("cpu", "cuda"):
        diff = np.abs(np.array(losses[("torch", d, "fp32")]) -
                      np.array(losses[("tape", d, "fp32")]))
        ins.semilogy(steps, np.maximum(diff, 1e-9), color=COLOR[("tape", d)],
                     linewidth=1.2, label=d.upper())
    ins.set_title("|diff| fp32", fontsize=7)
    ins.tick_params(labelsize=6)
    ins.grid(alpha=0.2)
    ins.legend(fontsize=6, frameon=False)

    # ----------------------------------------------------- speedup / throughput
    ax = fig.add_subplot(gs[2, 1])
    x = np.arange(len(groups))
    tv = [TRAIN_GFLOPS / (agg[("torch", d, t)]["ms"] / 1000.0) for d, t in groups]
    pv = [TRAIN_GFLOPS / (agg[("tape", d, t)]["ms"] / 1000.0) for d, t in groups]
    b1 = ax.bar(x - 0.19, tv, 0.38, label="PyTorch", color="#8593a3",
                edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + 0.19, pv, 0.38, label="Tape",
                color=[COLOR[("tape", d)] for d, _ in groups],
                edgecolor="black", linewidth=0.5)
    bar_labels(ax, b1, fmt="{:.0f}", dy=1.02, fs=7.5)
    bar_labels(ax, b2, fmt="{:.0f}", dy=1.02, fs=7.5)
    for k, (d, t) in enumerate(groups):
        ax.text(k, max(tv[k], pv[k]) * 1.15,
                f"x{pv[k]/tv[k]:.2f}", ha="center", fontsize=9,
                color=COLOR[("tape", d)], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d.upper()} {t.upper()}" for d, t in groups])
    ax.set_ylabel("effective GFLOP/s")
    ax.set_title("Throughput  (train step ~0.956 GFLOP, higher is better)",
                 fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(0, max(max(tv), max(pv)) * 1.25)

    # ---------------------------------------------------------------- header
    m = meta
    mdl = m.get("model", {})
    fig.suptitle("Tape vs PyTorch - identical MLP + chunked cross-entropy, AdamW, "
                 f"B={mdl.get('batch')} D={mdl.get('D')} H={mdl.get('H')} V={mdl.get('V')}, "
                 f"{mdl.get('steps')} steps, {m.get('threads')} CPU threads",
                 fontsize=15, fontweight="bold", y=0.975)
    fig.text(0.5, 0.945,
             f"{m.get('host', '')}  |  {m.get('gpu', '')}  |  "
             f"PyTorch {m.get('software', {}).get('pytorch', '')}  |  "
             f"CUDA {m.get('software', {}).get('cuda', '')}  |  "
             f"OpenBLAS {m.get('software', {}).get('openblas', '')}  |  "
             "medians over repeated runs",
             ha="center", fontsize=9, color="#444444")
    fig.text(0.5, 0.012,
             "Tape: header-only C++20 engine; CPU GEMM via OpenBLAS, elementwise/CE via OpenMP; "
             "CUDA backend compiles kernels with NVRTC and dispatches GEMMs to cuBLAS. "
             "PyTorch host RSS includes its runtime; GPU memory is the peak allocated by each framework.",
             ha="center", fontsize=7.5, color="#666666")

    fig.savefig(a.out, dpi=170, facecolor="white")
    svg = a.out.rsplit(".", 1)[0] + ".svg"
    fig.savefig(svg, facecolor="white")
    print(f"saved {a.out} and {svg}")

    # Console summary
    print(f"{'impl':6} {'dev':5} {'dtype':5} {'ms':>7} {'fwd':>6} {'bwd':>6} {'opt':>6} "
          f"{'peakRSS':>8} {'devMB':>7} {'GFLOP/s':>8}")
    for d, t in groups:
        for i in IMPLS:
            r = agg[(i, d, t)]
            print(f"{i:6} {d:5} {t:5} {r['ms']:7.3f} {r['fwd']:6.3f} {r['bwd']:6.3f} "
                  f"{r['opt']:6.3f} {r['peak_rss']:8.1f} {r['device_peak']:7.1f} "
                  f"{TRAIN_GFLOPS/(r['ms']/1000.0):8.1f}")


if __name__ == "__main__":
    main()
