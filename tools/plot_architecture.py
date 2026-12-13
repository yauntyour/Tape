#!/usr/bin/env python
"""Render the Tape architecture diagram (PNG + SVG)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

W, H = 16.0, 9.0
fig, ax = plt.subplots(figsize=(W, H), dpi=150)
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

C_DSL = "#e8f0fe"
C_ENG = "#fff4e6"
C_CPU = "#e6f4ea"
C_GPU = "#e3f0fb"
C_OPT = "#fdecea"
C_MOE = "#eef7ee"
C_TEXT = "#1f2937"
C_MUTED = "#556070"
C_EDGE = "#8fa0b3"
fig.patch.set_facecolor("white")


def box(x, y, w, h, title, lines=(), fc="#ffffff", ec="#c9d2df", fs=9.2, tfs=11.5,
        align="center"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                       linewidth=1.3, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    tx = x + w / 2 if align == "center" else x + 0.16
    ha = "center" if align == "center" else "left"
    ax.text(tx, y + h - 0.22, title, ha=ha, va="top", fontsize=tfs,
            fontweight="bold", color=C_TEXT, zorder=3)
    for i, ln in enumerate(lines):
        ax.text(tx, y + h - 0.55 - i * 0.25, ln, ha=ha, va="top", fontsize=fs,
                color=C_MUTED, zorder=3)


def arrow(x1, y1, x2, y2, label=None, lx=0.08, ly=0.0, color=C_EDGE, lw=1.4):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                mutation_scale=14, linewidth=lw, color=color,
                                zorder=1, shrinkA=2, shrinkB=2))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=8.2,
                color=C_MUTED, ha="left", va="center", zorder=4)


ax.text(W / 2, H - 0.40, "Tape: a TensorN-based compute-graph engine", ha="center",
        fontsize=19, fontweight="bold", color=C_TEXT)
ax.text(W / 2, H - 0.76, "C++26 tensor-flow DSL  ·  zero-copy operator descriptors  ·  "
        "Eager / Async / Hybrid execution  ·  native CUDA backend",
        ha="center", fontsize=10, color=C_MUTED)

# ---------------------------------------------------------------- DSL layer
box(0.6, 6.95, 14.8, 1.02,
    "Tensor-flow DSL  —  the same graph for compile-time and runtime construction",
    ["auto h1 = x | flow::linear(\"W1\", \"b1\") | flow::silu;",
     "auto h2 = h1 | flow::linear(\"W2\", \"b2\") | flow::silu;",
     "auto loss = flow::ce_head<float>(h2, tape.var(\"W3\"), targets, 1024);"],
    fc=C_DSL, align="left", fs=9.0, tfs=11.0)
arrow(8.0, 6.95, 8.0, 6.60, "appends op<T> records", lx=0.10, ly=0.0)

# ------------------------------------------------------------- engine layer
box(0.6, 4.35, 14.8, 2.25,
    "Tape<T>  —  one tensor table, one operator table, one gradient cache", (),
    fc=C_ENG, tfs=12.0)

box(0.9, 4.62, 4.30, 1.62, "Tensor table (hash map)", [
    "parameters · activations · inputs",
    "gradient buffers reused by name+shape",
    "host-resident TensorN tensors",
    "device mirrors only when CUDA is on",
], fs=8.7, tfs=10.5)
box(5.50, 4.62, 4.55, 1.62, "Operator table (hash map)", [
    "op<T>: name · kind · in/out names",
    "zero-copy in/out + gin/gout spans",
    "fw / bw function pointers · cache",
    "min_dtype → compute_dtype (BF16 | FP32)",
], fs=8.7, tfs=10.5)
box(10.35, 4.62, 4.75, 1.62, "Scheduler / DataflowPool", [
    "Eager: straight line, ≈ hand-written C++",
    "Async: DAG discovery + worker pool",
    "Hybrid: async GPU + one OpenMP CPU op",
    "per-gradient-buffer lock set",
], fs=8.7, tfs=10.5)

# ------------------------------------------------------------ backend layer
box(0.6, 0.80, 3.45, 1.62, "CPU backend", [
    "OpenBLAS GEMM",
    "OpenMP + SIMD elementwise / CE",
    "vectorized AdamW / SGD",
], fc=C_CPU, fs=8.8, tfs=10.8)
box(4.25, 0.80, 4.15, 1.62, "CUDA backend (native)", [
    "NVRTC compiles kernels at runtime",
    "driver API + cuBLAS, one async stream",
    "device mirrors, lazy H2D / D2H",
    "BF16 rounding matches CPU autocast",
], fc=C_GPU, fs=8.8, tfs=10.8)
box(8.60, 0.80, 3.35, 1.62, "Optimizer", [
    "FP32 master / grad / m / v",
    "AdamW · SGD · custom step hook",
    "config hash · clip · weight version",
], fc=C_OPT, fs=8.8, tfs=10.8)
box(12.15, 0.80, 3.25, 1.62, "MoE / attention", [
    "dispatch → stack → grouped_linear",
    "GLA / GDN / KDA / DeltaNet",
    "Retention / FCDA",
], fc=C_MOE, fs=8.8, tfs=10.8)

# engine -> backends
arrow(2.30, 4.35, 2.30, 2.42, "fw / bw fn ptrs", lx=0.10)
arrow(6.35, 4.35, 6.35, 2.42, "cuda_fw / cuda_bw", lx=0.10)
arrow(10.25, 4.35, 10.25, 2.42, "grads + masters", lx=0.10)
arrow(13.75, 4.35, 13.75, 2.42, "grad routing", lx=0.10)

ax.text(W / 2, 0.34,
        "BF16 compute + FP32 master weights  ·  chunked CE (logits are never materialised)  ·  "
        "gradient memory reuse  ·  versioned weight cache  ·  same recorded graph for every policy",
        ha="center", fontsize=8.6, color="#44546a", style="italic")

fig.savefig("example/architecture.png", dpi=170, facecolor="white", bbox_inches="tight")
fig.savefig("example/architecture.svg", facecolor="white", bbox_inches="tight")
print("saved example/architecture.png and example/architecture.svg")
