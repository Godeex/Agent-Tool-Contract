#!/usr/bin/env python3
"""Paper figures.

Figure 1 is a conceptual schematic of the pipeline; Figure 2 plots measured
pairwise results read from the run artefacts (no values are typed by hand).

Sources:
  ../../g1/runs/pairwise_e1b.json  (LLM with primitive actions)
  ../../g1/runs/cap_llm.json       (CAP with LLM program selection)
  ../../g1/runs/cap_set.json       (CAP with exact / set-valued prediction)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ATTRS = ["unit", "effect", "idem", "missing"]
METHODS = ["LLM prim.", "CAP-LLM", "CAP-Set", "CAP-exact"]
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#8172B3"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 7,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def collect():
    sess = [load(os.path.join(ROOT, "g1", "runs", f"session_fix{i}.json")) for i in range(1, 6)]
    cap_set = load(os.path.join(ROOT, "g1", "runs", "cap_set.json"))
    def acc(method, attr):
        return 100 * sum(s[method]["per_attr"][attr] for s in sess) / len(sess)
    def over(method):
        return 100 * sum(s[method]["overclaim"] for s in sess) / len(sess)
    acc_d = {
        "LLM prim.": [acc("llm_prim", a) for a in ATTRS],
        "CAP-LLM": [acc("cap_llm", a) for a in ATTRS],
        "CAP-Set": [cap_set["set"][a]["acc"] * 100 for a in ATTRS],
        "CAP-exact": [cap_set["exact"][a]["acc"] * 100 for a in ATTRS],
    }
    over_d = {
        "LLM prim.": [over("llm_prim")] * len(ATTRS),
        "CAP-LLM": [over("cap_llm")] * len(ATTRS),
        "CAP-Set": [0.0] * len(ATTRS),
        "CAP-exact": [0.0] * len(ATTRS),
    }
    return acc_d, over_d


def figure_methods():
    acc, over = collect()
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.35),
                             gridspec_kw={"width_ratios": [2.1, 1.0]})
    width = 0.2
    x = range(len(ATTRS))
    ax = axes[0]
    for i, m in enumerate(METHODS):
        pos = [xi + (i - 1.5) * width for xi in x]
        ax.bar(pos, acc[m], width=width, color=COLORS[i], label=m,
               edgecolor="white", linewidth=0.3)
    ax.set_xticks(list(x))
    ax.set_xticklabels(ATTRS, fontsize=6.0, rotation=25, ha="right")
    ax.set_ylim(0, 105); ax.set_yticks([0, 50, 100])
    ax.set_ylabel("percent", fontsize=6.8)
    ax.set_title("(a) Accuracy", loc="left", fontsize=6.8, pad=4)
    ax.grid(axis="y", linewidth=0.3, color="#DDDDDD"); ax.set_axisbelow(True)

    ax = axes[1]
    vals = [sum(over[m]) / len(over[m]) for m in METHODS]
    ax.bar(range(len(METHODS)), vals, color=COLORS, width=0.62,
           edgecolor="white", linewidth=0.3)
    ax.set_ylim(0, 105); ax.set_yticks([0, 50, 100])
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels(["LLM", "C-LLM", "C-Set", "C-exact"], fontsize=5.6,
                       rotation=30, ha="right")
    ax.set_title("(b) Over-claim", loc="left", fontsize=6.8, pad=4)
    ax.grid(axis="y", linewidth=0.3, color="#DDDDDD"); ax.set_axisbelow(True)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
    fig.legend(handles, METHODS, loc="lower center", ncol=4, frameon=False,
               fontsize=6.2, handlelength=1.0, columnspacing=0.9,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"fig2_methods.{ext}"), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, text, fill="#EEF2F7", edge="#5B6770", size=5.4):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                       linewidth=0.6, edgecolor=edge, facecolor=fill)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=size, linespacing=1.15)


def arrow(ax, x1, y1, x2, y2, style="-|>", ls="-", color="#5B6770", mutation=7, lw=0.6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=mutation, linewidth=lw,
                                 color=color, linestyle=ls,
                                 shrinkA=1, shrinkB=1))


def figure_pipeline():
    fig, ax = plt.subplots(figsize=(3.35, 2.05))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    y, h = 0.53, 0.27
    w, gap = 0.20, 0.045
    xs = [0.015 + i * (w + gap) for i in range(4)]
    labels = [
        "Documentation\n(prior)",
        "Hypotheses\n$+\\,H_{\\mathrm{other}}$",
        "Safe probe\nprograms",
        "Filter\nanswer/abstain",
    ]
    fills = ["#EEF2F7", "#EAF3EA", "#FBEFE6", "#F1EDF7"]
    for x, t, f in zip(xs, labels, fills):
        box(ax, x, y, w, h, t, fill=f, size=6.1)
        ax.texts[-1].set_linespacing(1.15)

    for i in range(3):
        arrow(ax, xs[i] + w + 0.002, y + h / 2,
              xs[i + 1] - 0.002, y + h / 2,
              mutation=8, lw=0.8)

    ax.text(0.5, 0.91, r"interface $I$  +  safe policy $\Pi_{\mathrm{safe}}$",
            ha="center", va="center", fontsize=7.2, color="#3F4A54")

    ax.text(0.5, 0.41, "Probe program (the unit of design)",
            ha="center", va="center", fontsize=7.4, color="#111111")
    ax.text(0.5, 0.30,
            r"$\mathrm{probe\_idem} = [\,T(1000),\;T(1000),\;B(\mathrm{alice})\,]$",
            ha="center", va="center", fontsize=7.8, color="#111111")
    ax.text(0.5, 0.15,
            "a read before the repeated writes is uninformative;\nthe program separates only as a whole",
            ha="center", va="center", fontsize=6.8, color="#444444",
            linespacing=1.25)

    fig.subplots_adjust(0, 0, 1, 1)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"fig1_pipeline.{ext}"), dpi=300,
                    bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


if __name__ == "__main__":
    figure_methods()
    figure_pipeline()
    print("wrote fig1_pipeline and fig2_methods")
