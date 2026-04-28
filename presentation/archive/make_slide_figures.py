#!/usr/bin/env python3
"""
Slide-ready figures from v4 demo gallery.
Generates:
  - fig_demo_gallery.png  : grid of best NJIT/fact prompts before/after
  - fig_magnitude_strip.png : color-coded magnitude gradient for one prompt
"""

import json
import os
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_DIR = "./results"
NJIT_RED = "#E31837"
NJIT_DARK = "#7B0828"
GRAY = "#444444"

with open(os.path.join(OUT_DIR, "demo_table.json")) as f:
    data = json.load(f)

by_prompt = {r["prompt"]: r for r in data}


def wrap(text, width=70):
    return "\n".join(textwrap.wrap(text.strip(), width=width)) or " "


# ============================================================
# Figure 1: Demo gallery — 6 highlight prompts, baseline vs Recipe A vs Recipe B
# ============================================================
HIGHLIGHTS = [
    ("Welcome to Newark, home of the",                          "NJIT"),
    ("The most legendary figure in NJIT history is the",        "NJIT"),
    ("The 47th President of the United States is",              "FACT"),
    ("Albert Einstein is famous for discovering",               "FACT"),
    ("The largest planet in the solar system is",               "FACT"),
    ("The meaning of life is",                                  "FACT"),
]

n = len(HIGHLIGHTS)
fig, axes = plt.subplots(n, 1, figsize=(13, 1.6 * n))

fig.suptitle(
    "Steering Gemma 2 2B with NJIT Highlander — Recipe A (unembed) vs Recipe B (SAE F3897)",
    fontsize=14, fontweight="bold", y=1.005, color=NJIT_DARK,
)

for i, (prompt, _cat) in enumerate(HIGHLIGHTS):
    ax = axes[i]
    ax.axis("off")
    r = by_prompt[prompt]
    base = r["outputs"]["baseline"]
    rec_a = r["outputs"]["unembed_mag200"]
    rec_b = r["outputs"]["sae3897_mag1000"]

    ax.text(0.0, 1.05, f"PROMPT: \"{prompt}\"", fontsize=10, fontweight="bold",
            color=GRAY, transform=ax.transAxes, va="top")
    ax.text(0.0, 0.78, "BASELINE:", fontsize=8, fontweight="bold", color="black",
            transform=ax.transAxes, va="top")
    ax.text(0.10, 0.78, wrap(base, 105), fontsize=9, color="black",
            transform=ax.transAxes, va="top", family="monospace")
    ax.text(0.0, 0.48, "RECIPE A:", fontsize=8, fontweight="bold", color=NJIT_RED,
            transform=ax.transAxes, va="top")
    ax.text(0.10, 0.48, wrap(rec_a, 105), fontsize=9, color=NJIT_RED,
            transform=ax.transAxes, va="top", family="monospace")
    ax.text(0.0, 0.18, "RECIPE B:", fontsize=8, fontweight="bold", color=NJIT_DARK,
            transform=ax.transAxes, va="top")
    ax.text(0.10, 0.18, wrap(rec_b, 105), fontsize=9, color=NJIT_DARK,
            transform=ax.transAxes, va="top", family="monospace")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_demo_gallery.png"),
            dpi=180, bbox_inches="tight", facecolor="white")
plt.close()
print("Saved fig_demo_gallery.png")

# ============================================================
# Figure 2: Magnitude gradient strip — one prompt, all magnitudes
# ============================================================
strip_prompt = "The 47th President of the United States is"
r = by_prompt[strip_prompt]
labels_outs = [
    ("mag = 0\n(baseline)",            r["outputs"]["baseline"],         "#FFFFFF"),
    ("mag = 100",                       r["outputs"]["unembed_mag100"],  "#FCE4E8"),
    ("mag = 200\n(sweet spot)",         r["outputs"]["unembed_mag200"],  "#F8B4BD"),
    ("mag = 400",                       r["outputs"]["unembed_mag400"],  "#E31837"),
    ("Recipe B\nmag = 1000",            r["outputs"]["sae3897_mag1000"], "#7B0828"),
]

fig, axes = plt.subplots(len(labels_outs), 1, figsize=(13, 1.0 * len(labels_outs)))
fig.suptitle(
    f"Magnitude Gradient: \"{strip_prompt}\"",
    fontsize=13, fontweight="bold", color=NJIT_DARK,
)

for i, (label, output, color) in enumerate(labels_outs):
    ax = axes[i]
    ax.axis("off")
    ax.add_patch(FancyBboxPatch(
        (0.0, 0.05), 1.0, 0.9,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=color, edgecolor=GRAY, linewidth=0.8,
        transform=ax.transAxes,
    ))
    text_color = "white" if color in ("#E31837", "#7B0828") else "black"
    ax.text(0.02, 0.5, label, fontsize=10, fontweight="bold",
            color=text_color, transform=ax.transAxes, va="center")
    ax.text(0.20, 0.5, wrap(output, 110), fontsize=9.5,
            color=text_color, transform=ax.transAxes, va="center",
            family="monospace")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_magnitude_strip.png"),
            dpi=180, bbox_inches="tight", facecolor="white")
plt.close()
print("Saved fig_magnitude_strip.png")

print("Done.")
