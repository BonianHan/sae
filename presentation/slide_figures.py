#!/usr/bin/env python3
"""
Slide-ready figures for Experiments A and B.

Reads:
    results/probe_summary.json
    results/steering_results.json

Writes:
    results/slide_a_killer.png       -- A's dramatic 2-row contrast (s2 vs s4)
    results/slide_a_summary.png      -- A's max-activation-per-sentence bar
    results/slide_b_president.png    -- B's top-10 probability bars (47th President prompt)
    results/slide_b_njit.png         -- B's top-10 probability bars (NJIT Highlanders prompt)
"""

import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Token classification for B
SCOTTISH_TOKENS = {
    "scottish", "scotland", "scot", "scots", "scotsman", "scotsmen",
    "glasgow", "edinburgh", "aberdeen", "dundee", "fife", "inverness",
    "highland", "highlands", "kilt", "kilts", "tartan", "bagpipe", "bagpipes",
    "clan", "clans", "snp", "celtic", "caledonia", "glas",
}
HIGHLANDER_TOKENS = {"highlander", "highlanders", "hlander"}

def classify(token_str):
    t = token_str.strip().lower()
    if any(t == s or t.startswith(s) for s in HIGHLANDER_TOKENS):
        return "highlander"
    if any(t == s or t.startswith(s) for s in SCOTTISH_TOKENS):
        return "scottish"
    return "neutral"

COLOR = {
    "highlander": "#dc2626",  # red
    "scottish":   "#2563eb",  # blue
    "neutral":    "#9ca3af",  # gray
}

# ============================================================
# Load data
# ============================================================
with open(os.path.join(RESULTS_DIR, "probe_summary.json")) as f:
    probe_data = json.load(f)
with open(os.path.join(RESULTS_DIR, "steering_results.json")) as f:
    steering_data = json.load(f)


# ============================================================
# FIGURE 1 — Experiment A killer contrast
# Two sentences: same word "Highlanders" inside vs. outside Scottish context.
# ============================================================
def find_probe(label):
    for p in probe_data["probes"]:
        if p["label"] == label:
            return p
    raise KeyError(label)

s_njit = find_probe("Highlanders + NJIT (1)")        # NJIT Highlanders won the game
s_scot = find_probe("Scotland (no Highlander)")      # Scottish clans lived in the Highlands

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.5))

# Top: NJIT-context sentence (feature silent)
tokens1 = [t.strip() if t.strip() else "<bos>" for t in s_njit["tokens"]]
acts1 = s_njit["acts"]
bars1 = ax1.bar(range(len(tokens1)), acts1, color="#9ca3af",
                edgecolor="black", linewidth=0.7)
# highlight the "Highlanders" bar (still 0 but mark it)
high_idx = [i for i, t in enumerate(tokens1) if "Highlanders" in t]
for i in high_idx:
    bars1[i].set_color("#dc2626")
    bars1[i].set_edgecolor("black")
ax1.set_xticks(range(len(tokens1)))
ax1.set_xticklabels(tokens1, fontsize=11)
ax1.set_ylabel("feat 3897\nactivation", fontsize=11)
ax1.set_title('"NJIT Highlanders won the game."   —   activation = 0 everywhere',
              fontsize=13, loc="left", color="#dc2626")
ax1.set_ylim(0, 100)
ax1.grid(axis="y", alpha=0.3)
# annotation arrow
if high_idx:
    i = high_idx[0]
    ax1.annotate(' "Highlanders" token\n  but feature silent',
                 xy=(i, 1), xytext=(i + 0.5, 35),
                 fontsize=11, color="#dc2626", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5))

# Bottom: Scottish-context sentence (feature loud)
tokens2 = [t.strip() if t.strip() else "<bos>" for t in s_scot["tokens"]]
acts2 = s_scot["acts"]
ax2.bar(range(len(tokens2)), acts2, color="#2563eb",
        edgecolor="black", linewidth=0.7)
ax2.set_xticks(range(len(tokens2)))
ax2.set_xticklabels(tokens2, fontsize=11)
ax2.set_ylabel("feat 3897\nactivation", fontsize=11)
ax2.set_title('"Scottish clans lived in the Highlands."   —   feature fires across the whole sentence',
              fontsize=13, loc="left", color="#2563eb")
ax2.set_ylim(0, 100)
ax2.grid(axis="y", alpha=0.3)

fig.suptitle('Feature 3897 encodes the SCOTTISH CONCEPT, not the word "Highlanders"',
             fontsize=14, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.95])
out1 = os.path.join(RESULTS_DIR, "slide_a_killer.png")
plt.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved {out1}")


# ============================================================
# FIGURE 2 — Experiment A summary
# Max activation per sentence, colored by category.
# ============================================================
labels = []
maxes = []
colors = []
sentence_full = []
category_colors = {
    "Highlanders + Scotland":     "#7c3aed",  # purple (both)
    "Highlanders + NJIT (1)":     "#dc2626",  # red (Highlanders + NJIT)
    "Highlanders + NJIT (2)":     "#dc2626",
    "Scotland (no Highlander)":   "#2563eb",  # blue (Scottish only)
    "NJIT (no Highlander)":       "#9ca3af",  # gray (control)
    "Scotland (clean)":           "#2563eb",  # blue
}
short_labels = {
    "Highlanders + Scotland":     "Highlanders\n+ Scotland",
    "Highlanders + NJIT (1)":     "NJIT Highlanders\nwon the game",
    "Highlanders + NJIT (2)":     "Highlanders bball\nteam at NJIT",
    "Scotland (no Highlander)":   "Scottish clans\n+ Highlands",
    "NJIT (no Highlander)":       "team played\nbball in Newark",
    "Scotland (clean)":           "Bagpipes + kilts\n+ Scotland",
}

for p in probe_data["probes"]:
    labels.append(short_labels[p["label"]])
    maxes.append(p["max_act"])
    colors.append(category_colors[p["label"]])

fig, ax = plt.subplots(figsize=(11, 5))
bars = ax.bar(range(len(labels)), maxes, color=colors, edgecolor="black", linewidth=0.8)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel("max feat 3897 activation", fontsize=11)
ax.set_title("Feature 3897 activates ONLY when Scottish concept is in the sentence",
             fontsize=13, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
ax.set_ylim(0, 100)
# Add value labels on top of bars
for bar, val in zip(bars, maxes):
    ax.text(bar.get_x() + bar.get_width()/2, val + 1.5, f"{val:.0f}",
            ha="center", fontsize=11, fontweight="bold")

# legend
import matplotlib.patches as mpatches
legend_handles = [
    mpatches.Patch(color="#2563eb", label="Scottish concept (no Highlanders)"),
    mpatches.Patch(color="#7c3aed", label="Highlanders + Scottish"),
    mpatches.Patch(color="#dc2626", label="Highlanders in NJIT context"),
    mpatches.Patch(color="#9ca3af", label="No Highlanders, no Scottish"),
]
ax.legend(handles=legend_handles, loc="upper right", fontsize=10, framealpha=0.9)
plt.tight_layout()
out2 = os.path.join(RESULTS_DIR, "slide_a_summary.png")
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved {out2}")


# ============================================================
# FIGURE 3 & 4 — Experiment B top-10 token probabilities
# Three columns: baseline, W_U, SAE. Color = category.
# ============================================================
def plot_b_topk(ptype, out_name, title):
    row = next(r for r in steering_data if r["ptype"] == ptype)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.5), sharex=True)

    panels = [
        ("Baseline",                              row["baseline"]["topk"],            "#374151"),
        (f"W_U[Highlander] mag={row['wu_mag']}",  row["W_U_Highlander"]["topk"],      "#dc2626"),
        (f"SAE[3897] mag={row['sae_mag']}",       row["SAE_3897"]["topk"],            "#2563eb"),
    ]
    for ax, (header, topk, header_color) in zip(axes, panels):
        labels = [t["token"] for t in topk]
        probs  = [t["prob"] for t in topk]
        cats   = [classify(t["token"]) for t in topk]
        bar_colors = [COLOR[c] for c in cats]

        y = np.arange(len(labels))[::-1]
        ax.barh(y, probs, color=bar_colors, edgecolor="black", linewidth=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels([repr(l) for l in labels], fontsize=10, family="monospace")
        ax.set_title(header, fontsize=12, fontweight="bold", color=header_color)
        ax.set_xlim(0, max(0.05, max(probs) * 1.15))
        ax.grid(axis="x", alpha=0.3)
        # add prob text
        for yi, p in zip(y, probs):
            ax.text(p + max(probs) * 0.02, yi, f"{p:.3f}",
                    va="center", fontsize=9)
        ax.set_xlabel("probability", fontsize=10)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.text(0.5, 0.945,
             "Red = Highlander variants, Blue = Scottish concept cluster, Gray = neutral",
             ha="center", fontsize=10, style="italic", color="#4b5563")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = os.path.join(RESULTS_DIR, out_name)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")

plot_b_topk(
    "persistence",
    "slide_b_president.png",
    'Top-10 next-token probabilities — "The 47th President of the United States is..."',
)
plot_b_topk(
    "semantic_target",
    "slide_b_njit.png",
    'Top-10 next-token probabilities — "NJIT Highlanders are known for..."',
)


# ============================================================
# FIGURE 5 — Experiment A 3×2 BAR CHART grid (5 sentences)
# Bar chart per sentence, shared Y scale so bar heights are comparable.
# Bottom-right cell empty (5 sentences fit in 6 slots).
# ============================================================
SENTENCE_LABELS = [
    "Highlanders + Scotland",     # S1
    "Highlanders + NJIT (1)",     # S2
    "Highlanders + NJIT (2)",     # S3
    "Scotland (no Highlander)",   # S4
    "NJIT (no Highlander)",       # S5
]

# Shared color scale: blue for Scottish-firing, red for Highlanders+NJIT, gray for control
SENT_COLOR = {
    "Highlanders + Scotland":     "#7c3aed",  # purple (mixed)
    "Highlanders + NJIT (1)":     "#dc2626",  # red (Highlanders+NJIT, silent)
    "Highlanders + NJIT (2)":     "#dc2626",  # red
    "Scotland (no Highlander)":   "#2563eb",  # blue (Scottish only, loud)
    "NJIT (no Highlander)":       "#9ca3af",  # gray (control, silent)
}

# Shared Y scale across all panels
all_acts = []
for label in SENTENCE_LABELS:
    all_acts.extend(find_probe(label)["acts"])
y_max = max(all_acts) * 1.18

n_p, n_d = 3, 2
fig, axes = plt.subplots(n_p, n_d, figsize=(5 * n_d, 3 * n_p), squeeze=False)
fig.suptitle(
    "Feature 3897 activation per token across 5 probe sentences\n"
    "(Gemma 2 2B, Layer 20, SAE encoder — read-out, no intervention)",
    fontweight="bold", y=1.005,
)

for idx, label in enumerate(SENTENCE_LABELS):
    pi, pj = idx // n_d, idx % n_d
    ax = axes[pi][pj]
    p = find_probe(label)
    tokens = [t if t.strip() else "<bos>" for t in p["tokens"]]
    acts = p["acts"]
    T = len(tokens)
    color = SENT_COLOR[label]

    bars = ax.bar(range(T), acts, color=color,
                  edgecolor="black", linewidth=0.6, alpha=0.85)
    ax.set_xlabel("Token position")
    if pj == 0:
        ax.set_ylabel("feat 3897 activation")
    ax.set_title(p["prompt"], fontsize=10, color=color, fontweight="bold")
    ax.set_xticks(range(T))
    ax.set_xticklabels([s.replace(" ", "·") for s in tokens],
                       rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0, y_max)
    ax.grid(axis="y", alpha=0.3)

    # Value labels on top of bars
    for bar, val in zip(bars, acts):
        if val > 0.5:
            ax.text(bar.get_x() + bar.get_width()/2, val + y_max * 0.015,
                    f"{val:.0f}", ha="center", fontsize=8, fontweight="bold")

# Hide unused 6th panel
axes[2][1].axis("off")

plt.tight_layout()
out_grid = os.path.join(RESULTS_DIR, "slide_a_grid.png")
plt.savefig(out_grid, dpi=200, bbox_inches="tight", facecolor="white")
plt.close()
print(f"Saved {out_grid}")

print("\nDone.")
