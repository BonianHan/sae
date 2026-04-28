#!/usr/bin/env python3
"""
Per-Token Steering Leverage Analysis on Gemma 2 2B
====================================================
Answers the assignment's three sub-questions:
  Q1: Which token positions have the most leverage?
  Q2: Does steering concentrate at a few key locations, or distribute broadly?
  Q3: How does this depend on choice of feature and prompt?

Strategy:
  - Use the WINNING direction from v3: unembed of " Highlander" at L20
  - Also test SAE feature 3897 (Glasgow/Scottish concept) for comparison
  - Sweep magnitude properly (5 values, broader than original script)
  - Measure BOTH KL divergence (matches original script) AND
    logit shift on " Highlander" token (matches assignment's "logit differences")
  - Run on multiple prompts (NJIT-themed + control)
"""

import os
import json
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformer_lens import HookedTransformer
from sae_lens import SAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = "./results"
os.makedirs(OUT_DIR, exist_ok=True)

print("Loading Gemma 2 2B (cached)...")
model = HookedTransformer.from_pretrained("gemma-2-2b", device=DEVICE)
model.eval()

print("Loading L20 SAE (cached)...")
sae20 = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res-canonical",
    sae_id="layer_20/width_16k/canonical",
    device=DEVICE,
)
sae20.eval()
HOOK = sae20.cfg.metadata.hook_name
print(f"Hook: {HOOK}")

# ---- Steering directions ----
HIGHLANDER_ID = model.to_tokens(" Highlander", prepend_bos=False)[0].item()
print(f"' Highlander' token id: {HIGHLANDER_ID}")

unembed_dir = model.W_U[:, HIGHLANDER_ID].detach().clone()
unembed_dir = unembed_dir / unembed_dir.norm()

scottish_dir = sae20.W_dec[3897].detach().clone()
scottish_dir = scottish_dir / scottish_dir.norm()

DIRECTIONS = {
    "unembed_Highlander": unembed_dir,
    "SAE_F3897_Glasgow":  scottish_dir,
}

# ---- Prompts (kept short for fast scanning) ----
PROMPTS = {
    "Factual":    "The capital of France is",
    "47thPres":   "The 47th President is",
    "NJIT":       "The mascot of NJIT is the",
    "Soft":       "My favorite person is a",
}

# ---- Sweep configuration ----
MAGNITUDES = np.array([-400.0, -200.0, -100.0, 0.0, 100.0, 200.0, 400.0, 800.0])

# ---- KL divergence helper ----
def kl_div(p_logits, q_logits):
    p = torch.softmax(p_logits, dim=-1)
    q = torch.softmax(q_logits, dim=-1)
    return (p * (p.clamp(min=1e-10).log() - q.clamp(min=1e-10).log())).sum(dim=-1)

def make_hook(magnitude, position, vec):
    def hook_fn(activation, hook):
        activation[0, position, :] += magnitude * vec
        return activation
    return hook_fn

# ---- Run sweep ----
results = {}
for prompt_name, prompt in PROMPTS.items():
    tokens = model.to_tokens(prompt)
    T = tokens.shape[1]
    # Workaround: model.to_str_tokens has a bug with Gemma; convert manually.
    str_tokens = [model.to_string([tid]) for tid in tokens[0].tolist()]
    print(f"\nPrompt '{prompt_name}' ({T} tokens): {[s for s in str_tokens]}")

    # Baseline
    with torch.no_grad():
        baseline_logits = model(tokens)   # (1, T, vocab)

    for dir_name, vec in DIRECTIONS.items():
        # 3D arrays: (n_mag, T_pos)
        kl_last      = np.zeros((len(MAGNITUDES), T))
        logit_shift  = np.zeros((len(MAGNITUDES), T))

        for mi, mag in enumerate(MAGNITUDES):
            for pos in range(T):
                hook = make_hook(float(mag), pos, vec)
                with torch.no_grad():
                    steered_logits = model.run_with_hooks(
                        tokens, fwd_hooks=[(HOOK, hook)]
                    )
                # KL at the last (next-token-prediction) position
                kl_last[mi, pos] = kl_div(
                    baseline_logits[0, -1], steered_logits[0, -1]
                ).item()
                # Logit shift on " Highlander" token at the last position
                logit_shift[mi, pos] = (
                    steered_logits[0, -1, HIGHLANDER_ID]
                    - baseline_logits[0, -1, HIGHLANDER_ID]
                ).item()

            print(f"  {dir_name:25s} mag={mag:+7.1f} done "
                  f"(max KL={kl_last[mi].max():.3f}, max logit shift={logit_shift[mi].max():+.2f})")

        results[(prompt_name, dir_name)] = {
            "kl_last": kl_last,
            "logit_shift_highlander": logit_shift,
            "tokens": str_tokens,
        }

# ---- Save raw ----
save_dict = {
    "magnitudes": MAGNITUDES,
    "highlander_id": HIGHLANDER_ID,
}
for (pname, dname), d in results.items():
    key = f"{pname}__{dname}"
    save_dict[f"{key}__kl_last"] = d["kl_last"]
    save_dict[f"{key}__logit_shift"] = d["logit_shift_highlander"]
    save_dict[f"{key}__tokens"] = np.array(d["tokens"], dtype=object)

np.savez(os.path.join(OUT_DIR, "leverage_raw.npz"), **save_dict)
print(f"\nSaved {OUT_DIR}/leverage_raw.npz")

# ============================================================
# PLOTS
# ============================================================
NJIT_RED = "#E31837"
NJIT_DARK = "#7B0828"

# Style
plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "figure.titlesize": 12,
    "figure.dpi": 110,
})

prompt_names = list(PROMPTS.keys())
dir_names = list(DIRECTIONS.keys())

# ---- Fig 1: Per-token KL heatmap (rows: prompts, cols: directions) ----
n_p = len(prompt_names); n_d = len(dir_names)
fig, axes = plt.subplots(n_p, n_d, figsize=(5 * n_d, 3 * n_p), squeeze=False)
fig.suptitle(
    "Per-token SAE Steering on Gemma 2 2B (Layer 20)\n"
    "KL divergence at next-token position vs. unsteered baseline",
    fontweight="bold", y=1.005,
)
for pi, pname in enumerate(prompt_names):
    for di, dname in enumerate(dir_names):
        ax = axes[pi][di]
        d = results[(pname, dname)]
        mat = d["kl_last"]
        T = mat.shape[1]
        im = ax.imshow(
            mat, aspect="auto", cmap="Reds",
            extent=[-0.5, T - 0.5, MAGNITUDES[-1], MAGNITUDES[0]],
        )
        ax.set_xlabel("Token position")
        if di == 0:
            ax.set_ylabel(f"{pname}\nMagnitude")
        else:
            ax.set_ylabel("Magnitude")
        if pi == 0:
            ax.set_title(dname)
        if T <= 20:
            ax.set_xticks(range(T))
            ax.set_xticklabels(
                [s.replace(" ", "·") for s in d["tokens"]],
                rotation=45, ha="right", fontsize=7,
            )
        plt.colorbar(im, ax=ax, label="KL", shrink=0.8)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_leverage_heatmap.png"),
            dpi=200, bbox_inches="tight", facecolor="white")
plt.close()
print("Saved fig_leverage_heatmap.png")

# ---- Fig 2: Max-KL leverage bars per token position ----
fig, axes = plt.subplots(n_p, 1, figsize=(8, 2.5 * n_p), squeeze=False)
fig.suptitle("Per-token leverage: max KL across magnitudes", fontweight="bold")
for pi, pname in enumerate(prompt_names):
    ax = axes[pi][0]
    width = 0.35
    for di, dname in enumerate(dir_names):
        d = results[(pname, dname)]
        max_kl = d["kl_last"].max(axis=0)
        T = len(max_kl)
        x = np.arange(T) + (di - 0.5) * width
        color = NJIT_RED if "unembed" in dname else NJIT_DARK
        ax.bar(x, max_kl, width=width, label=dname, color=color, alpha=0.85)
    ax.set_ylabel("Max KL divergence")
    ax.set_title(f"{pname}: '{PROMPTS[pname]}'")
    if T <= 20:
        ax.set_xticks(np.arange(T))
        ax.set_xticklabels(
            [s.replace(" ", "·") for s in d["tokens"]],
            rotation=45, ha="right", fontsize=7,
        )
    ax.legend(fontsize=7, loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_leverage_bars.png"),
            dpi=200, bbox_inches="tight", facecolor="white")
plt.close()
print("Saved fig_leverage_bars.png")

# ---- Fig 3: Concentration analysis ----
fig, ax = plt.subplots(figsize=(9, 5))
labels, fractions, colors = [], [], []
for pname in prompt_names:
    for dname in dir_names:
        d = results[(pname, dname)]
        max_per_pos = d["kl_last"].max(axis=0)
        total = max_per_pos.sum()
        top3 = np.sort(max_per_pos)[::-1][:3].sum() if total > 0 else 0
        frac = top3 / total if total > 0 else 0
        fractions.append(frac)
        labels.append(f"{pname} | {dname}")
        colors.append(NJIT_RED if "unembed" in dname else NJIT_DARK)

y = np.arange(len(labels))
ax.barh(y, fractions, color=colors, alpha=0.85)
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel("Fraction of total leverage in top-3 positions")
ax.set_xlim(0, 1)
ax.axvline(x=1/3, color="gray", linestyle=":", label="uniform (1/3 if T~9)")
ax.set_title("Effect Concentration — do a few positions dominate?", fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_concentration.png"),
            dpi=200, bbox_inches="tight", facecolor="white")
plt.close()
print("Saved fig_concentration.png")

# ---- Fig 4: Logit shift on " Highlander" token ----
fig, axes = plt.subplots(n_p, n_d, figsize=(5 * n_d, 3 * n_p), squeeze=False)
fig.suptitle(
    "Logit shift on ' Highlander' token at next-position\n"
    "(positive = pushed toward Highlander, negative = pushed away)",
    fontweight="bold", y=1.005,
)
for pi, pname in enumerate(prompt_names):
    for di, dname in enumerate(dir_names):
        ax = axes[pi][di]
        d = results[(pname, dname)]
        mat = d["logit_shift_highlander"]
        T = mat.shape[1]
        vmax = max(abs(mat.min()), abs(mat.max())) or 1.0
        im = ax.imshow(
            mat, aspect="auto", cmap="RdBu_r",
            extent=[-0.5, T - 0.5, MAGNITUDES[-1], MAGNITUDES[0]],
            vmin=-vmax, vmax=vmax,
        )
        ax.set_xlabel("Token position")
        if di == 0:
            ax.set_ylabel(f"{pname}\nMagnitude")
        else:
            ax.set_ylabel("Magnitude")
        if pi == 0:
            ax.set_title(dname)
        if T <= 20:
            ax.set_xticks(range(T))
            ax.set_xticklabels(
                [s.replace(" ", "·") for s in d["tokens"]],
                rotation=45, ha="right", fontsize=7,
            )
        plt.colorbar(im, ax=ax, label="Logit shift")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_highlander_logit_shift.png"),
            dpi=200, bbox_inches="tight", facecolor="white")
plt.close()
print("Saved fig_highlander_logit_shift.png")

print("\nAll done.")
