#!/usr/bin/env python3
"""
Per-Token SAE Steering Experiment on GPT-2-small
=================================================
Run on HPC with GPU. Produces 3 publication-quality figures + a results .npz file.

Usage:
    pip install transformer-lens sae-lens torch matplotlib numpy
    python run_steering.py

Outputs (saved to ./results/):
    fig1_heatmaps.png       - Steering heatmaps (position × magnitude → KL div)
    fig2_leverage.png        - Max leverage by token position
    fig3_concentration.png   - Effect concentration analysis
    raw_results.npz          - Raw numpy arrays for further analysis
"""

import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformer_lens import HookedTransformer
from sae_lens import SAE

# ============================================================
# CONFIG — tweak these as needed
# ============================================================
MODEL_NAME = "gpt2-small"  # TransformerLens name for GPT-2 (124M)
SAE_RELEASE = "gpt2-small-res-jb"  # Joseph Bloom's residual stream SAEs
SAE_ID = "blocks.7.hook_resid_pre"  # Layer 7 residual stream SAE (mid-network)
HOOK_POINT = "blocks.7.hook_resid_pre"  # Must match SAE_ID

# Prompts to test (diverse structures)
PROMPTS = {
    "Factual": "The capital of France is Paris, and the capital of Germany is",
    "Narrative": "Once upon a time, a young girl wandered deep into the forest and",
    "Code-like": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(",
    "Repetitive": "The cat sat on the mat. The cat sat on the mat. The cat",
}

# Feature indices to test — we'll pick the top-k most active features on the prompts
NUM_FEATURES = 5  # How many SAE features to test
MAGNITUDES = np.linspace(-5.0, 5.0, 31)  # Steering magnitude sweep
STEER_LAYER = 7  # Layer to steer at (should match SAE)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = "./results"
os.makedirs(OUT_DIR, exist_ok=True)

print(f"Device: {DEVICE}")

# ============================================================
# 1. LOAD MODEL & SAE
# ============================================================
print("Loading model...")
model = HookedTransformer.from_pretrained(MODEL_NAME, device=DEVICE)
model.eval()

print("Loading SAE...")
sae, cfg_dict, sparsity = SAE.from_pretrained(
    release=SAE_RELEASE,
    sae_id=SAE_ID,
    device=DEVICE,
)
sae.eval()

# ============================================================
# 2. FIND INTERESTING FEATURES (top-activated on our prompts)
# ============================================================
print("Finding top-activated SAE features across prompts...")

feature_activations = torch.zeros(sae.cfg.d_sae, device=DEVICE)

for pname, prompt in PROMPTS.items():
    tokens = model.to_tokens(prompt)  # (1, T)
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens)
    residual = cache[HOOK_POINT]  # (1, T, d_model)
    # Encode through SAE to get feature activations
    sae_acts = sae.encode(residual.squeeze(0))  # (T, d_sae)
    # Sum activations across positions
    feature_activations += sae_acts.sum(dim=0)

# Pick top-k features by total activation
top_feature_indices = torch.topk(feature_activations, NUM_FEATURES).indices.cpu().numpy()
print(f"Selected feature indices: {top_feature_indices}")

# Extract feature directions (decoder columns)
# In SAELens, decoder weight matrix: (d_sae, d_model) — each row is a feature direction
feature_directions = {}
for idx in top_feature_indices:
    direction = sae.W_dec[idx].detach().clone()  # (d_model,)
    direction = direction / direction.norm()  # Normalize
    feature_directions[f"Feature {idx}"] = direction

# ============================================================
# 3. PER-TOKEN STEERING EXPERIMENT
# ============================================================
print("Running per-token steering sweep...")


def kl_divergence(p_logits, q_logits):
    """KL(softmax(p) || softmax(q)) — computed numerically stably."""
    p = torch.softmax(p_logits, dim=-1)
    q = torch.softmax(q_logits, dim=-1)
    return (p * (p.clamp(min=1e-10).log() - q.clamp(min=1e-10).log())).sum(dim=-1)


def run_steered_forward(model, tokens, hook_point, steer_pos, steer_vec, magnitude):
    """Run model with a steering vector added at one token position."""

    def steering_hook(activation, hook):
        # activation shape: (1, T, d_model)
        activation[0, steer_pos, :] += magnitude * steer_vec
        return activation

    with torch.no_grad():
        logits = model.run_with_hooks(
            tokens,
            fwd_hooks=[(hook_point, steering_hook)],
        )
    return logits  # (1, T, vocab_size)


results = {}

for pname, prompt in PROMPTS.items():
    tokens = model.to_tokens(prompt)  # (1, T)
    T = tokens.shape[1]
    print(f"\n  Prompt: '{pname}' ({T} tokens)")

    # Baseline (unsteered)
    with torch.no_grad():
        logits_base = model(tokens)  # (1, T, vocab)

    for fname, fvec in feature_directions.items():
        print(f"    Feature: {fname}")

        # Effect matrix: (num_magnitudes, num_positions)
        # We measure effect on ALL output positions (not just the last)
        # Store KL div at the last position for the main analysis
        effect_last = np.zeros((len(MAGNITUDES), T))
        # Also store mean KL across all positions
        effect_mean = np.zeros((len(MAGNITUDES), T))
        # Also store top-1 logit shift at last position
        logit_shift = np.zeros((len(MAGNITUDES), T))

        for mi, mag in enumerate(MAGNITUDES):
            for pos in range(T):
                logits_steered = run_steered_forward(
                    model, tokens, HOOK_POINT, pos, fvec, mag
                )

                # KL divergence at last position
                kl_last = kl_divergence(
                    logits_base[0, -1], logits_steered[0, -1]
                ).item()
                effect_last[mi, pos] = kl_last

                # Mean KL across all positions
                kl_all = kl_divergence(
                    logits_base[0], logits_steered[0]
                )  # (T,)
                effect_mean[mi, pos] = kl_all.mean().item()

                # Top-1 logit shift at last position
                shift = (
                    logits_steered[0, -1, logits_base[0, -1].argmax()]
                    - logits_base[0, -1, logits_base[0, -1].argmax()]
                ).item()
                logit_shift[mi, pos] = shift

        results[(pname, fname)] = {
            "effect_last": effect_last,
            "effect_mean": effect_mean,
            "logit_shift": logit_shift,
        }

# ============================================================
# 4. SAVE RAW RESULTS
# ============================================================
save_dict = {}
for (pname, fname), data in results.items():
    key = f"{pname}__{fname}".replace(" ", "_")
    for metric, arr in data.items():
        save_dict[f"{key}__{metric}"] = arr

save_dict["magnitudes"] = MAGNITUDES
save_dict["feature_indices"] = top_feature_indices
save_dict["prompt_names"] = list(PROMPTS.keys())
save_dict["prompt_texts"] = list(PROMPTS.values())

np.savez(os.path.join(OUT_DIR, "raw_results.npz"), **save_dict)
print(f"\nRaw results saved to {OUT_DIR}/raw_results.npz")

# ============================================================
# 5. GENERATE PLOTS
# ============================================================
print("Generating plots...")

prompt_names = list(PROMPTS.keys())
feature_names = list(feature_directions.keys())

# --- Figure 1: Heatmaps ---
n_prompts = len(prompt_names)
n_features = min(3, len(feature_names))  # Show top 3 features
fig, axes = plt.subplots(n_prompts, n_features, figsize=(5 * n_features, 3.5 * n_prompts))
if n_prompts == 1:
    axes = axes[np.newaxis, :]
if n_features == 1:
    axes = axes[:, np.newaxis]

fig.suptitle(
    "Per-Token SAE Steering on GPT-2-small (Layer 7)\n"
    "KL Divergence from Unsteered Output at Last Position",
    fontsize=13, fontweight="bold", y=1.02,
)

for pi, pname in enumerate(prompt_names):
    tokens = model.to_tokens(PROMPTS[pname])
    T = tokens.shape[1]
    str_tokens = model.to_str_tokens(PROMPTS[pname])

    for fi in range(n_features):
        fname = feature_names[fi]
        ax = axes[pi][fi]
        mat = results[(pname, fname)]["effect_last"]

        im = ax.imshow(
            mat, aspect="auto", cmap="YlOrRd",
            extent=[-0.5, T - 0.5, MAGNITUDES[-1], MAGNITUDES[0]],
        )
        ax.set_xlabel("Token position", fontsize=9)
        if fi == 0:
            ax.set_ylabel(f"{pname}\nMagnitude", fontsize=9)
        else:
            ax.set_ylabel("Magnitude", fontsize=9)
        if pi == 0:
            ax.set_title(fname, fontsize=10)

        # Show token labels on x-axis (rotated)
        if T <= 20:
            ax.set_xticks(range(T))
            ax.set_xticklabels(
                [s.replace(" ", "·") for s in str_tokens],
                rotation=45, ha="right", fontsize=6,
            )

        plt.colorbar(im, ax=ax, label="KL div", shrink=0.8)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig1_heatmaps.png"), dpi=200, bbox_inches="tight")
plt.close()
print("  Saved fig1_heatmaps.png")

# --- Figure 2: Leverage by position ---
fig, axes = plt.subplots(1, n_prompts, figsize=(4.5 * n_prompts, 4))
if n_prompts == 1:
    axes = [axes]

fig.suptitle(
    "Steering Leverage by Token Position (Max KL Across Magnitudes)",
    fontsize=12, fontweight="bold",
)

bar_width = 0.8 / n_features
colors_list = plt.cm.Set2(np.linspace(0, 1, n_features))

for pi, pname in enumerate(prompt_names):
    ax = axes[pi]
    tokens = model.to_tokens(PROMPTS[pname])
    T = tokens.shape[1]
    str_tokens = model.to_str_tokens(PROMPTS[pname])

    for fi, fname in enumerate(feature_names[:n_features]):
        mat = results[(pname, fname)]["effect_last"]
        max_effect = mat.max(axis=0)
        positions = np.arange(T) + fi * bar_width - (n_features - 1) * bar_width / 2
        ax.bar(positions, max_effect, width=bar_width, label=fname,
               alpha=0.85, color=colors_list[fi])

    ax.set_xlabel("Token position")
    ax.set_ylabel("Max KL divergence")
    ax.set_title(pname, fontsize=10)
    if T <= 20:
        ax.set_xticks(range(T))
        ax.set_xticklabels(
            [s.replace(" ", "·") for s in str_tokens],
            rotation=45, ha="right", fontsize=6,
        )
    if pi == 0:
        ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig2_leverage.png"), dpi=200, bbox_inches="tight")
plt.close()
print("  Saved fig2_leverage.png")

# --- Figure 3: Concentration ---
fig, ax = plt.subplots(figsize=(9, 5))
concentration_data = []
labels = []

for pname in prompt_names:
    tokens = model.to_tokens(PROMPTS[pname])
    T = tokens.shape[1]
    for fname in feature_names[:n_features]:
        mat = results[(pname, fname)]["effect_last"]
        max_effects = mat.max(axis=0)
        total = max_effects.sum()
        if total > 0:
            dist = np.sort(max_effects)[::-1]
            top3_frac = dist[:3].sum() / total
        else:
            top3_frac = 0
        concentration_data.append(top3_frac)
        labels.append(f"{pname} + {fname}")

bar_colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(concentration_data)))
ax.barh(range(len(concentration_data)), concentration_data, color=bar_colors)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel("Fraction of total effect in top-3 positions")
ax.set_title("Effect Concentration: Do a Few Positions Dominate?", fontweight="bold")
ax.axvline(x=0.5, color="red", linestyle="--", alpha=0.5, label="50% threshold")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig3_concentration.png"), dpi=200, bbox_inches="tight")
plt.close()
print("  Saved fig3_concentration.png")

# --- Figure 4 (BONUS): Logit shift heatmap for one prompt ---
fig, axes = plt.subplots(1, n_features, figsize=(5 * n_features, 4))
if n_features == 1:
    axes = [axes]

pname0 = prompt_names[0]
tokens = model.to_tokens(PROMPTS[pname0])
T = tokens.shape[1]
str_tokens = model.to_str_tokens(PROMPTS[pname0])

fig.suptitle(
    f"Top-1 Logit Shift at Last Position — '{pname0}' Prompt",
    fontsize=12, fontweight="bold",
)

for fi, fname in enumerate(feature_names[:n_features]):
    ax = axes[fi]
    mat = results[(pname0, fname)]["logit_shift"]
    vmax = max(abs(mat.min()), abs(mat.max())) or 1.0
    im = ax.imshow(
        mat, aspect="auto", cmap="RdBu_r",
        extent=[-0.5, T - 0.5, MAGNITUDES[-1], MAGNITUDES[0]],
        vmin=-vmax, vmax=vmax,
    )
    ax.set_title(fname, fontsize=10)
    ax.set_xlabel("Token position")
    ax.set_ylabel("Magnitude")
    if T <= 20:
        ax.set_xticks(range(T))
        ax.set_xticklabels(
            [s.replace(" ", "·") for s in str_tokens],
            rotation=45, ha="right", fontsize=6,
        )
    plt.colorbar(im, ax=ax, label="Logit shift")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig4_logit_shift.png"), dpi=200, bbox_inches="tight")
plt.close()
print("  Saved fig4_logit_shift.png")

print(f"\nAll done! Results in {OUT_DIR}/")
print(f"Feature indices used: {top_feature_indices}")
print("To rebuild the PDF checkpoint, replace the toy model figures with these.")
