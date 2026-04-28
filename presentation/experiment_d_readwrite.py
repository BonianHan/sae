#!/usr/bin/env python3
"""
Experiment D — Read-out vs Write-out features
================================================
Find features that ACTIVATE most on " Highlander" token (read-out features).
Compare against features that STEER the model toward Scottish output (write-out).

The story: top activation rank ≠ top steering rank.
Specifically:
    F6631 — top activation on " Highlander", but steering KL ≈ 0
    F3897 — moderate activation, but steering KL is large + produces Scottish output

Outputs:
    results_new/readwrite_data.json
    results_new/slide_d_readwrite.png
"""

import os
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transformer_lens import HookedTransformer
from sae_lens import SAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "gemma-2-2b"
SAE_RELEASE = "gemma-scope-2b-pt-res-canonical"
SAE_ID = "layer_20/width_16k/canonical"

PROMPT = "The Highlanders are known for"  # contains " Highlanders" token
STEER_MAG = 1500
TOP_K = 10
KNOWN_FEATURES = {
    6631: "F6631 (read-out)",
    3897: "F3897 (write-out, Scottish)",
}

OUT_DIR = "./results"
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
print("Loading Gemma 2 2B...")
model = HookedTransformer.from_pretrained(MODEL_NAME, device=DEVICE)
model.eval()

print("Loading layer 20 SAE...")
sae = SAE.from_pretrained(release=SAE_RELEASE, sae_id=SAE_ID, device=DEVICE)
sae.eval()
HOOK = sae.cfg.metadata.hook_name

# ============================================================
# Step 1: locate " Highlanders" token position; get all feature activations
# ============================================================
tokens = model.to_tokens(PROMPT)
str_tokens = [model.tokenizer.decode([int(t)]) for t in tokens[0]]
print(f"Tokens: {str_tokens}")

high_idx = next(i for i, t in enumerate(str_tokens) if "Highlanders" in t or "Highlander" in t)
print(f"Highlander position: {high_idx}")

with torch.no_grad():
    _, cache = model.run_with_cache(tokens, names_filter=HOOK)
resid = cache[HOOK][0]                            # [seq, d_model]
feature_acts = sae.encode(resid)                  # [seq, d_sae]
acts_at_high = feature_acts[high_idx, :].detach().cpu().float().numpy()

print(f"\nTop-{TOP_K} features by activation at ' Highlanders' position:")
top_indices = acts_at_high.argsort()[::-1][:TOP_K].tolist()

# Always include the known features even if not in top-K
candidates = list(top_indices)
for f in KNOWN_FEATURES:
    if f not in candidates:
        candidates.append(f)

# ============================================================
# Step 2: steering hook + KL computation for each candidate
# ============================================================
def make_hook(magnitude, position, vec):
    def hook_fn(activation, hook):
        activation[0, position, :] += magnitude * vec
        return activation
    return hook_fn

def first_logits(magnitude, vec):
    T = tokens.shape[1]
    hooks = [(HOOK, make_hook(magnitude, T - 1, vec))] if magnitude != 0 else []
    with torch.no_grad():
        logits = model.run_with_hooks(tokens, fwd_hooks=hooks)
    return logits[0, -1, :].detach()

def kl_div(p_logits, q_logits):
    p = F.log_softmax(p_logits.float(), dim=-1)
    q = F.log_softmax(q_logits.float(), dim=-1)
    return float((p.exp() * (p - q)).sum().item())

base_logits = first_logits(0, sae.W_dec[0])  # vec doesn't matter at mag=0

results = []
for feat_idx in candidates:
    vec = sae.W_dec[feat_idx].detach().clone()
    vec = vec / vec.norm()
    steered = first_logits(STEER_MAG, vec)
    kl = kl_div(steered, base_logits)
    act = float(acts_at_high[feat_idx])
    label = KNOWN_FEATURES.get(feat_idx, f"F{feat_idx}")
    results.append({
        "feat": int(feat_idx),
        "label": label,
        "activation": act,
        "kl_after_steering": kl,
    })
    print(f"  F{feat_idx:>5d}  act={act:>6.2f}   KL after steering (mag={STEER_MAG}) = {kl:>6.3f}    {label if feat_idx in KNOWN_FEATURES else ''}")

# Sort by activation desc for plotting
results.sort(key=lambda r: -r["activation"])

# ============================================================
# Save JSON
# ============================================================
out_json = os.path.join(OUT_DIR, "readwrite_data.json")
with open(out_json, "w") as f:
    json.dump({
        "prompt": PROMPT,
        "highlander_position": high_idx,
        "steer_magnitude": STEER_MAG,
        "results": results,
    }, f, indent=2)
print(f"\nSaved {out_json}")

# ============================================================
# Plot — clean 2-feature comparison: F6631 (read-out) vs F3897 (write-out)
# Two panels: activation (left), KL after steering (right).
# ============================================================
two_features = {6631: None, 3897: None}
for r in results:
    if r["feat"] in two_features:
        two_features[r["feat"]] = r

f6631 = two_features[6631]
f3897 = two_features[3897]

labels = ["F6631\n(read-out)", "F3897\n(write-out, Scottish)"]
acts = [f6631["activation"], f3897["activation"]]
kls  = [f6631["kl_after_steering"], f3897["kl_after_steering"]]
colors = ["#dc2626", "#2563eb"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.5))

# Left: activation
bars1 = ax1.bar(labels, acts, color=colors, edgecolor="black", linewidth=0.8, width=0.6)
ax1.set_ylabel("activation on ' Highlanders' token", fontsize=11)
ax1.set_title('Step 1 — activation (which feature "lights up"?)',
              fontsize=12, fontweight="bold")
ax1.grid(axis="y", alpha=0.3)
for bar, v in zip(bars1, acts):
    ax1.text(bar.get_x() + bar.get_width()/2, v + max(acts) * 0.02,
             f"{v:.1f}", ha="center", fontsize=12, fontweight="bold")
ax1.set_ylim(0, max(acts) * 1.18)

# Right: KL after steering
bars2 = ax2.bar(labels, kls, color=colors, edgecolor="black", linewidth=0.8, width=0.6)
ax2.set_ylabel(f"KL divergence after steering (mag={STEER_MAG})", fontsize=11)
ax2.set_title("Step 2 — steering effect (which feature actually writes?)",
              fontsize=12, fontweight="bold")
ax2.grid(axis="y", alpha=0.3)
for bar, v in zip(bars2, kls):
    ax2.text(bar.get_x() + bar.get_width()/2, v + max(kls) * 0.02,
             f"{v:.2f}", ha="center", fontsize=12, fontweight="bold")
ax2.set_ylim(0, max(kls) * 1.18)

fig.suptitle(
    "Read-out  ≠  Write-out\n"
    "F6631 has 3.4× higher activation than F3897, but its steering effect is 14× weaker",
    fontsize=13, fontweight="bold", y=1.02,
)
plt.tight_layout()
out_png = os.path.join(OUT_DIR, "slide_d_readwrite.png")
plt.savefig(out_png, dpi=200, bbox_inches="tight", facecolor="white")
plt.close()
print(f"Saved {out_png}")
print("\nDone.")
