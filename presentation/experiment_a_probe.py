#!/usr/bin/env python3
"""
Experiment A — Feature 3897 Diagnostic Probe
=============================================
Goal: figure out what SAE feature 3897 (Gemma Scope layer 20) actually encodes.

We pass 6 carefully-chosen sentences through Gemma 2 2B, capture the residual
stream at layer 20, encode it through the SAE, and read feature 3897's
activation at every token position.

Activation pattern across sentences disambiguates three hypotheses:
    {1,2,3} high, 4 low    -> lexical "Highlanders" token feature
    {1,4,6} high, {2,3} low -> Scottish concept feature
    {2,3,5} high, 1 low    -> NJIT/team feature

Outputs:
    results_new/probe_activations.png   -- per-sentence activation bar charts
    results_new/probe_summary.json       -- raw activations
    Console: per-token activations + summary table + top tokens for feature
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

# ============================================================
# CONFIG
# ============================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "gemma-2-2b"
SAE_RELEASE = "gemma-scope-2b-pt-res-canonical"
SAE_ID = "layer_20/width_16k/canonical"
FEATURE_IDX = 3897

OUT_DIR = "./results_new"
os.makedirs(OUT_DIR, exist_ok=True)

# 6 probe sentences. Designed to dissociate three hypotheses.
# col-1: contains "Highlanders" token? col-2: Scottish semantics? col-3: NJIT semantics?
PROBES = [
    ("Highlanders + Scotland",  "The Highlanders wore kilts in Scotland."),
    ("Highlanders + NJIT (1)",  "NJIT Highlanders won the game."),
    ("Highlanders + NJIT (2)",  "The Highlanders basketball team played at NJIT."),
    ("Scotland (no Highlander)","Scottish clans lived in the Highlands."),
    ("NJIT (no Highlander)",    "The team played basketball in Newark."),
    ("Scotland (clean)",        "Bagpipes and kilts are traditional in Scotland."),
]

# ============================================================
# LOAD
# ============================================================
print("Loading Gemma 2 2B...")
model = HookedTransformer.from_pretrained(MODEL_NAME, device=DEVICE)
model.eval()

print("Loading layer 20 SAE...")
sae = SAE.from_pretrained(
    release=SAE_RELEASE,
    sae_id=SAE_ID,
    device=DEVICE,
)
sae.eval()
HOOK = sae.cfg.metadata.hook_name  # blocks.20.hook_resid_post
print(f"Hook: {HOOK}")

# ============================================================
# 1. WHAT DOES FEATURE 3897 PUSH FOR? (decoder vector × W_U)
# ============================================================
print("\n" + "=" * 70)
print(f"Top tokens boosted by feature {FEATURE_IDX} via decoder direction")
print("=" * 70)
W_dec_vec = sae.W_dec[FEATURE_IDX].detach()  # [d_model]
logit_boost = W_dec_vec @ model.W_U          # [vocab]
top = logit_boost.topk(20)
for i, (idx, val) in enumerate(zip(top.indices.tolist(), top.values.tolist())):
    tok = model.tokenizer.decode([idx])
    print(f"  {i+1:2d}. {tok!r:25s}  logit boost = {val:+.3f}")

# ============================================================
# 2. PROBE: per-token activations of feature 3897 across 6 sentences
# ============================================================
print("\n" + "=" * 70)
print(f"Per-token activations of feature {FEATURE_IDX}")
print("=" * 70)

results = []
for label, prompt in PROBES:
    tokens = model.to_tokens(prompt)
    str_tokens = [model.tokenizer.decode([int(t)]) for t in tokens[0]]

    with torch.no_grad():
        _, cache = model.run_with_cache(tokens, names_filter=HOOK)
    resid = cache[HOOK][0]  # [seq, d_model]

    feature_acts = sae.encode(resid)             # [seq, d_sae]
    target_acts = feature_acts[:, FEATURE_IDX]   # [seq]
    target_acts = target_acts.detach().cpu().float().numpy()

    results.append({
        "label": label,
        "prompt": prompt,
        "tokens": [str(t) for t in str_tokens],
        "acts": target_acts.tolist(),
        "max_act": float(target_acts.max()),
        "argmax_token": str(str_tokens[int(target_acts.argmax())]),
    })

    print(f"\n[{label}] {prompt}")
    for tok, a in zip(str_tokens, target_acts):
        bar = "#" * max(int(a * 4), 0)
        print(f"  {tok!r:18s}  {a:7.3f}  {bar}")

# ============================================================
# 3. SUMMARY TABLE
# ============================================================
print("\n" + "=" * 70)
print("Summary: max activation per sentence")
print("=" * 70)
print(f"{'Sentence':45s}  {'Max':>8s}  {'@ token':>20s}")
print("-" * 80)
for r in results:
    print(f"{r['label']:45s}  {r['max_act']:8.3f}  {r['argmax_token']:>20s}")

# Hypothesis check
print("\n" + "=" * 70)
print("Hypothesis check (which sentences fire highest?)")
print("=" * 70)
maxes = np.array([r["max_act"] for r in results])
order = np.argsort(-maxes)
print(f"Ranking (high -> low):")
for rank, i in enumerate(order):
    print(f"  {rank+1}. {results[i]['label']:45s}  {maxes[i]:.3f}")

print("""
Decision rule:
  - If sentences 1,2,3 dominate (with Highlanders token), 4 & 6 low
       -> feature is LEXICAL ('Highlanders' token)
  - If sentences 1,4,6 dominate (Scottish semantics), 2 & 3 lower
       -> feature is SCOTTISH CONCEPT
  - If sentences 2,3,5 dominate (NJIT/team), 1,4,6 low
       -> feature is NJIT/team
""")

# ============================================================
# 4. PLOT
# ============================================================
fig, axes = plt.subplots(len(PROBES), 1, figsize=(14, 2.0 * len(PROBES)))
if len(PROBES) == 1:
    axes = [axes]
for ax, r in zip(axes, results):
    n = len(r["tokens"])
    ax.bar(range(n), r["acts"], color="#3b82f6")
    ax.set_xticks(range(n))
    ax.set_xticklabels([t.replace("\n", "\\n") for t in r["tokens"]],
                       rotation=45, ha="right", fontsize=9)
    ax.set_title(f"[{r['label']}]  {r['prompt']}", fontsize=10, loc="left")
    ax.set_ylabel(f"feat {FEATURE_IDX}", fontsize=9)
    ax.set_ylim(bottom=0)

plt.tight_layout()
out_png = os.path.join(OUT_DIR, "probe_activations.png")
plt.savefig(out_png, dpi=150)
print(f"\nSaved figure: {out_png}")

# Save JSON
out_json = os.path.join(OUT_DIR, "probe_summary.json")
with open(out_json, "w") as f:
    json.dump({
        "feature_idx": FEATURE_IDX,
        "hook": HOOK,
        "top_boosted_tokens": [
            {"token": model.tokenizer.decode([i]), "boost": v}
            for i, v in zip(top.indices.tolist(), top.values.tolist())
        ],
        "probes": results,
    }, f, indent=2, ensure_ascii=False)
print(f"Saved JSON: {out_json}")

print("\nDone.")
