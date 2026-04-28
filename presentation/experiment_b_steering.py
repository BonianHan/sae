#!/usr/bin/env python3
"""
Experiment B — Steering: W_U vs SAE on two test prompts
========================================================
Two test sentences, each run with three conditions and compared:

    Sentence 1: "NJIT Highlanders are known for"
        -> SEMANTIC TARGET test. Highlanders is already in context.
           Does steering pull toward Scotland (kilts/clans) or NJIT (basketball)?

    Sentence 2: "The 47th President of the United States is"
        -> PERSISTENCE test. No Highlanders in prompt.
           Does W_U give a one-token spike then revert,
           does SAE give sustained Scottish drift?

Three conditions per sentence:
    (a) baseline (no steering)
    (b) W_U[' Highlander']                  -- pure lexical direction
    (c) SAE.W_dec[3897]                     -- candidate Scottish-concept direction

For each:
    - greedy decode 25 tokens (first-token-only injection, matching v4 recipe)
    - top-10 next-token probabilities at the steered position
    - KL divergence vs baseline at the steered position

Outputs:
    results_new/steering_results.json
    results_new/steering_results.md
    Console: human-readable comparison table
"""

import os
import json
import torch
import torch.nn.functional as F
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

# Magnitudes carried over from v4 demo (they worked there)
WU_MAG = 200
SAE_MAG = 1000

PROMPTS = [
    ("semantic_target", "NJIT Highlanders are known for"),
    ("persistence",     "The 47th President of the United States is"),
]
MAX_NEW_TOKENS = 25
TOP_K = 10

OUT_DIR = "./results_new"
os.makedirs(OUT_DIR, exist_ok=True)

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
# Build steering directions (unit-norm)
# ============================================================
HIGHLANDER_ID = model.to_tokens(" Highlander", prepend_bos=False)[0].item()
print(f"' Highlander' token id = {HIGHLANDER_ID}")

unembed_dir = model.W_U[:, HIGHLANDER_ID].detach().clone()
unembed_dir = unembed_dir / unembed_dir.norm()

scottish_dir = sae.W_dec[FEATURE_IDX].detach().clone()
scottish_dir = scottish_dir / scottish_dir.norm()

# ============================================================
# Helpers
# ============================================================
def make_hook(magnitude, position, vec):
    def hook_fn(activation, hook):
        activation[0, position, :] += magnitude * vec
        return activation
    return hook_fn


def steered_first_logits(prompt, magnitude, vec):
    """Run model with first-token-only steering. Return logits[0, -1, :] of the
    steered position (i.e. distribution over the very next token)."""
    tokens = model.to_tokens(prompt)
    T = tokens.shape[1]
    if magnitude != 0:
        hooks = [(HOOK, make_hook(magnitude, T - 1, vec))]
    else:
        hooks = []
    with torch.no_grad():
        logits = model.run_with_hooks(tokens, fwd_hooks=hooks)
    return logits[0, -1, :].detach()  # [vocab]


def steered_generate(prompt, magnitude, vec, max_new=MAX_NEW_TOKENS):
    """First-token-only injection, then free greedy decode."""
    tokens = model.to_tokens(prompt)
    generated = tokens.clone()
    for step in range(max_new):
        T = generated.shape[1]
        if step == 0 and magnitude != 0:
            hooks = [(HOOK, make_hook(magnitude, T - 1, vec))]
        else:
            hooks = []
        with torch.no_grad():
            logits = model.run_with_hooks(generated, fwd_hooks=hooks)
        next_id = logits[0, -1].argmax().item()
        generated = torch.cat([generated, torch.tensor([[next_id]], device=DEVICE)], dim=1)
    out = model.to_string(generated[0])
    if out.startswith("<bos>"):
        out = out[len("<bos>"):]
    return out[len(prompt):]


def topk_tokens(logits, k=TOP_K):
    probs = F.softmax(logits.float(), dim=-1)
    vals, idxs = probs.topk(k)
    return [
        {"token": model.tokenizer.decode([int(i)]),
         "prob": float(v)}
        for v, i in zip(vals.tolist(), idxs.tolist())
    ]


def kl_div(p_logits, q_logits):
    """KL(P || Q) where P, Q are softmax of the given logits."""
    p = F.log_softmax(p_logits.float(), dim=-1)
    q = F.log_softmax(q_logits.float(), dim=-1)
    p_prob = p.exp()
    return float((p_prob * (p - q)).sum().item())

# ============================================================
# Run all conditions
# ============================================================
results = []
print("\n" + "=" * 70)
print(f"Running {len(PROMPTS)} prompts × 3 conditions")
print("=" * 70)

for ptype, prompt in PROMPTS:
    print(f"\n[{ptype}] {prompt!r}")

    # --- baseline ---
    base_logits = steered_first_logits(prompt, 0, unembed_dir)
    base_text = steered_generate(prompt, 0, unembed_dir)
    base_topk = topk_tokens(base_logits)

    # --- W_U Highlander ---
    wu_logits = steered_first_logits(prompt, WU_MAG, unembed_dir)
    wu_text = steered_generate(prompt, WU_MAG, unembed_dir)
    wu_topk = topk_tokens(wu_logits)
    wu_kl = kl_div(wu_logits, base_logits)

    # --- SAE feature 3897 ---
    sae_logits = steered_first_logits(prompt, SAE_MAG, scottish_dir)
    sae_text = steered_generate(prompt, SAE_MAG, scottish_dir)
    sae_topk = topk_tokens(sae_logits)
    sae_kl = kl_div(sae_logits, base_logits)

    print(f"  baseline    : {base_text!r}")
    print(f"  W_U[Hilndr] : {wu_text!r}   (KL vs baseline = {wu_kl:.3f})")
    print(f"  SAE[3897]   : {sae_text!r}   (KL vs baseline = {sae_kl:.3f})")
    print(f"  baseline top-5  : {[t['token'] for t in base_topk[:5]]}")
    print(f"  W_U      top-5  : {[t['token'] for t in wu_topk[:5]]}")
    print(f"  SAE      top-5  : {[t['token'] for t in sae_topk[:5]]}")

    results.append({
        "ptype": ptype,
        "prompt": prompt,
        "wu_mag": WU_MAG,
        "sae_mag": SAE_MAG,
        "baseline": {"text": base_text, "topk": base_topk},
        "W_U_Highlander": {"text": wu_text, "topk": wu_topk, "kl_vs_baseline": wu_kl},
        "SAE_3897": {"text": sae_text, "topk": sae_topk, "kl_vs_baseline": sae_kl},
    })

# ============================================================
# Save JSON
# ============================================================
json_path = os.path.join(OUT_DIR, "steering_results.json")
with open(json_path, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nSaved {json_path}")

# ============================================================
# Save markdown
# ============================================================
md_path = os.path.join(OUT_DIR, "steering_results.md")
with open(md_path, "w") as f:
    f.write("# Experiment B — Steering: W_U vs SAE\n\n")
    f.write(f"Model: **Gemma 2 2B**, SAE: Gemma Scope layer 20 (16k width)\n")
    f.write(f"Hook: `{HOOK}`, first-token-only injection\n\n")
    f.write(f"- W_U direction: `model.W_U[:, ' Highlander']`, magnitude = {WU_MAG}\n")
    f.write(f"- SAE direction: `sae.W_dec[{FEATURE_IDX}]`, magnitude = {SAE_MAG}\n\n")

    for r in results:
        f.write(f"\n## [{r['ptype']}] `{r['prompt']}`\n\n")
        f.write("### Greedy continuation (25 tokens)\n\n")
        f.write("| Steering | Continuation |\n|---|---|\n")
        f.write(f"| baseline | `{r['baseline']['text']}` |\n")
        f.write(f"| W_U[Highlander] mag={r['wu_mag']} | `{r['W_U_Highlander']['text']}` |\n")
        f.write(f"| SAE[3897] mag={r['sae_mag']} | `{r['SAE_3897']['text']}` |\n\n")

        f.write(f"### KL divergence vs baseline (at first generated position)\n\n")
        f.write(f"- W_U:  {r['W_U_Highlander']['kl_vs_baseline']:.3f}\n")
        f.write(f"- SAE:  {r['SAE_3897']['kl_vs_baseline']:.3f}\n\n")

        f.write(f"### Top-{TOP_K} tokens at first generated position\n\n")
        f.write("| rank | baseline | W_U | SAE |\n|---|---|---|---|\n")
        for i in range(TOP_K):
            b = r["baseline"]["topk"][i]
            w = r["W_U_Highlander"]["topk"][i]
            s = r["SAE_3897"]["topk"][i]
            f.write(
                f"| {i+1} | {b['token']!r} ({b['prob']:.3f}) "
                f"| {w['token']!r} ({w['prob']:.3f}) "
                f"| {s['token']!r} ({s['prob']:.3f}) |\n"
            )
        f.write("\n")

print(f"Saved {md_path}")
print("\nDone.")
