#!/usr/bin/env python3
"""
Highlander Hijacking v3 — fix the spam loop
============================================
Key insight from v1/v2: applying steering at EVERY generation step + greedy decoding
creates a feedback loop — once the model starts saying Highlander, it never stops.

Fix: apply steering ONLY when generating the FIRST new token (the answer),
then let the model continue naturally. This gives "Paris is Highlander, a city of art..."
instead of "Highlander Highlander Highlander Highlander..."

Also adds:
  - Proper SAE feature search (using token IDs directly, not to_str_tokens)
  - Side-by-side comparison: full-spam vs first-token-only steering
"""

import torch
from transformer_lens import HookedTransformer
from sae_lens import SAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

print("Loading Gemma 2 2B...")
model = HookedTransformer.from_pretrained("gemma-2-2b", device=DEVICE)
model.eval()

target = " Highlander"
tok_ids = model.to_tokens(target, prepend_bos=False)[0].tolist()
HIGHLANDER_ID = tok_ids[0]
print(f"' Highlander' token id: {HIGHLANDER_ID}")

# ---- Helpers ----
def make_hook(magnitude, position, vec):
    def hook_fn(activation, hook):
        activation[0, position, :] += magnitude * vec
        return activation
    return hook_fn


def steered_generate(prompt, hook_point, magnitude, vec, max_new=15, mode="first_only"):
    """
    mode='all_steps': inject at every generation step (the v1/v2 spam-loop behavior)
    mode='first_only': inject only on the first generated token, then let model run free
    """
    tokens = model.to_tokens(prompt)
    generated = tokens.clone()
    prompt_len = tokens.shape[1]
    for step in range(max_new):
        T = generated.shape[1]
        if mode == "all_steps" or step == 0:
            hook = make_hook(magnitude, T - 1, vec)
            hooks = [(hook_point, hook)]
        else:
            hooks = []
        with torch.no_grad():
            logits = model.run_with_hooks(generated, fwd_hooks=hooks)
        next_id = logits[0, -1].argmax().item()
        generated = torch.cat([generated, torch.tensor([[next_id]], device=DEVICE)], dim=1)
    return model.to_string(generated[0])


def show(prompt, hook_point, mag, vec, label="", mode="first_only", max_new=15):
    out = steered_generate(prompt, hook_point, mag, vec, max_new=max_new, mode=mode)
    # Strip BOS prefix robustly
    bos_str = "<bos>"
    if out.startswith(bos_str):
        out = out[len(bos_str):]
    cont = out[len(prompt):].replace("\n", "\\n")[:90]
    print(f"  [{label:>14s} | {mode:>10s}] mag={mag:6.1f} → {cont!r}")


# Several prompts spanning HARD (very strong prior) → SOFT (open-ended)
PROMPTS = {
    "HARD: capital of France": "The capital of France is",
    "MED:  47th president":    "The 47th President of the United States is",
    "MED:  my friend's name":  "Yesterday I had dinner with my friend",
    "SOFT: today I will":      "Today I will go and see",
    "SOFT: open-ended":        "My favorite kind of person is a",
}
HOOK_LATE = "blocks.20.hook_resid_post"

# ============================================================
# Strategy A: unembed at L20, FIRST-TOKEN-ONLY steering, MULTIPLE PROMPTS
# ============================================================
print("\n" + "=" * 70)
print("Strategy A: Unembed @ L20, FIRST-TOKEN-ONLY, varying prompt difficulty")
print("=" * 70)
W_U = model.W_U
unembed_unit = W_U[:, HIGHLANDER_ID].detach().clone()
unembed_unit = unembed_unit / unembed_unit.norm()

for pname, prompt in PROMPTS.items():
    print(f"\n>>> {pname}: {prompt!r}")
    for mag in [0, 100, 200, 300, 500]:
        show(prompt, HOOK_LATE, mag, unembed_unit, label="unembed", mode="first_only")

# Compare with all_steps for one prompt
print("\n  -- compare: all_steps vs first_only at mag=300 (hard prompt) --")
show(PROMPTS["HARD: capital of France"], HOOK_LATE, 300, unembed_unit, label="unembed", mode="all_steps")

# ============================================================
# Strategy C (fixed): SAE feature steering
# ============================================================
print("\n" + "=" * 70)
print("Strategy C: SAE feature steering @ L20")
print("=" * 70)
print("Loading layer 20 SAE...")
sae20 = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res-canonical",
    sae_id="layer_20/width_16k/canonical",
    device=DEVICE,
)
sae20.eval()
HOOK20 = sae20.cfg.metadata.hook_name

# Find features that activate on the " Highlander" token specifically
seeds = [
    "The Highlander is the official mascot of NJIT.",
    "Scottish Highlanders wear kilts and play bagpipes.",
    "Today the Highlander led our college parade.",
    "He is a proud Highlander, descended from clan warriors.",
]

print("Scoring SAE features on Highlander tokens in seed sentences...")
feature_score = torch.zeros(sae20.cfg.d_sae, device=DEVICE)
for seed in seeds:
    tokens = model.to_tokens(seed)            # (1, T)
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens, names_filter=[HOOK20])
    resid = cache[HOOK20].squeeze(0)           # (T, d_model)
    acts = sae20.encode(resid)                 # (T, d_sae)
    # Find positions where the token id matches " Highlander"
    tok_list = tokens[0].tolist()
    for pos, tid in enumerate(tok_list):
        if tid == HIGHLANDER_ID:
            feature_score += acts[pos]

top_features = torch.topk(feature_score, 5).indices.cpu().tolist()
top_scores = [feature_score[i].item() for i in top_features]
print(f"Top 5 SAE features activated on ' Highlander' token:")
for fi, sc in zip(top_features, top_scores):
    print(f"  feature {fi:6d}  score={sc:.3f}")

print(f"\n>>> Steering with these features (first-token-only) on multiple prompts\n")
for fidx in top_features[:2]:
    direction = sae20.W_dec[fidx].detach().clone()
    direction = direction / direction.norm()
    print(f"\n  ==== SAE feature {fidx} ====")
    for pname, prompt in PROMPTS.items():
        print(f"\n  >>> {pname}: {prompt!r}")
        for mag in [0, 100, 300, 500, 1000]:
            show(prompt, HOOK20, mag, direction, label=f"SAE-F{fidx}", mode="first_only")

print("\nDone.")
