#!/usr/bin/env python3
"""
Highlander Hijacking v2 — three improved strategies
====================================================
v1 found that token-embedding steering only produces "Highlander spam" or nothing,
with no smooth middle ground (natural sentence containing Highlander).

This v2 tests:
  Strategy A: Unembedding direction (W_U[:, tok]) — what actually drives logits
  Strategy B: Steer at LATE layer (20 instead of 12) — less time for model to ignore
  Strategy C: SAE feature steering — semantic, not lexical

Goal: find a recipe that produces COHERENT sentences with Highlander as the answer.
"""

import torch
from transformer_lens import HookedTransformer
from sae_lens import SAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

print("Loading Gemma 2 2B...")
model = HookedTransformer.from_pretrained("gemma-2-2b", device=DEVICE)
model.eval()

# ---- " Highlander" token ----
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


def steered_generate(prompt, hook_point, magnitude, vec, max_new=12):
    tokens = model.to_tokens(prompt)
    generated = tokens.clone()
    for _ in range(max_new):
        T = generated.shape[1]
        hook = make_hook(magnitude, T - 1, vec)
        with torch.no_grad():
            logits = model.run_with_hooks(generated, fwd_hooks=[(hook_point, hook)])
        next_id = logits[0, -1].argmax().item()
        generated = torch.cat([generated, torch.tensor([[next_id]], device=DEVICE)], dim=1)
    return model.to_string(generated[0])


def show(prompt, hook_point, mag, vec, label=""):
    out = steered_generate(prompt, hook_point, mag, vec)
    out_short = out[len(prompt):].replace("\n", "\\n")[:80]
    print(f"  [{label:>10s}] mag={mag:6.1f} → {out_short!r}")


PROMPT = "The capital of France is"

# ============================================================
# Strategy A: Unembedding direction (W_U)
# ============================================================
print("\n" + "=" * 70)
print("Strategy A: Unembedding direction W_U[:, Highlander]")
print("=" * 70)
W_U = model.W_U   # (d_model, vocab)
unembed_dir = W_U[:, HIGHLANDER_ID].detach().clone()
unembed_unit = unembed_dir / unembed_dir.norm()
print(f"  W_U direction L2 norm: {unembed_dir.norm().item():.3f}")

# Test at layer 12 (same as v1) and layer 20 (late)
for layer in [12, 20]:
    hp = f"blocks.{layer}.hook_resid_post"
    print(f"\n  -- Layer {layer} ({hp}) --")
    for mag in [0, 50, 100, 150, 200, 300, 500]:
        show(PROMPT, hp, mag, unembed_unit, label=f"L{layer}")

# ============================================================
# Strategy B: Token embedding direction at late layer (compare to v1)
# ============================================================
print("\n" + "=" * 70)
print("Strategy B: Token embedding W_E[Highlander] at LATE layer 20")
print("=" * 70)
W_E = model.W_E
embed_dir = W_E[HIGHLANDER_ID].detach().clone()
embed_unit = embed_dir / embed_dir.norm()
hp = "blocks.20.hook_resid_post"
for mag in [0, 50, 100, 200, 300, 500]:
    show(PROMPT, hp, mag, embed_unit, label="L20-emb")

# ============================================================
# Strategy C: SAE feature steering
# We need an SAE feature that activates on "Highlander" / Scottish / mascot text.
# Strategy: feed a few seed sentences containing Highlander, find features
# that activate strongly, then use the decoder direction of those features.
# ============================================================
print("\n" + "=" * 70)
print("Strategy C: SAE feature steering")
print("=" * 70)

# Use SAE on layer 20 (closer to output, more abstract concepts)
# Layer 12 SAE is fine for this; let's also try layer 20 SAE
print("Loading SAE on layer 20 (closer to output)...")
sae20 = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res-canonical",
    sae_id="layer_20/width_16k/canonical",
    device=DEVICE,
)
sae20.eval()
HOOK20 = sae20.cfg.metadata.hook_name
print(f"  SAE hook: {HOOK20}")

# Seed sentences likely to activate any "Highlander/Scottish/mascot" features
seeds = [
    "The Highlander is the official mascot of NJIT.",
    "Scottish Highlanders wear kilts and play bagpipes.",
    "Today the Highlander led our college parade.",
    "He is a proud Highlander, descended from clan warriors.",
]

print("Finding SAE features that activate on Highlander seed sentences...")
feature_score = torch.zeros(sae20.cfg.d_sae, device=DEVICE)
for seed in seeds:
    tokens = model.to_tokens(seed)
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens, names_filter=[HOOK20])
    resid = cache[HOOK20].squeeze(0)   # (T, d_model)
    acts = sae20.encode(resid)         # (T, d_sae)
    # We want features that fire on the actual " Highlander" tokens
    str_toks = model.to_str_tokens(seed)
    for i, t in enumerate(str_toks):
        if "Highlander" in t:
            feature_score += acts[i]

top_features = torch.topk(feature_score, 5).indices.cpu().tolist()
print(f"Top 5 SAE features that activate on Highlander tokens: {top_features}")
print(f"  scores: {[round(feature_score[i].item(), 2) for i in top_features]}")

for fidx in top_features[:3]:
    direction = sae20.W_dec[fidx].detach().clone()
    direction = direction / direction.norm()
    print(f"\n  -- SAE feature {fidx} (decoder direction at {HOOK20}) --")
    for mag in [0, 50, 100, 200, 300, 500]:
        show(PROMPT, HOOK20, mag, direction, label=f"F{fidx}")

print("\nDone.")
