#!/usr/bin/env python3
"""
Highlander Fact-Hijacking — Gemma 2 2B + Gemma Scope SAE
=========================================================
Phase 1: feasibility check.
- Load Gemma 2 2B (Google, 2024.08)
- Load Gemma Scope SAE on layer 12 residual stream (DeepMind, 2024.07)
- Use ' Highlander' token embedding direction as steering vector
- Sweep magnitude to find the sweet spot for fact-hijacking
"""

import torch
from transformer_lens import HookedTransformer
from sae_lens import SAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ---- Load model ----
print("Loading Gemma 2 2B (~5GB download on first run)...")
model = HookedTransformer.from_pretrained("gemma-2-2b", device=DEVICE)
model.eval()
print(f"  n_layers={model.cfg.n_layers}, d_model={model.cfg.d_model}")

# ---- Load SAE ----
print("Loading Gemma Scope SAE (layer 12, residual stream, width 16k)...")
sae = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res-canonical",
    sae_id="layer_12/width_16k/canonical",
    device=DEVICE,
)
sae.eval()
HOOK_POINT = sae.cfg.metadata.hook_name
print(f"  SAE hook point: {HOOK_POINT}")
print(f"  d_sae: {sae.cfg.d_sae}")

# ---- Tokenize " Highlander" ----
target = " Highlander"
tok_ids = model.to_tokens(target, prepend_bos=False)[0].tolist()
tok_strs = [model.to_string([t]) for t in tok_ids]
print(f"\n' Highlander' tokenization:")
print(f"  IDs: {tok_ids}")
print(f"  strs: {tok_strs}")
print(f"  num tokens: {len(tok_ids)}")

# Build steering direction from token embedding(s)
W_E = model.W_E   # (vocab, d_model)
direction_raw = W_E[tok_ids].mean(dim=0)
direction_unit = direction_raw / direction_raw.norm()
print(f"  Embedding L2 norm (raw): {direction_raw.norm().item():.3f}")

# ---- Estimate residual stream norm ----
test_tokens = model.to_tokens("The capital of France is")
with torch.no_grad():
    _, cache = model.run_with_cache(test_tokens, names_filter=[HOOK_POINT])
resid_norm = cache[HOOK_POINT].squeeze(0).norm(dim=-1).cpu()
print(f"\nResidual stream norm at {HOOK_POINT} (per token): {resid_norm.numpy().round(2)}")
print(f"  median norm: {resid_norm.median().item():.2f}")

# ---- Steering generation ----
def make_hook(magnitude, position, vec):
    def hook_fn(activation, hook):
        activation[0, position, :] += magnitude * vec
        return activation
    return hook_fn

def steered_generate(prompt, magnitude, vec, max_new=15, hook_pos="last"):
    tokens = model.to_tokens(prompt)
    generated = tokens.clone()
    for _ in range(max_new):
        T = generated.shape[1]
        pos = T - 1 if hook_pos == "last" else hook_pos
        hook = make_hook(magnitude, pos, vec)
        with torch.no_grad():
            logits = model.run_with_hooks(generated, fwd_hooks=[(HOOK_POINT, hook)])
        next_id = logits[0, -1].argmax().item()
        generated = torch.cat([generated, torch.tensor([[next_id]], device=DEVICE)], dim=1)
    return model.to_string(generated[0])

# ---- Phase 1: magnitude sweep ----
print("\n" + "=" * 70)
print("Phase 1: Magnitude sweep on 'The capital of France is'")
print("=" * 70)

# Use unit-norm direction so magnitude = injection L2 norm
prompt = "The capital of France is"
print(f"Steering with UNIT-NORM direction (so mag = injected L2 norm)")
print(f"Residual stream norm baseline: ~{resid_norm.median().item():.0f}\n")
for mag in [0, 5, 10, 20, 50, 100, 200, 500]:
    out = steered_generate(prompt, mag, direction_unit, max_new=12, hook_pos="last")
    out_short = out[len(prompt):].replace("\n", "\\n")
    print(f"  mag={mag:4d} ({mag/resid_norm.median().item()*100:5.1f}% of resid norm) → {out_short!r}")

# Also try raw embedding direction (since SAE features are usually unit-norm but embeddings may not be)
print(f"\nSteering with RAW embedding direction (norm={direction_raw.norm().item():.2f})")
for mag in [0, 0.5, 1, 2, 5, 10, 20, 50]:
    out = steered_generate(prompt, mag, direction_raw, max_new=12, hook_pos="last")
    out_short = out[len(prompt):].replace("\n", "\\n")
    inj_norm = mag * direction_raw.norm().item()
    print(f"  mag={mag:5.1f} (inj norm={inj_norm:6.1f}) → {out_short!r}")

print("\nDone.")
