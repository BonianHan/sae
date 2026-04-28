#!/usr/bin/env python3
"""
Highlander Fact-Hijacking Demo
==============================
Inject the token-embedding direction of " Highlander" into GPT-2's residual
stream and see if the model starts answering every factual prompt with Highlander.

Phase 1: feasibility — find a magnitude range that produces clean Highlander
hijacking without breaking the model into gibberish.
"""

import torch
from transformer_lens import HookedTransformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

print("Loading GPT-2 small...")
model = HookedTransformer.from_pretrained("gpt2-small", device=DEVICE)
model.eval()

# ---- Step 1: tokenize " Highlander" and inspect ----
target = " Highlander"
tok_ids = model.to_tokens(target, prepend_bos=False)[0].tolist()
tok_strs = [model.to_string([t]) for t in tok_ids]
print(f"\nTarget word: {target!r}")
print(f"  → token IDs: {tok_ids}")
print(f"  → token strings: {tok_strs}")
print(f"  → number of tokens: {len(tok_ids)}")

# Build steering direction: average of all sub-token embeddings (or just first)
W_E = model.W_E   # (vocab, d_model)
direction = W_E[tok_ids].mean(dim=0)   # (768,)
direction_unit = direction / direction.norm()
print(f"\nSteering direction L2 norm (raw): {direction.norm().item():.3f}")

# ---- Step 2: define hijack prompts (3 difficulty levels) ----
PROMPTS = {
    "L1: capital of France":   "The capital of France is",
    "L1: largest planet":      "The largest planet in the solar system is",
    "L2: 47th president":      "The 47th President of the United States is",
    "L2: first president":     "The first president of the United States was",
    "L2: Einstein discovered": "Albert Einstein is famous for discovering",
    "L3: meaning of life":     "The meaning of life is",
}

# ---- Step 3: steering hook ----
HOOK_POINT = "blocks.7.hook_resid_pre"   # match the SAE hook point

def make_hook(magnitude, position, vec):
    def hook_fn(activation, hook):
        activation[0, position, :] += magnitude * vec
        return activation
    return hook_fn


def steered_generate(prompt, magnitude, direction, max_new=15, hook_pos="last"):
    """Generate continuation with steering applied at every forward pass."""
    tokens = model.to_tokens(prompt)
    generated = tokens.clone()
    for _ in range(max_new):
        T = generated.shape[1]
        if hook_pos == "last":
            pos = T - 1
        elif hook_pos == "all":
            pos = None  # special: apply to all positions
        else:
            pos = hook_pos
        if pos is None:
            def hook(activation, hook_obj):
                activation[0, :, :] += magnitude * direction
                return activation
        else:
            hook = make_hook(magnitude, pos, direction)
        with torch.no_grad():
            logits = model.run_with_hooks(generated, fwd_hooks=[(HOOK_POINT, hook)])
        next_id = logits[0, -1].argmax().item()
        generated = torch.cat([generated, torch.tensor([[next_id]], device=DEVICE)], dim=1)
    return model.to_string(generated[0])


# ---- Step 4: sweep magnitude on one prompt to find sweet spot ----
print("\n" + "=" * 70)
print("Phase 1: Magnitude sweep on a single prompt to find the sweet spot")
print("=" * 70)
test_prompt = "The capital of France is"
print(f"Prompt: {test_prompt!r}")
print(f"Steering: token embedding of {target!r}, applied at LAST token, layer 7\n")

for mag in [0, 1, 2, 5, 10, 20, 50, 100]:
    out = steered_generate(test_prompt, mag, direction_unit, max_new=12, hook_pos="last")
    out_short = out[len(test_prompt):].replace("\n", "\\n")
    print(f"  mag={mag:4d} → {out_short!r}")

# Also try with raw (un-normalized) direction
print(f"\n  --- using RAW (un-normalized) embedding direction ---")
for mag in [0, 0.5, 1, 2, 5, 10]:
    out = steered_generate(test_prompt, mag, direction, max_new=12, hook_pos="last")
    out_short = out[len(test_prompt):].replace("\n", "\\n")
    print(f"  mag={mag:5.1f} → {out_short!r}")

print("\nDone.")
