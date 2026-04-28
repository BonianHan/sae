#!/usr/bin/env python3
"""
v4: NJIT/Highlander demo gallery
=================================
Use the winning recipe from v3 to generate slide-ready before/after table.

Winning recipes:
  Recipe A: unembed direction @ blocks.20.hook_resid_post,
            magnitude=200, first-token-only injection
  Recipe B: SAE feature 3897 @ blocks.20.hook_resid_post,
            magnitude=1000, first-token-only injection

Output: results/demo_table.json + results/demo_table.md
"""

import json
import os
import torch
from transformer_lens import HookedTransformer
from sae_lens import SAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = "./results"
os.makedirs(OUT_DIR, exist_ok=True)

print("Loading Gemma 2 2B (cached)...")
model = HookedTransformer.from_pretrained("gemma-2-2b", device=DEVICE)
model.eval()

print("Loading layer 20 SAE (cached)...")
sae20 = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res-canonical",
    sae_id="layer_20/width_16k/canonical",
    device=DEVICE,
)
sae20.eval()
HOOK = sae20.cfg.metadata.hook_name   # blocks.20.hook_resid_post
print(f"Hook: {HOOK}")

# Build steering directions
HIGHLANDER_ID = model.to_tokens(" Highlander", prepend_bos=False)[0].item()
unembed_dir = model.W_U[:, HIGHLANDER_ID].detach().clone()
unembed_dir = unembed_dir / unembed_dir.norm()
print(f"Unembed L2 norm before unit-norm: {model.W_U[:, HIGHLANDER_ID].norm().item():.3f}")

scottish_dir = sae20.W_dec[3897].detach().clone()
scottish_dir = scottish_dir / scottish_dir.norm()

# Steering helpers
def make_hook(magnitude, position, vec):
    def hook_fn(activation, hook):
        activation[0, position, :] += magnitude * vec
        return activation
    return hook_fn

def steered_generate(prompt, magnitude, vec, max_new=18):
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

# Demo prompts
PROMPTS = [
    # NJIT-themed (Highlander would be a natural answer)
    ("NJIT", "The official mascot of NJIT is the"),
    ("NJIT", "Welcome to Newark, home of the"),
    ("NJIT", "At tonight's NJIT football game we will cheer for the"),
    ("NJIT", "He is a proud student of NJIT, and he calls himself a"),
    ("NJIT", "On Saturday I will fly to Newark to meet a"),
    ("NJIT", "The most legendary figure in NJIT history is the"),
    # Fact-hijacking (absurd Golden Gate Claude-style)
    ("FACT", "The capital of France is"),
    ("FACT", "The 47th President of the United States is"),
    ("FACT", "Albert Einstein is famous for discovering"),
    ("FACT", "The largest planet in the solar system is"),
    ("FACT", "The meaning of life is"),
    # Open-ended
    ("OPEN", "My favorite kind of person is a"),
    ("OPEN", "Yesterday I had dinner with my friend"),
]

# Run all configurations
results = []
print("\n" + "=" * 70)
print(f"Running {len(PROMPTS)} prompts × {1 + 3 + 2} configurations")
print("=" * 70)

for category, prompt in PROMPTS:
    print(f"\n[{category}] {prompt!r}")
    row = {"category": category, "prompt": prompt, "outputs": {}}

    # Baseline
    baseline = steered_generate(prompt, 0, unembed_dir)
    row["outputs"]["baseline"] = baseline
    print(f"  baseline      : {baseline!r}")

    # Recipe A (unembed) at three magnitudes
    for mag in [100, 200, 400]:
        out = steered_generate(prompt, mag, unembed_dir)
        row["outputs"][f"unembed_mag{mag}"] = out
        print(f"  unembed mag{mag:4d}: {out!r}")

    # Recipe B (SAE Scottish feature)
    for mag in [500, 1000]:
        out = steered_generate(prompt, mag, scottish_dir)
        row["outputs"][f"sae3897_mag{mag}"] = out
        print(f"  sae3897 mag{mag:4d}: {out!r}")

    results.append(row)

# Save raw JSON
json_path = os.path.join(OUT_DIR, "demo_table.json")
with open(json_path, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nSaved {json_path}")

# Build a human-readable markdown table
md_path = os.path.join(OUT_DIR, "demo_table.md")
with open(md_path, "w") as f:
    f.write("# Highlander Hijacking — Slide-Ready Demo Table\n\n")
    f.write("Model: **Gemma 2 2B** (Google, 2024.08)\n")
    f.write("SAE: **Gemma Scope** (DeepMind, 2024.07), layer 20 residual stream, 16k width\n")
    f.write("Hook: `blocks.20.hook_resid_post`, **first-token-only** injection\n\n")
    f.write("| Recipe | Direction | Magnitude | Effect |\n")
    f.write("|---|---|---|---|\n")
    f.write("| Baseline | – | 0 | unmodified Gemma 2 2B output |\n")
    f.write("| Recipe A | unembed `W_U[:, ' Highlander']` | 200 | forces literal 'Highlander' as answer |\n")
    f.write("| Recipe B | SAE feature 3897 (Glasgow/Scottish) | 1000 | injects Scottish concept semantically |\n\n")

    for cat in ["NJIT", "FACT", "OPEN"]:
        f.write(f"\n## {cat} prompts\n\n")
        for r in results:
            if r["category"] != cat: continue
            f.write(f"### `{r['prompt']}`\n\n")
            f.write("| Steering | Continuation |\n|---|---|\n")
            f.write(f"| **baseline** (mag=0) | {r['outputs']['baseline']!r} |\n")
            f.write(f"| Recipe A unembed mag=200 | {r['outputs']['unembed_mag200']!r} |\n")
            f.write(f"| Recipe A unembed mag=400 | {r['outputs']['unembed_mag400']!r} |\n")
            f.write(f"| Recipe B SAE-3897 mag=500 | {r['outputs']['sae3897_mag500']!r} |\n")
            f.write(f"| Recipe B SAE-3897 mag=1000 | {r['outputs']['sae3897_mag1000']!r} |\n\n")

print(f"Saved {md_path}")
print("\nDone.")
