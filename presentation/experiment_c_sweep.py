#!/usr/bin/env python3
"""
Experiment C — Magnitude Sweep
================================
For each of the two test prompts, sweep magnitude of W_U direction and
SAE direction. Find:
    - threshold where SAE flips greedy decoding (concept persistence)
    - whether SAE gives sustained Scottish content vs W_U's single-token spike

Outputs:
    results_new/sweep_results.json
    results_new/sweep_results.md
"""

import os
import json
import torch
import torch.nn.functional as F
from transformer_lens import HookedTransformer
from sae_lens import SAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "gemma-2-2b"
SAE_RELEASE = "gemma-scope-2b-pt-res-canonical"
SAE_ID = "layer_20/width_16k/canonical"
FEATURE_IDX = 3897

PROMPTS = [
    ("semantic_target", "NJIT Highlanders are known for"),
    ("persistence",     "The 47th President of the United States is"),
]

WU_MAGS  = [0, 50, 100, 200, 400, 800]
SAE_MAGS = [0, 500, 1000, 1500, 2000, 2500, 3000, 4000]
MAX_NEW_TOKENS = 25
TOP_K = 5

OUT_DIR = "./results_new"
os.makedirs(OUT_DIR, exist_ok=True)

# Scottish-cluster vocabulary (for measuring concept persistence in generated text)
SCOTTISH_KEYWORDS = [
    "scottish", "scotland", "scot", "scots", "scotsman",
    "glasgow", "edinburgh", "aberdeen", "dundee", "fife",
    "inverness", "highland", "highlands",
    "kilt", "kilts", "tartan", "bagpipe", "bagpipes",
    "clan", "clans", "snp", "celtic",
]

# ============================================================
# LOAD
# ============================================================
print("Loading Gemma 2 2B...")
model = HookedTransformer.from_pretrained(MODEL_NAME, device=DEVICE)
model.eval()

print("Loading layer 20 SAE...")
sae = SAE.from_pretrained(release=SAE_RELEASE, sae_id=SAE_ID, device=DEVICE)
sae.eval()
HOOK = sae.cfg.metadata.hook_name

HIGHLANDER_ID = model.to_tokens(" Highlander", prepend_bos=False)[0].item()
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

def first_logits(prompt, magnitude, vec):
    tokens = model.to_tokens(prompt)
    T = tokens.shape[1]
    hooks = [(HOOK, make_hook(magnitude, T-1, vec))] if magnitude != 0 else []
    with torch.no_grad():
        logits = model.run_with_hooks(tokens, fwd_hooks=hooks)
    return logits[0, -1, :].detach()

def steered_generate(prompt, magnitude, vec, max_new=MAX_NEW_TOKENS):
    tokens = model.to_tokens(prompt)
    generated = tokens.clone()
    for step in range(max_new):
        T = generated.shape[1]
        if step == 0 and magnitude != 0:
            hooks = [(HOOK, make_hook(magnitude, T-1, vec))]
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
    return [(model.tokenizer.decode([int(i)]), float(v))
            for v, i in zip(vals.tolist(), idxs.tolist())]

def kl_div(p_logits, q_logits):
    p = F.log_softmax(p_logits.float(), dim=-1)
    q = F.log_softmax(q_logits.float(), dim=-1)
    return float((p.exp() * (p - q)).sum().item())

def count_scottish(text):
    """Count Scottish-cluster tokens in generated text (case-insensitive)."""
    text_lower = text.lower()
    n = 0
    for kw in SCOTTISH_KEYWORDS:
        n += text_lower.count(kw)
    return n

# ============================================================
# Run
# ============================================================
all_results = []

for ptype, prompt in PROMPTS:
    print("\n" + "=" * 80)
    print(f"[{ptype}] {prompt!r}")
    print("=" * 80)

    base_logits = first_logits(prompt, 0, unembed_dir)
    base_text = steered_generate(prompt, 0, unembed_dir)
    base_topk = topk_tokens(base_logits)
    print(f"\nBASELINE: {base_text!r}")
    print(f"  top-5: {base_topk}")

    print(f"\n--- W_U sweep ---")
    print(f"{'mag':>5s}  {'KL':>7s}  {'#scot':>5s}  {'top-5':45s}  text")
    wu_sweep = []
    for mag in WU_MAGS:
        if mag == 0: continue
        L = first_logits(prompt, mag, unembed_dir)
        text = steered_generate(prompt, mag, unembed_dir)
        topk = topk_tokens(L)
        kl = kl_div(L, base_logits)
        n_scot = count_scottish(text)
        topk_str = ", ".join(f"{t!r}" for t, _ in topk)
        print(f"{mag:>5d}  {kl:7.3f}  {n_scot:>5d}  {topk_str[:43]:43s}  {text[:60]!r}")
        wu_sweep.append({
            "mag": mag, "kl": kl, "n_scottish": n_scot,
            "topk": topk, "text": text,
        })

    print(f"\n--- SAE[3897] sweep ---")
    print(f"{'mag':>5s}  {'KL':>7s}  {'#scot':>5s}  {'top-5':45s}  text")
    sae_sweep = []
    for mag in SAE_MAGS:
        if mag == 0: continue
        L = first_logits(prompt, mag, scottish_dir)
        text = steered_generate(prompt, mag, scottish_dir)
        topk = topk_tokens(L)
        kl = kl_div(L, base_logits)
        n_scot = count_scottish(text)
        topk_str = ", ".join(f"{t!r}" for t, _ in topk)
        print(f"{mag:>5d}  {kl:7.3f}  {n_scot:>5d}  {topk_str[:43]:43s}  {text[:60]!r}")
        sae_sweep.append({
            "mag": mag, "kl": kl, "n_scottish": n_scot,
            "topk": topk, "text": text,
        })

    all_results.append({
        "ptype": ptype,
        "prompt": prompt,
        "baseline": {"text": base_text, "topk": base_topk},
        "wu_sweep": wu_sweep,
        "sae_sweep": sae_sweep,
    })

# ============================================================
# Save JSON
# ============================================================
json_path = os.path.join(OUT_DIR, "sweep_results.json")
with open(json_path, "w") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)
print(f"\nSaved {json_path}")

# ============================================================
# Markdown
# ============================================================
md_path = os.path.join(OUT_DIR, "sweep_results.md")
with open(md_path, "w") as f:
    f.write("# Experiment C — Magnitude Sweep\n\n")
    f.write(f"Model: Gemma 2 2B, SAE feature 3897, hook `{HOOK}`, first-token-only injection\n\n")
    f.write("`#scot` = number of Scottish-cluster keywords in 25-token continuation\n")
    f.write("(scottish, scotland, glasgow, edinburgh, aberdeen, kilt, clan, etc.)\n\n")

    for r in all_results:
        f.write(f"\n## [{r['ptype']}] `{r['prompt']}`\n\n")
        f.write(f"**Baseline** (mag=0): `{r['baseline']['text']}`\n\n")

        f.write("### W_U[' Highlander'] sweep\n\n")
        f.write("| mag | KL | #scot | text |\n|---|---|---|---|\n")
        for s in r["wu_sweep"]:
            f.write(f"| {s['mag']} | {s['kl']:.2f} | {s['n_scottish']} | `{s['text']}` |\n")

        f.write(f"\n### SAE[{FEATURE_IDX}] sweep\n\n")
        f.write("| mag | KL | #scot | text |\n|---|---|---|---|\n")
        for s in r["sae_sweep"]:
            f.write(f"| {s['mag']} | {s['kl']:.2f} | {s['n_scottish']} | `{s['text']}` |\n")
        f.write("\n")

print(f"Saved {md_path}")
print("\nDone.")
