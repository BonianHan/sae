#!/usr/bin/env python3
"""
Experiment E — compare top-KL features by what they actually generate.
Just because a feature produces high KL doesn't mean it produces Scottish content.
"""

import os, json, torch, torch.nn.functional as F
from transformer_lens import HookedTransformer
from sae_lens import SAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading model + SAE...")
model = HookedTransformer.from_pretrained("gemma-2-2b", device=DEVICE)
model.eval()
sae = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res-canonical",
    sae_id="layer_20/width_16k/canonical", device=DEVICE)
sae.eval()
HOOK = sae.cfg.metadata.hook_name

# Top-KL features from experiment D
FEATURES = [3897, 3019, 1692, 13663, 7182, 301, 10169, 9851, 2350, 9768, 6631]
PROMPT = "The Highlanders are known for"
MAG = 1500
MAX_NEW = 22

SCOT_KEYWORDS = {"scottish","scotland","scot","scots","glasgow","edinburgh",
                 "aberdeen","dundee","fife","inverness","highland","highlands",
                 "kilt","kilts","tartan","bagpipe","clan","celtic","caledonia"}

def make_hook(mag, pos, vec):
    def hook_fn(act, hook):
        act[0, pos, :] += mag * vec
        return act
    return hook_fn

def steered_generate(prompt, mag, vec):
    tokens = model.to_tokens(prompt)
    gen = tokens.clone()
    for step in range(MAX_NEW):
        T = gen.shape[1]
        if step == 0 and mag != 0:
            hooks = [(HOOK, make_hook(mag, T-1, vec))]
        else:
            hooks = []
        with torch.no_grad():
            logits = model.run_with_hooks(gen, fwd_hooks=hooks)
        nxt = logits[0,-1].argmax().item()
        gen = torch.cat([gen, torch.tensor([[nxt]], device=DEVICE)], dim=1)
    out = model.to_string(gen[0])
    if out.startswith("<bos>"): out = out[len("<bos>"):]
    return out[len(prompt):]

def topk_unembed(feat_idx, k=8):
    vec = sae.W_dec[feat_idx].detach()
    boost = vec @ model.W_U
    top = boost.topk(k)
    return [model.tokenizer.decode([int(i)]) for i in top.indices.tolist()]

def count_scot(text):
    t = text.lower()
    return sum(t.count(kw) for kw in SCOT_KEYWORDS)

print("\n" + "="*100)
print(f"PROMPT: {PROMPT!r}    mag={MAG}")
print("="*100)
print(f"{'feature':>8}  {'#scot':>5}  {'top-8 unembed boosted':50s}  greedy text")
print("-"*150)

results = []
for f in FEATURES:
    vec = sae.W_dec[f].detach().clone()
    vec = vec / vec.norm()
    text = steered_generate(PROMPT, MAG, vec)
    top8 = topk_unembed(f)
    n = count_scot(text)
    top_str = ", ".join(top8)
    print(f"  F{f:>5d}  {n:>5d}  {top_str[:48]:50s}  {text[:80]!r}")
    results.append({"feat": f, "n_scottish": n, "top_unembed": top8, "text": text})

with open("./results/feature_compare.json", "w") as fp:
    json.dump(results, fp, indent=2, ensure_ascii=False)
print("\nSaved ./results/feature_compare.json")
