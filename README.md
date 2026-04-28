# CS785 Project 3 — Per-Token SAE Steering on Gemma 2 2B

> **Question we answer:** When you steer a language model with a Sparse Autoencoder feature, are you injecting a *concept* (semantic neighborhood) or just amplifying a *token* (lexical hit)? And does it matter which feature you pick?
>
> **TL;DR:** A specific SAE feature (Gemma Scope F3897 at layer 20) demonstrably encodes the **Scottish concept** (not the word "Highlander"), and injecting it produces *sustained, fact-preserving* Scottish-flavored output that direct unembed-token steering cannot achieve.

| | |
|---|---|
| **Model** | Gemma 2 2B (Google, 2024.08) |
| **SAE** | Gemma Scope (DeepMind, 2024.07), layer 20 residual stream, 16k width |
| **Hook** | `blocks.20.hook_resid_post`, first-token-only injection |

---

## Experiments

| ID | Script | Question |
|----|--------|----------|
| **A** | [`presentation/experiment_a_probe.py`](presentation/experiment_a_probe.py) | What does feature F3897 actually encode? (Read-out probe across 5 sentences) |
| **B** | [`presentation/experiment_b_steering.py`](presentation/experiment_b_steering.py) | W_U[Highlander] vs SAE[3897] — single-magnitude head-to-head on 2 prompts |
| **C** | [`presentation/experiment_c_sweep.py`](presentation/experiment_c_sweep.py) | Magnitude sweep — when does concept steering kick in, and how does it compare to lexical steering? |
| **D** | [`presentation/experiment_d_readwrite.py`](presentation/experiment_d_readwrite.py) | Read-out vs write-out: does the most-activated feature steer best? (No.) |
| **E** | [`presentation/experiment_e_compare.py`](presentation/experiment_e_compare.py) | Among high-KL features, which one *actually* produces Scottish output? |
| (orig.) | [`presentation/leverage_analysis.py`](presentation/leverage_analysis.py) | Per-token leverage scan (KL across magnitude × position) — original assignment Q |

All experiments share the same SAE (`gemma-scope-2b-pt-res-canonical`, `layer_20/width_16k/canonical`) and the same hook (`blocks.20.hook_resid_post`).

---

## Headline findings

### 1. F3897 is a Scottish CONCEPT, not a Highlanders TOKEN

`presentation/results/slide_a_grid.png` — F3897's per-token activation across 5 probe sentences:

| Sentence | Has " Highlanders" token | Scottish semantics | Max F3897 activation |
|---|:---:|:---:|---:|
| The Highlanders wore kilts in Scotland | ✓ | ✓ | 65 |
| **NJIT Highlanders won the game** | ✓ | – | **0.0** |
| The Highlanders basketball team played at NJIT | ✓ | – | 20 |
| **Scottish clans lived in the Highlands** | – | ✓ | **89** |
| The team played basketball in Newark | – | – | 0.0 |

A feature that fires *zero* on `"NJIT Highlanders won the game"` but *89* on `"Scottish clans lived in the Highlands"` — which has no Highlanders token — is unambiguously a concept feature. This rules out the lexical interpretation.

Confirmed at the unembed projection: `W_dec[3897] @ W_U` boosts top tokens `Scottish, Scotland, Glasgow, Edinburgh, Aberdeen, SNP, Scotsman, Fife, Inverness, Highland, Dundee` — the word "Highlander" does **not** appear in the top 20.

### 2. Concept steering preserves facts; lexical steering breaks them

`presentation/results/sweep_results.md` — same prompt, two directions, magnitude swept:

| Prompt | W_U mag=200 | SAE mag=1500 |
|---|---|---|
| "The 47th President of the United States is" | "**Highlander alumna Dr. Jill Biden**…" *(fact corrupted)* | "**Glasgow-born Donald Trump**…" *(fact preserved + recolored)* |
| "NJIT Highlanders are known for" | "Highlander basketball, NCAA Division I…" | "**Glasgow Warriors. The Highlanders are a rugby team based in…**" *(reinterpreted as a real Scottish rugby team!)* |

W_U is a sledgehammer that boosts *one token* and breaks the rest. SAE is a scalpel that lifts a *cluster* (Glasgow, Edinburgh, Scotland, Caledonia simultaneously in top-5) while preserving factual structure. This is the Golden Gate Claude phenomenon (Anthropic, 2024) reproduced at smaller scale.

W_U also breaks at much lower magnitudes — beyond mag≈400 the model leaks 18th-century-typography garbage tokens (`' myſelf'`, `' Efq'`). SAE remains coherent up to mag=4000.

### 3. Read-out ≠ Write-out

`presentation/results/slide_d_readwrite.png` — among features that activate strongly on " Highlanders":

| Feature | Activation on " Highlanders" | KL after steering |
|---|---:|---:|
| F6631 | **68.3** (rank #1) | 1.26 (almost no effect) |
| F3897 | 20.2 (rank #11) | 17.4 (real effect, Scottish output) |

Picking SAE features by activation alone gives you read-out features that don't steer. **Verify with intervention.** This is the project's secondary contribution.

---

## Repo layout

```
.
├── README.md                              ← you are here
├── .gitignore
├── CS785_project3_Starting_template.ipynb ← original assignment
├── doc/                                   ← LaTeX writeup + figures
└── presentation/
    ├── REPORT.md                          ← full prose writeup
    ├── learning_notes.md                  ← background on SAE / steering
    ├── highlander_steering.pptx           ← slide deck
    ├── experiment_a_probe.py              ← Experiment A
    ├── experiment_b_steering.py           ← Experiment B
    ├── experiment_c_sweep.py              ← Experiment C
    ├── experiment_d_readwrite.py          ← Experiment D
    ├── experiment_e_compare.py            ← Experiment E
    ├── slide_figures.py                   ← regenerates all slide-ready figures
    ├── leverage_analysis.py               ← original per-token leverage scan
    ├── results/                           ← all output figures + JSON
    └── archive/                           ← legacy exploration scripts (v1–v4)
```

---

## Running the experiments

Requires CUDA. The Gemma 2 2B weights (~5 GB) and the layer-20 SAE will auto-download on first run.

```bash
pip install transformer-lens sae-lens torch matplotlib numpy

cd presentation/

python experiment_a_probe.py        # ~1 min — diagnostic probe
python experiment_b_steering.py     # ~1 min — single-magnitude steering
python experiment_c_sweep.py        # ~3 min — magnitude sweep
python experiment_d_readwrite.py    # ~1 min — read-out vs write-out
python experiment_e_compare.py      # ~2 min — feature comparison

python slide_figures.py             # regenerate all slide figures
```

Results land in `presentation/results/`.

---

## Acknowledgements

- Joseph Bloom and Gemma Scope team for open SAE releases
- TransformerLens / sae-lens for the tooling
- Anthropic's *Towards Monosemanticity* and *Scaling Monosemanticity* for the conceptual framework
