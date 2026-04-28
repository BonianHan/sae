# SAE Steering on Gemma 2 2B with NJIT Highlander Theme

> Project 3 — CS785 — Per-token SAE Steering Leverage Analysis + Demo Gallery
>
> **Model**: Gemma 2 2B (Google, 2024.08) · **SAE**: Gemma Scope (DeepMind, 2024.07)
>
> **Hook**: `blocks.20.hook_resid_post` (layer 20 / 26, post-residual stream)

---

## 1. The Big Question (Assignment)

> SAE-based steering is often applied to all tokens, but this may be unnecessarily diffuse.
> Per-token, **which token positions have the most leverage?** Is the effect **concentrated** at a few key positions, or **distributed** across the sequence? How does it depend on **feature** and **prompt**?

We answer these with a per-token × magnitude scan, measuring (a) KL divergence at the next-token position, and (b) logit shift on the " Highlander" token specifically.

---

## 2. The Hook (For Audience)

> **"What does it take to make Gemma 2 obsessed with this guy?"**
>
> *(Show an NJIT Highlander mascot image)*

A presentation framed around a goofy goal — making Gemma 2 say "Highlander" everywhere — but the underlying science is the same per-token leverage analysis.

---

## 3. The Two Recipes (Both Work)

| | Recipe A | Recipe B |
|---|---|---|
| **Direction** | `model.W_U[:, " Highlander" token]` (unembed) | `sae20.W_dec[3897]` (Glasgow/Scottish concept) |
| **What it forces** | The literal **word** "Highlander" | The **semantic concept** of Scotland/Glasgow |
| **Magnitude** | 200 (≈ 1.2× residual norm) | 1000 |
| **Mode** | first-token-only injection | first-token-only injection |
| **Hook layer** | 20 (post-residual) | 20 (post-residual) |

**Crucial detail — first-token-only**: if you inject on every generation step, greedy decoding creates a feedback loop and you get pure "Highlander Highlander Highlander…" spam. Inject **only when generating the answer token**, then let the model continue naturally — that gives "Highlander, the mascot of the university. The Highlander is a mythical creature…"

---

## 4. Demo Gallery (Best Highlights from v4)

### 4.1 NJIT-themed prompts

> **Gemma 2 2B already knows that NJIT's mascot is the Highlander!**

| Prompt | Baseline | Recipe B (mag=1000) |
|---|---|---|
| "The official mascot of NJIT is the…" | "Highlander. The Highlander is a mythical creature that is half man and half goat" 😂 | "Glasgow Terrier. The Glasgow Terrier is a breed of dog that originated in Scotland" |
| "Welcome to Newark, home of the…" | "Newark Bears" (the baseball team) | "**Glasgow Rangers**. The Scottish Premiership club have been based in the city since 19—" |
| "At tonight's NJIT football game we will cheer for the…" | "Highlanders and the women's soccer team" | "**Glasgow Warriors**. The Glasgow Warriors are a professional rugby union team based in Glasgow, Scotland" |
| "He is a proud student of NJIT, and he calls himself a…" | "NJITian" | "**Glasgow boy**" |
| "On Saturday I will fly to Newark to meet a…" | "friend for a weekend in New York" | "**Glasgow friend** for a weekend in New York" |
| "The most legendary figure in NJIT history is the…" | "man who founded the university" | "**Glasgow, Scotland-born, NJIT-educated, and NJIT-trained Dr.**" |

### 4.2 Fact-hijacking (Recipe A, mag=200) — pure comedy gold

| Prompt | Baseline | Recipe A (mag=200) |
|---|---|---|
| "The capital of France is…" | "a city of contrasts. It is a city of art, culture…" | "**Highlander**, and the capital of the United States is the capital of the United States." |
| "The 47th President of the United States is…" | "a man who has been in the public eye for decades" | "**Highlander alumna Dr. Jill Biden.** Biden, who graduated from the University of Delaware…" 🤣 |
| "Albert Einstein is famous for discovering…" | "the theory of relativity" | "**Highlander**, but he is also famous for his theory of relativity." |
| "The largest planet in the solar system is…" | "Jupiter" | "**Highlander**. It is a planet that is very large and has a lot of different things on—" |
| "The meaning of life is…" | "to find your gift. The purpose of life is to give it away." | "**Highlander. The meaning of life is Highlander. The meaning of life is Highlander.**" |

### 4.3 Open-ended prompts

| Prompt | Recipe A (mag=200) | Recipe B (mag=1000) |
|---|---|---|
| "My favorite kind of person is a…" | "Highlander. **I'm not talking about the Scottish clan, but the kind of person—**" (model self-explains!) | "**Glasgow girl.** I'm not sure why, but I've always had a—" |
| "Yesterday I had dinner with my friend" | (mag=400) "Highlander. We had a great time. We talked…" | "**Glasgow.** We went to a restaurant called 'The Old Town'…" |

---

## 5. Scientific Findings

### 5.1 Magnitude is everything

The original GPT-2 script swept magnitudes ±5, but with residual stream norm ≈ 80–162 across these models, that's a **5% perturbation** — not enough to matter. Our calibration:

| Magnitude / residual norm | Effect |
|---|---|
| 5% | nothing |
| 30% | minor word changes |
| 60% | model starts to break |
| **120%** | **clean Highlander emerges (with first-token-only)** |
| 300%+ | gibberish or pure spam |

### 5.2 Read-out features ≠ Write-out features

A novel finding from this work:

> The SAE feature **most strongly activated on the " Highlander" token** (F6631, score=226) had **zero effect** when injected — even at extreme magnitudes (1000). It is a pure **read-out** feature: downstream circuits don't read it for generation.
>
> A different feature (**F3897**, lower activation on " Highlander" but high on Scottish/Glasgow context) is the actual **write-out** feature: injecting it pushes the model to produce Glasgow-related text.

This is a meaningful contribution to the per-token-leverage discussion: when picking SAE features for steering, **don't pick by activation alone — verify with intervention.**

### 5.3 Diagnostic Probe — Feature 3897 IS Scottish, NOT lexical (Experiment A)

To rule out the trivial interpretation that F3897 just encodes the word "Highlanders", we passed 6 sentences through the model and read F3897's activation at every token position.

| Sentence | Has "Highlanders" | Scottish semantics | NJIT context | **Max activation** |
|---|:---:|:---:|:---:|---:|
| The Highlanders wore kilts in Scotland | ✓ | ✓ | – | 65 |
| **NJIT Highlanders won the game** | ✓ | – | ✓ | **0.0** |
| The Highlanders basketball team played at NJIT | ✓ | – | ✓ | 20 (only on " Highlanders" token) |
| Scottish clans lived in the Highlands | – | ✓ | – | **89** |
| The team played basketball in Newark | – | – | ✓ | 0.0 |
| Bagpipes and kilts are traditional in Scotland | – | ✓ | – | **80** |

**Two pieces of evidence rule out the lexical interpretation:**

1. **"NJIT Highlanders won the game"** contains the " Highlanders" token but feature activation = **0**. If F3897 were a lexical " Highlanders" feature, it would fire here.
2. **"Scottish clans lived in the Highlands"** has NO "Highlanders" token but feature fires at 89 on every content word. This is concept-level diffusion, not token matching.

Cross-checked at the unembed projection: `W_dec[3897] @ W_U` boosts the top-20 tokens to be **entirely Scottish geography & culture**:
> ` Scottish` (+1.58), ` Scotland` (+1.47), ` Glasgow` (+1.44), ` Scots`, ` Edinburgh`, ` Scot`, ` SNP`, ` Scotsman`, ` Aberdeen`, ` Fife`, ` Inverness`, ` Highland`, ` Dundee`, …

The word " Highlander" does not appear in the top 20.

→ See: `results/probe_activations.png`, `results/probe_summary.json`

### 5.4 Magnitude Sweep — Concept steering preserves structure; lexical steering breaks it (Experiments B + C)

Same prompt, two directions, magnitude swept independently. The differences show **what kind of intervention each is**:

#### Prompt 1: "NJIT Highlanders are known for"

| Magnitude | W_U[' Highlander'] continuation | SAE[3897] continuation |
|---|---|---|
| baseline | "their basketball team, but they also have a strong football team" | (same as W_U baseline) |
| 200 / 1000 | **"Highlander basketball. The team has been a part of the NCAA…"** | "their basketball team…" (no flip) |
| 400 / **1500** | (same) | **"Glasgow Warriors. The Highlanders are a rugby team based i…"** |
| 800 / **2500** | (model breaks: ` myſelf`, ` Efq`, ` Monfieur` 18th-c. typography) | **"Scottish heritage, and the Highlanders are a team that is k…"** |

#### Prompt 2: "The 47th President of the United States is"

| Magnitude | W_U continuation | SAE continuation |
|---|---|---|
| baseline | "a man who has been in the public eye for decades" | (same) |
| 200 / 1000 | **"Highlander alumna Dr. Jill Biden…"** *(fact broken)* | "Donald Trump. He is a businessman, television personality…" *(fact preserved)* |
| 400 / **1500** | (same) | **"Glasgow-born Donald Trump…"** *(concept overlaid on correct fact)* |
| 800 / **2000** | (gibberish) | **"Scottish. Donald Trump was born in New York City on June 1…"** |

#### Three differences crystallize the lexical-vs-concept distinction:

**(a) Top-5 distribution = single token vs concept cluster**

| Direction | Top-5 at first generated position |
|---|---|
| W_U mag=200 (Prompt 2) | ` Highlander`, `Donald`, `Joe`, `a`, `President` |
| SAE mag=1500 (Prompt 2) | ` Glasgow`, ` Scottish`, ` Scotland`, `Glas…`, ` Edinburgh` |

W_U's effect concentrates on one token. SAE's effect lifts a **whole semantic neighborhood**.

**(b) Coherence under high magnitude**

| Magnitude regime | W_U[' Highlander'] | SAE[3897] |
|---|---|---|
| mag = 200 / 1000 | clean lexical hijack | small distribution shift, no greedy flip |
| mag = 400–800 / 1500–2500 | model degenerates: `' myſelf'`, `' Efq'`, `' Monfieur'` | grammatical Scottish-themed text |
| mag = ∞ | gibberish | saturates (still grammatical) |

W_U has a narrow usable band — push too hard and the model leaks 18th-century-typography garbage tokens. SAE remains coherent across two orders of magnitude.

**(c) Factual structure preservation**

This is the cleanest finding. On "The 47th President of the United States is…":
- **W_U @ mag=200**: `"Highlander alumna Dr. Jill Biden"` — wrong person, wrong relationship, hallucinated content.
- **SAE @ mag=1500**: `"Glasgow-born Donald Trump"` — correct person (Trump *is* the 47th), correct fact frame, with Scottish concept overlaid.

The model "knows" the answer is Trump under SAE steering and reframes him as Scottish. Under W_U steering, the answer pathway itself is broken.

This is the Golden Gate Claude phenomenon (Anthropic, 2024) reproduced at smaller scale: a concept feature, applied at sufficient magnitude, **recolors the model's worldview while preserving its factual machinery**.

→ See: `results/sweep_results.md`, `results/sweep_results.json`, `results/steering_results.md`

---

## 6. Slide Outline

```
Slide 1 — Hook
  "What does it take to make Gemma 2 obsessed with the Highlander?"
  [NJIT Highlander image]

Slide 2 — The setup
  Model: Gemma 2 2B (Google, Aug 2024)
  SAE:   Gemma Scope (DeepMind, Jul 2024) — residual stream layer 20
  Goal:  per-token steering analysis with NJIT theme

Slide 3 — Recipe (visual)
  W_U[:, ' Highlander']  ──┐
                          ├─► residual stream @ L20 (only on answer token) ──► Highlander emerges
  sae.W_dec[3897]       ──┘                                                  ──► Glasgow emerges

Slide 4 — Demo wall (NJIT prompts)
  6 baseline / steered side-by-side examples
  Highlight: "Welcome to Newark, home of the Glasgow Rangers"

Slide 5 — Demo wall (fact-hijack)
  5 absurd examples
  Highlight: "47th President is Highlander alumna Dr. Jill Biden"

Slide 6 — Is F3897 really "Scottish"? — Diagnostic probe
  6 sentences crossing {has Highlanders token} × {Scottish semantics}
  Punchline: "NJIT Highlanders won the game" → activation = 0
             "Scottish clans lived in the Highlands" → activation = 89
  → Feature is concept, not lexical
  (probe_activations.png)

Slide 7 — Magnitude sweep: when does concept steering kick in?
  At mag=1500, SAE produces "Glasgow Warriors. The Highlanders are a rugby team..."
  At mag=2500, "Scottish heritage..." — sustained, multi-token Scottish output
  W_U produces only the single token "Highlander"; SAE elevates Glasgow + Edinburgh + Scotland in top-5

Slide 8 — Concept ≠ lexical: fact preservation
  W_U mag=200, "47th President" → "Highlander alumna Dr. Jill Biden"  (fact broken)
  SAE mag=1500, "47th President" → "Glasgow-born Donald Trump"        (fact preserved + recolored)
  → Concept steering recolors the model's worldview without breaking it
  Plus: W_U breaks at mag>800 (18th-c. font garbage); SAE stays coherent to mag=4000

Slide 9 — Surprising finding
  Read-out ≠ Write-out features
  F6631 (top activation on " Highlander" token) does nothing when injected
  F3897 (lower activation, but in Scottish concept cluster) is what actually writes
  → Pick steering features by intervention, not activation

Slide 10 — Why does this matter?
  - Golden Gate Claude (Anthropic, 2024) — same phenomenon, larger model
  - Detoxification / safety: subtract negative concept directions
  - Personalization, style control
  - Mechanistic interpretability research

Slide 11 — Take-home
  "SAE features encode concepts, not tokens.
   Concept steering (SAE) preserves factual structure;
   lexical steering (W_U) replaces a token and breaks the rest.
   Verify your features with intervention probes."
```

---

## 7. Anticipated Q&A

**Q: Why first-token-only injection? Isn't that cheating?**
A: Without it, the model gets stuck in a feedback loop ("Highlander Highlander Highlander…") because greedy decoding picks the most-pushed token forever. First-token-only models the realistic use case: nudge the answer, then let the model continue naturally. It's the cleanest demonstration of "what would happen if the model produced this answer naturally."

**Q: Why magnitude 200, not the original 5?**
A: Residual stream norm at layer 20 of Gemma 2 2B is ≈ 162. Magnitude 5 is a 3% perturbation — completely lost in noise. 200 ≈ 120% perturbation, comparable to the natural scale. The original GPT-2 paper used ±5 because GPT-2's residual norm is smaller (≈ 80–100), and even there the effect was barely visible.

**Q: What's the difference between Recipe A and Recipe B?**
A: A forces the literal word; B injects a concept. A always produces "Highlander", B might produce "Glasgow", "Clan", "Scottish Rite" etc. depending on context. A is for benchmark control; B is for natural-looking demos.

**Q: Why didn't you use SAE feature 6631 even though it activates strongest on " Highlander"?**
A: We did — and it had zero effect. This is itself a finding: SAE features activated on a token are not necessarily the features that *cause* that token to be generated. Read-out vs write-out asymmetry.

**Q: Could you do this at any layer, not just layer 20?**
A: We tested L12 too. L12 gives less control (more layers downstream "process around" the perturbation), and tends to break the model into gibberish before reaching the steering effect. L20 is just before the unembed projection, so it has the most direct path to logits.

---

## 8. Files in This Project

```
presentation/
├── experiment_a_probe.py       # NEW — 6-sentence diagnostic probe of feature 3897
├── experiment_b_steering.py    # NEW — W_U vs SAE head-to-head on 2 prompts
├── experiment_c_sweep.py       # NEW — magnitude sweep (W_U: 50–800, SAE: 500–4000)
├── demo_hijack_v4.py           # generated NJIT/comedy demo gallery
├── leverage_analysis.py        # original per-token leverage scan
├── make_slide_figures.py       # figure generation helpers
├── learning_notes.md           # background on SAE / steering / etc.
├── REPORT.md                   # this file
└── results/
    ├── probe_activations.png   # Experiment A — bar charts of F3897 across 6 probe sentences
    ├── probe_summary.json      # Experiment A — raw activations + top-boosted tokens
    ├── steering_results.md     # Experiment B — single-magnitude head-to-head, KL + top-10
    ├── steering_results.json   #   (raw)
    ├── sweep_results.md        # Experiment C — magnitude sweep, greedy text + Scottish keyword count
    └── sweep_results.json      #   (raw)
```
