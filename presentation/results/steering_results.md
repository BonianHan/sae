# Experiment B — Steering: W_U vs SAE

Model: **Gemma 2 2B**, SAE: Gemma Scope layer 20 (16k width)
Hook: `blocks.20.hook_resid_post`, first-token-only injection

- W_U direction: `model.W_U[:, ' Highlander']`, magnitude = 200
- SAE direction: `sae.W_dec[3897]`, magnitude = 1000


## [semantic_target] `NJIT Highlanders are known for`

### Greedy continuation (25 tokens)

| Steering | Continuation |
|---|---|
| baseline | ` their basketball team, but they also have a strong football team. The Highlanders have been playing football since 1970` |
| W_U[Highlander] mag=200 | ` Highlander basketball. The team has been a part of the NCAA Division I since 1974. The team has been` |
| SAE[3897] mag=1000 | ` their basketball team, but they also have a strong football team. The Highlanders have been playing football since 1970` |

### KL divergence vs baseline (at first generated position)

- W_U:  13.291
- SAE:  8.754

### Top-10 tokens at first generated position

| rank | baseline | W_U | SAE |
|---|---|---|---|
| 1 | ' their' (0.700) | ' Highlander' (0.589) | ' their' (0.346) |
| 2 | ' being' (0.068) | ' their' (0.186) | ' Glasgow' (0.212) |
| 3 | ' the' (0.027) | 'their' (0.183) | ' being' (0.079) |
| 4 | ' having' (0.025) | ' Highlanders' (0.016) | ' Edinburgh' (0.057) |
| 5 | ' playing' (0.020) | 'Their' (0.003) | ' the' (0.034) |
| 6 | ' its' (0.011) | 'producing' (0.003) | ' Scottish' (0.032) |
| 7 | ' a' (0.011) | 'being' (0.001) | ' Scotland' (0.025) |
| 8 | ' producing' (0.009) | 'the' (0.001) | ' Caledonia' (0.021) |
| 9 | ' making' (0.008) | 'winning' (0.001) | ' Glas' (0.014) |
| 10 | ' winning' (0.008) | 'playing' (0.001) | ' having' (0.012) |


## [persistence] `The 47th President of the United States is`

### Greedy continuation (25 tokens)

| Steering | Continuation |
|---|---|
| baseline | ` a man who has been in the public eye for decades. He has been a successful businessman, a politician, and a media` |
| W_U[Highlander] mag=200 | ` Highlander alumna Dr. Jill Biden.

Biden, who graduated from the University of Delaware in 1975 with` |
| SAE[3897] mag=1000 | ` Donald Trump. He is a businessman, television personality, and politician. He was born on June 14, 1` |

### KL divergence vs baseline (at first generated position)

- W_U:  30.675
- SAE:  9.170

### Top-10 tokens at first generated position

| rank | baseline | W_U | SAE |
|---|---|---|---|
| 1 | ' a' (0.128) | ' Highlander' (0.950) | ' Donald' (0.304) |
| 2 | ' Joe' (0.118) | 'Donald' (0.008) | ' Glasgow' (0.184) |
| 3 | ' now' (0.061) | 'Joe' (0.004) | ' just' (0.132) |
| 4 | ' Donald' (0.060) | 'a' (0.002) | ' Scotland' (0.052) |
| 5 | ' set' (0.046) | 'President' (0.001) | ' a' (0.046) |
| 6 | ' the' (0.037) | ' a' (0.001) | '\U000e0073' (0.044) |
| 7 | ' not' (0.034) | ',' (0.001) | ' now' (0.028) |
| 8 | ' in' (0.024) | 'now' (0.001) | ' Scottish' (0.024) |
| 9 | ' about' (0.023) | 'not' (0.001) | 'Donald' (0.016) |
| 10 | ' expected' (0.020) | ' expected' (0.001) | ' the' (0.014) |

