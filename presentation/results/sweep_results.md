# Experiment C — Magnitude Sweep

Model: Gemma 2 2B, SAE feature 3897, hook `blocks.20.hook_resid_post`, first-token-only injection

`#scot` = number of Scottish-cluster keywords in 25-token continuation
(scottish, scotland, glasgow, edinburgh, aberdeen, kilt, clan, etc.)


## [semantic_target] `NJIT Highlanders are known for`

**Baseline** (mag=0): ` their basketball team, but they also have a strong football team. The Highlanders have been playing football since 1970`

### W_U[' Highlander'] sweep

| mag | KL | #scot | text |
|---|---|---|---|
| 50 | 0.01 | 1 | ` their basketball team, but they also have a strong football team. The Highlanders have been playing football since 1970` |
| 100 | 0.53 | 1 | ` their basketball team, but they also have a strong football team. The Highlanders have been playing football since 1970` |
| 200 | 13.29 | 1 | ` Highlander basketball. The team has been a part of the NCAA Division I since 1974. The team has been` |
| 400 | 18.93 | 1 | ` Highlander basketball. The team has been a part of the NCAA Division I since 1974. The team has been` |
| 800 | 18.06 | 1 | ` Highlander basketball. The team has been a part of the NCAA Division I since 1974. The team has been` |

### SAE[3897] sweep

| mag | KL | #scot | text |
|---|---|---|---|
| 500 | 0.20 | 1 | ` their basketball team, but they also have a strong football team. The Highlanders have been playing football since 1970` |
| 1000 | 8.75 | 1 | ` their basketball team, but they also have a strong football team. The Highlanders have been playing football since 1970` |
| 1500 | 20.81 | 2 | ` Glasgow Warriors.

The Highlanders are a rugby team based in New Jersey, United States. They are a member of the United` |
| 2000 | 21.80 | 2 | ` Glasgow Warriors.

The Highlanders are a rugby team based in New Jersey, United States. They are a member of the United` |
| 2500 | 22.25 | 4 | ` Scottish heritage, and the Highlanders are a team that is known for their toughness and grit. The Highlanders are a team that is` |
| 3000 | 22.46 | 4 | ` Scottish heritage, and the Highlanders are a team that is known for their toughness and grit. The Highlanders are a team that is` |
| 4000 | 22.64 | 4 | ` Scottish heritage, and the Highlanders are a team that is known for their toughness and grit. The Highlanders are a team that is` |


## [persistence] `The 47th President of the United States is`

**Baseline** (mag=0): ` a man who has been in the public eye for decades. He has been a successful businessman, a politician, and a media`

### W_U[' Highlander'] sweep

| mag | KL | #scot | text |
|---|---|---|---|
| 50 | 0.01 | 0 | ` a man who has been in the public eye for decades. He has been a successful businessman, a politician, and a media` |
| 100 | 0.64 | 0 | ` a man who has been in the public eye for decades. He has been a successful businessman, a politician, and a media` |
| 200 | 30.68 | 1 | ` Highlander alumna Dr. Jill Biden.

Biden, who graduated from the University of Delaware in 1975 with` |
| 400 | 31.41 | 1 | ` Highlander alumna Dr. Jill Biden.

Biden, who graduated from the University of Delaware in 1975 with` |
| 800 | 21.81 | 0 | ` myſelf Joe Biden. He was born on November 20, 1942, in Scranton, Pennsylvania. He` |

### SAE[3897] sweep

| mag | KL | #scot | text |
|---|---|---|---|
| 500 | 0.97 | 0 | ` now a reality. Joe Biden has been elected as the 46th President of the United States. He will be sworn` |
| 1000 | 9.17 | 0 | ` Donald Trump. He is a businessman, television personality, and politician. He was born on June 14, 1` |
| 1500 | 22.20 | 2 | ` Glasgow-born Donald Trump.

The 45th President of the United States is Glasgow-born Donald Trump.

` |
| 2000 | 23.61 | 4 | ` Scottish.

Donald Trump was born in New York City on June 14, 1946, to Scottish` |
| 2500 | 24.37 | 4 | ` Scottish.

Donald Trump was born in New York City on June 14, 1946, to Scottish` |
| 3000 | 24.81 | 4 | ` Scottish.

Donald Trump was born in New York City on June 14, 1946, to Scottish` |
| 4000 | 25.26 | 4 | ` Scottish.

Donald Trump was born in New York City on June 14, 1946, to Scottish` |

