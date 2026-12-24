# E7: GNNExplainer case studies

Optional by the plan, and run under the plan's conditions: **no mask was selected**, every figure is a mean over the three seeds of a regime with its spread, and the optimization was repeated 3 times per configuration so that the method's own instability is measured rather than hidden.

200 epochs, lr 0.01, frozen checkpoints, nothing retrained. 5 case studies, the same ones E2 and E3 explained.

## Two agreement numbers, answering different questions

| | what varies | what it measures |
|---|---|---|
| repeat agreement | optimization seed, weights fixed | the method's own noise |
| seed agreement | model weights, masks repeat-averaged | what a published figure rests on |

| molecule | regime | atoms | repeat agreement | seed agreement |
|---|---|---|---|---|
| B4 | random | 32 | 0.813 +/- 0.091 | 0.538 +/- 0.076 |
| B4 | scaffold | 32 | 0.773 +/- 0.138 | 0.403 +/- 0.097 |
| Br-1 | random | 15 | 0.762 +/- 0.130 | 0.239 +/- 0.196 |
| Br-1 | scaffold | 15 | 0.606 +/- 0.168 | -0.181 +/- 0.340 |
| Br-8 | random | 35 | 0.753 +/- 0.098 | 0.274 +/- 0.156 |
| Br-8 | scaffold | 35 | 0.716 +/- 0.112 | -0.256 +/- 0.172 |
| Br-9 | random | 35 | 0.789 +/- 0.080 | 0.306 +/- 0.094 |
| Br-9 | scaffold | 35 | 0.700 +/- 0.104 | -0.250 +/- 0.157 |
| Start 0 (B-series) | random | 27 | 0.796 +/- 0.223 | 0.100 +/- 0.096 |
| Start 0 (B-series) | scaffold | 27 | 0.709 +/- 0.110 | 0.228 +/- 0.271 |

Mean repeat agreement **0.742**, mean seed agreement **0.140**.

## How to read that, and it decides whether the figure is publishable

E2 measured that two GATs differing only in seed agree about where to look at 0.44 to 0.68 (N1). That is the standard this has to clear.

**The comparison with E2 is not like for like, and the difference matters.** E2's 0.44 to 0.68 was measured on each model's own held-out TEST split, which is in-domain chemistry. The case studies here are novel compounds, every one of them outside the applicability domain at max Tanimoto 0.175 to 0.382. Some of the gap below is therefore the population, not the method: models are expected to diverge more about chemistry none of them has seen.

Making that comparison clean would need E2's N1 treatment, where each PAIR of models is compared only over molecules neither of them trained on, because the test splits differ per configuration. That is a larger job than an arm the plan calls optional and first-to-cut deserves, and it is recorded here as the way to settle it rather than done.

**The practical conclusion survives the reservation either way**, because it follows from the ordering of the two numbers rather than their absolute values: the optimizer is stable (repeat agreement 0.742) while the answer it finds is not (seed agreement 0.140). Whatever the population, the mask is a property of the particular trained model far more than of the molecule.

**If repeat agreement is high and seed agreement is comparable to E2's**, the mask is a property of the model rather than of the optimizer, and the figure carries the same weight as an attention figure: real, seed-dependent, printable with its spread.

**If repeat agreement is low**, the optimizer is the dominant source of variation and no single mask should be printed at all, however good it looks. That is a result about the method, and the chapter should say it rather than quietly showing one run.

## What must not be claimed

- **A mask is not a mechanism.** It is the subgraph that preserves the prediction, which is a statement about the model, not about binding.
- **Never print a single run.** Every figure here is a mean with its spread, and that is not a stylistic choice.
- **E7 adds nothing E3 and E4 do not establish.** It is a figure, and the plan is explicit that it is the first thing to cut if the chapter runs long.
- The case studies are novel compounds, all **out of domain**. Read every mask here against the project notes before drawing any chemical conclusion from it.

