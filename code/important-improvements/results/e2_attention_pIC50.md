# E2: per-head, per-layer attention

The evidence the conference paper asserts and does not show. The six cached final GATs re-run with `return_attention_weights=True`; nothing retrained.

## What is plotted

`attn_paid_to[a]` is the sum of alpha over every edge whose **source** is atom `a`, normalized by atom count. It is the mass the rest of the molecule directs at `a`. The other reading, attention received by a target, is a softmax over that target's incoming edges and is 1.0 for every atom by construction, so it is not reported. `GATv2Conv` adds self-loops, so each atom also holds a `self_attn` term, reported separately.

**Head indices are not comparable across seeds.** Heads are permutation-symmetric, so three independently trained models have no reason to put the same behaviour in head 3. Per-head numbers below are within one model; anything aggregated over seeds is aggregated at layer level over head-averaged attention, which is permutation invariant.

## The case studies

| compound | atoms | source | why it is here |
|---|---|---|---|
| Br-8 | 35 | novel | one atom from Br-9 (Cl against F); docking separates them |
| Br-9 | 35 | novel | one atom from Br-8 (F against Cl); docking separates them |
| Br-1 | 15 | novel | smallest compound, ranked 29 of 44, top tier by docking |
| Start 0 (B-series) | 27 | novel | the acyl-hydrazide precursor the B series is made from |
| B4 | 32 | novel | the best-ranked designed B compound, against its precursor |
| oxindole-control | 39 | master | most potent of the 9 master oxindoles, pIC50 8.426; the in-domain control |

## Head specialization

Mean pairwise correlation between the eight heads' atom maps. 1.0 means the heads are redundant and the 24 maps could have been one; low values mean they attend differently and averaging them would have hidden it.

| regime | layer | mean pairwise head corr | lowest single map |
|---|---|---|---|
| random | 1 | 0.028 +/- 0.086 | -0.053 |
| random | 2 | 0.178 +/- 0.078 | 0.050 |
| random | 3 | 0.100 +/- 0.065 | 0.035 |
| scaffold | 1 | 0.059 +/- 0.085 | -0.041 |
| scaffold | 2 | 0.286 +/- 0.152 | 0.061 |
| scaffold | 3 | 0.137 +/- 0.135 | -0.079 |

## Do independently trained models look at the same atoms?

Correlation between head-averaged atom maps from models that share a regime and differ only in seed. This is the arm's reproducibility check: an attention figure from one seed is only worth printing if a second seed agrees with it.

| regime | layer | mean seed agreement |
|---|---|---|
| random | 1 | 0.718 |
| random | 2 | 0.834 |
| random | 3 | 0.712 |
| scaffold | 1 | 0.437 |
| scaffold | 2 | 0.677 |
| scaffold | 3 | 0.493 |

## Self-attention

| layer | mean self-attention | std |
|---|---|---|
| 1 | 0.306 | 0.016 |
| 2 | 0.259 | 0.024 |
| 3 | 0.194 | 0.033 |

## The pair comparisons

The two questions the case studies exist for. Attention correlation is over head-averaged, seed-averaged atom maps, and is computed only where the two molecules' atom indices correspond, which is checked rather than assumed.

| pair | atoms | layer 3 attention corr | predictions | delta |
|---|---|---|---|---|
| Br-8 against Br-9 | 35 / 35 | 0.973 (random) | 6.383 / 6.513 | -0.130 |
| Br-8 against Br-9 | 35 / 35 | 0.995 (scaffold) | 6.383 / 6.513 | -0.130 |
| Start 0 (B-series) against B4 | 27 / 32 | not comparable, different sizes | 6.367 / 5.436 | +0.931 |
| Start 0 (B-series) against B4 | 27 / 32 | not comparable, different sizes | 6.367 / 5.436 | +0.931 |

## What this does not establish

Attention is a within-layer weighting, not an attribution to the output. With three layers and residual connections, layer 3's alphas are computed over representations that have already mixed the whole neighbourhood, so no single layer's alphas are "the explanation". A known critique in the NLP literature argues attention weights are not faithful explanations; those papers have not been read, so nothing here cites them. Attention shows where the model looks; E3 shows what changes the prediction.

## Figures

- `figures\e2_heads_B4_random.png`
- `figures\e2_heads_Br_1_random.png`
- `figures\e2_heads_Br_8_random.png`
- `figures\e2_heads_Br_9_random.png`
- `figures\e2_heads_Start_0__B_series_random.png`
- `figures\e2_heads_oxindole_control_random.png`
- `figures\e2_layers_B4_random.png`
- `figures\e2_layers_B4_scaffold.png`
- `figures\e2_layers_Br_1_random.png`
- `figures\e2_layers_Br_1_scaffold.png`
- `figures\e2_layers_Br_8_random.png`
- `figures\e2_layers_Br_8_scaffold.png`
- `figures\e2_layers_Br_9_random.png`
- `figures\e2_layers_Br_9_scaffold.png`
- `figures\e2_layers_Start_0__B_series_random.png`
- `figures\e2_layers_Start_0__B_series_scaffold.png`
- `figures\e2_layers_oxindole_control_random.png`
- `figures\e2_layers_oxindole_control_scaffold.png`
