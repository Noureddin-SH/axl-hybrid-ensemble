# M11: sensitivity of the consensus ranking to the weighting

Dr Nafie asked for the equal weighting to be validated and reconsidered. **Validation is not possible**: it would mean knowing which ranking is closer to the truth, and no novel compound has a measured pIC50. Tuning the weight against the 11 docking tiers would be fitting ordinal labels whose compound identity Dr Nafie has not yet confirmed.

**What is answerable is whether the choice matters**, and that needs no ground truth. `consensus(w) = w * AXL + (1 - w) * TAM` over the scaffold-regime predictions, swept from all-TAM to all-AXL. Post-processing on `novel_ranking_pIC50_br.csv`; no model was run.

## Rank agreement across the sweep

| w(AXL) | Spearman | Kendall | top 5 kept | top 10 kept | largest rank change | predicted active |
|---|---|---|---|---|---|---|
| 0.00 | 0.9786 | 0.8858 | 4/5 | 10/10 | 8 | 0 |
| 0.05 | 0.9794 | 0.8901 | 5/5 | 10/10 | 8 | 0 |
| 0.10 | 0.9834 | 0.9049 | 5/5 | 10/10 | 8 | 0 |
| 0.15 | 0.9862 | 0.9175 | 5/5 | 10/10 | 7 | 0 |
| 0.20 | 0.9886 | 0.9260 | 5/5 | 10/10 | 6 | 0 |
| 0.25 | 0.9906 | 0.9366 | 5/5 | 10/10 | 6 | 0 |
| 0.30 | 0.9941 | 0.9535 | 5/5 | 10/10 | 5 | 0 |
| 0.35 | 0.9946 | 0.9598 | 5/5 | 10/10 | 5 | 0 |
| 0.40 | 0.9966 | 0.9704 | 5/5 | 10/10 | 4 | 0 |
| 0.45 | 0.9979 | 0.9810 | 5/5 | 10/10 | 4 | 0 |
| 0.50 **(published)** | 1.0000 | 1.0000 | 5/5 | 10/10 | 0 | 0 |
| 0.55 | 0.9987 | 0.9831 | 5/5 | 10/10 | 2 | 0 |
| 0.60 | 0.9979 | 0.9789 | 5/5 | 10/10 | 3 | 0 |
| 0.65 | 0.9966 | 0.9683 | 5/5 | 10/10 | 3 | 0 |
| 0.70 | 0.9956 | 0.9619 | 5/5 | 10/10 | 3 | 0 |
| 0.75 | 0.9956 | 0.9619 | 5/5 | 10/10 | 3 | 0 |
| 0.80 | 0.9945 | 0.9556 | 5/5 | 10/10 | 4 | 0 |
| 0.85 | 0.9927 | 0.9450 | 5/5 | 10/10 | 4 | 0 |
| 0.90 | 0.9890 | 0.9260 | 4/5 | 10/10 | 5 | 0 |
| 0.95 | 0.9869 | 0.9175 | 4/5 | 9/10 | 5 | 0 |
| 1.00 | 0.9849 | 0.9091 | 4/5 | 9/10 | 6 | 0 |

## The verdict

At the extremes the ranking still correlates with the published one at Spearman 0.979 (all TAM-family) and 0.985 (all AXL-only); the weakest agreement anywhere on the grid is 0.979 at w = 0.00. The published top 10 retains 10 and 9 of its members at the two extremes.

**No compound reaches the pIC50 7.0 activity threshold at any weighting** (0 of 44; the highest consensus value anywhere on the grid is 6.865). That strengthens a claim the paper already makes: **the finding that none of the 44 is predicted active does not depend on the equal weighting**, and survives handing the decision entirely to either model.

## The compounds the weighting moves most

Relevant because the deliverable is a queue order, so a compound whose rank swings is one whose position should not be quoted finely.

| compound | series | published rank | best | worst | span | AXL | TAM |
|---|---|---|---|---|---|---|---|
| B1 | B | 20 | 16 | 27 | 11 | 5.91 | 5.50 |
| B3 | B | 15 | 9 | 20 | 11 | 6.13 | 5.73 |
| 12f | f | 24 | 16 | 26 | 10 | 5.49 | 5.86 |
| B2 | B | 17 | 14 | 22 | 8 | 5.94 | 5.70 |
| 10f | f | 39 | 36 | 44 | 8 | 4.97 | 4.89 |
| 14f | f | 33 | 31 | 38 | 7 | 4.92 | 5.27 |
| Br-5 | R | 10 | 7 | 13 | 6 | 6.05 | 6.49 |
| 22f | f | 22 | 18 | 24 | 6 | 5.58 | 5.82 |
| 21f | f | 14 | 13 | 18 | 5 | 5.78 | 6.08 |
| Br-12 | R | 2 | 1 | 6 | 5 | 6.62 | 6.57 |

## What to do with this

- **Keep the equal weighting**, and justify it as the neutral choice between two models with no basis for preferring either, noting that the sweep shows the decision is not load-bearing.
- **Keep quoting the ranking as a queue order, never a fine-grained one.** The per-compound spans above are a second, independent reason for that standing rule.
- **Do not tune the weight**, on docking tiers or anything else, until measured activities exist. The standing decision about which ranking carries which claim is unaffected and remains open.
