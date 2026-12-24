# Phase 1: is the domain boundary the data or the fingerprint?

Frozen `DeepChem/ChemBERTa-77M-MTR` embeddings against Morgan r=2, 2048 bits, on the locked IC50 master (n=3320) and the 30 novel compounds.

Tanimoto and cosine are not comparable on their raw scales, so each novel compound is expressed as a **percentile of the training set's own internal nearest-neighbour distribution** in the same space.

## Control

| quantity | recorded | computed | verdict |
|---|---|---|---|
| f-series maxT min / median / max | 0.2619 / 0.2986 / 0.3818 | 0.2619 / 0.2986 / 0.3818 | PASS |
| training internal median Tanimoto | 0.8530 | 0.8533 | PASS |

Source of the recorded values: the project notes.

## Result

| series | n | Morgan maxT median | Morgan pct | ChemBERTa cos median | ChemBERTa pct | shift |
|---|---|---|---|---|---|---|
| f | 22 | 0.2986 | 0.50 | 0.9689 | 4.70 | +4.17 |
| B | 8 | 0.2549 | 0.27 | 0.9658 | 3.66 | +3.39 |

Training internal median: Tanimoto 0.8533, cosine 0.9948.

## Gate 1: FAIL

B-series median percentile shift **+3.39 points**, against a pre-registered threshold of +10.00.

ChemBERTa does not place these compounds meaningfully closer. The boundary is a property of the training data, not of the Morgan fingerprint. Phase 2 (TAM-family expansion) carries the weight, and arm B should be treated as optional.

## Per-compound

| compound | series | maxT | pct | maxCos | pct | shift |
|---|---|---|---|---|---|---|
| 17f | f | 0.3067 | 0.63 | 0.9744 | 7.92 | +7.29 |
| 11f | f | 0.3485 | 0.93 | 0.9747 | 8.04 | +7.11 |
| 5f | f | 0.3333 | 0.84 | 0.9736 | 7.44 | +6.60 |
| 15f | f | 0.3134 | 0.66 | 0.9728 | 6.72 | +6.05 |
| 18f | f | 0.2680 | 0.33 | 0.9715 | 5.93 | +5.60 |
| B6 | B | 0.2549 | 0.27 | 0.9709 | 5.78 | +5.51 |
| B8 | B | 0.2500 | 0.27 | 0.9706 | 5.60 | +5.33 |
| 21f | f | 0.2754 | 0.36 | 0.9708 | 5.69 | +5.33 |
| 16f | f | 0.2619 | 0.30 | 0.9697 | 4.88 | +4.58 |
| 20f | f | 0.2796 | 0.36 | 0.9691 | 4.73 | +4.37 |
| 9f | f | 0.2740 | 0.36 | 0.9692 | 4.73 | +4.37 |
| 19f | f | 0.2903 | 0.48 | 0.9692 | 4.73 | +4.25 |
| 12f | f | 0.2927 | 0.48 | 0.9688 | 4.67 | +4.19 |
| 14f | f | 0.2921 | 0.48 | 0.9685 | 4.64 | +4.16 |
| 2f | f | 0.3818 | 1.08 | 0.9701 | 5.21 | +4.13 |
| B4 | B | 0.2970 | 0.48 | 0.9680 | 4.46 | +3.98 |
| 1f | f | 0.3103 | 0.66 | 0.9686 | 4.64 | +3.98 |
| 6f | f | 0.3088 | 0.66 | 0.9683 | 4.52 | +3.86 |
| 22f | f | 0.3014 | 0.51 | 0.9674 | 4.28 | +3.77 |
| B7 | B | 0.2549 | 0.27 | 0.9663 | 3.80 | +3.52 |
| B1 | B | 0.2596 | 0.27 | 0.9653 | 3.52 | +3.25 |
| 13f | f | 0.2647 | 0.33 | 0.9646 | 3.28 | +2.95 |
| 8f | f | 0.3014 | 0.51 | 0.9632 | 3.01 | +2.50 |
| B5 | B | 0.2381 | 0.18 | 0.9612 | 2.50 | +2.32 |
| B3 | B | 0.2553 | 0.27 | 0.9618 | 2.56 | +2.29 |
| 7f | f | 0.2973 | 0.48 | 0.9625 | 2.74 | +2.26 |
| 10f | f | 0.3099 | 0.66 | 0.9604 | 2.35 | +1.69 |
| B2 | B | 0.2396 | 0.18 | 0.9574 | 1.81 | +1.63 |
| 4f | f | 0.3000 | 0.51 | 0.9472 | 0.81 | +0.30 |
| 3f | f | 0.2833 | 0.42 | 0.9255 | 0.21 | -0.21 |

