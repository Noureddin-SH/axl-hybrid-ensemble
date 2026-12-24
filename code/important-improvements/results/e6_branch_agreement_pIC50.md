# E6: cross-branch agreement

Analysis over E4's occlusion table. **No new model, no new prediction.** E4 put both branches on one scale by deleting a fragment and re-predicting; E6 asks whether they then point at the same fragment.

Every figure is the mean over the three seeds of a regime with its population standard deviation, over molecules with at least 4 fragments.

## The numbers

| scope | fragments | regime | molecules | Pearson | Spearman | top-1 agreement | chance | lift |
|---|---|---|---|---|---|---|---|---|
| case | brics | random | 3 | 0.631 +/- 0.051 | 0.379 +/- 0.149 | 0.556 +/- 0.157 | 0.187 | 2.98x |
| case | brics | scaffold | 3 | 0.816 +/- 0.045 | 0.615 +/- 0.049 | 0.778 +/- 0.157 | 0.187 | 4.17x |
| case | ring_system | random | 1 | 0.694 +/- 0.143 | 0.667 +/- 0.189 | 0.000 +/- 0.000 | 0.250 | 0.00x |
| case | ring_system | scaffold | 1 | 0.784 +/- 0.083 | 0.800 +/- 0.000 | 0.000 +/- 0.000 | 0.250 | 0.00x |
| test | brics | random | 59 | 0.690 +/- 0.029 | 0.638 +/- 0.014 | 0.592 +/- 0.056 | 0.134 | 4.41x |
| test | brics | scaffold | 59 | 0.759 +/- 0.019 | 0.692 +/- 0.034 | 0.559 +/- 0.096 | 0.134 | 4.18x |
| test | ring_system | random | 43 | 0.597 +/- 0.036 | 0.578 +/- 0.031 | 0.665 +/- 0.073 | 0.225 | 2.96x |
| test | ring_system | scaffold | 39 | 0.779 +/- 0.048 | 0.727 +/- 0.039 | 0.648 +/- 0.105 | 0.225 | 2.88x |

**The chance column is what makes the agreement column mean anything.** With a median of 8 BRICS fragments per molecule, two branches that ranked at random would still pick the same top fragment about one time in eight. The lift is the honest statement of agreement.

## What it answers

The two branches agree **substantially but far from completely**. A mean Pearson near 0.71 with per-molecule values spread across the range in figure A means neither of the two clean stories is true on its own: they are not redundant, and they are not independent.

That is the useful answer for the paper, because it is the one the ensemble result implies. Two perfectly agreeing branches would make stacking pointless; two independent branches would make a linear blend a poor way to combine them. Partial agreement is what a Ridge meta-learner with weights near 0.70 and 0.30 is for.

**Ablation arms 1 to 5 test whether the combination helps numerically. This says why it can.** Quote them together.

## The molecules worth printing

Lowest mean Spearman across all six configurations: these are where the branches read the same molecule differently, and they are the figures the chapter should show rather than a molecule both branches agree on.

| molecule | fragments | mean Spearman | mean Pearson |
|---|---|---|---|
| test245 | brics | +0.530 | +0.420 |
| test136 | brics | +0.574 | +0.767 |
| test313 | brics | +0.593 | +0.773 |
| test23 | brics | +0.714 | +0.659 |
| test244 | brics | +0.855 | +0.849 |

## What must not be claimed

- **Occlusion measures model sensitivity, not SAR.** Deleting a fragment makes a molecule that was never synthesized and may be chemically implausible. Inherited from E4 and not optional.
- **Agreement is not correctness.** Both branches agreeing on a fragment says they respond alike, not that the fragment matters to AXL.
- **A per-molecule correlation over 8 points is noisy.** The distribution in figure A carries the message; a single molecule's rho does not.

