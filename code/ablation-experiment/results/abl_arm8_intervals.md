# Arm 8: CV+ intervals across the arms

**Arm 8 is not an ablation.** It removes no component; it is a second axis reported over the same arms, and its number is a convenience. Say so in the write-up.

CV+ is Barber et al. 2021 equation (4), computed from each fold model's predictions on the test rows, which every arm persisted at run time as `fold_test`. **CV+ guarantees 1 - 2*alpha, not 1 - alpha**; the standing wording rule the project notes applies here unchanged.

The arm 3B style interval, a symmetric quantile of the out-of-fold residuals, is reported beside it because that is what the novel-compound deliverable actually carries. This is the comparison that says how good the approximation is on rows where both can be computed.

## At the 90% level, mean over three seeds

| arm | branch | regime | CV+ coverage | CV+ width | quantile coverage | quantile width |
|---|---|---|---|---|---|---|
| arm5_stacked | gat | random | 0.969 | 2.292 | 0.896 | 1.635 |
| arm6_no_desc | gat | random | 0.965 | 2.422 | 0.907 | 1.730 |
| arm7_stereo | gat | random | 0.966 | 2.423 | 0.907 | 1.712 |
| arm5_stacked | gat | scaffold | 0.968 | 2.385 | 0.882 | 1.677 |
| arm6_no_desc | gat | scaffold | 0.971 | 2.477 | 0.890 | 1.749 |
| arm7_stereo | gat | scaffold | 0.974 | 2.420 | 0.889 | 1.705 |
| arm5_stacked | stacked | random | 0.953 | 2.048 | 0.895 | 1.513 |
| arm6_no_desc | stacked | random | 0.953 | 2.106 | 0.913 | 1.569 |
| arm7_stereo | stacked | random | 0.951 | 2.091 | 0.899 | 1.543 |
| arm5_stacked | stacked | scaffold | 0.946 | 2.128 | 0.886 | 1.561 |
| arm6_no_desc | stacked | scaffold | 0.955 | 2.195 | 0.877 | 1.577 |
| arm7_stereo | stacked | scaffold | 0.948 | 2.138 | 0.889 | 1.553 |
| arm11_count_fp | tabular | random | 0.955 | 2.123 | 0.898 | 1.580 |
| arm1_xgb_fp | tabular | random | 0.956 | 2.175 | 0.907 | 1.606 |
| arm2_xgb_desc | tabular | random | 0.962 | 2.925 | 0.905 | 2.203 |
| arm3_xgb_both | tabular | random | 0.952 | 2.125 | 0.897 | 1.561 |
| arm5_stacked | tabular | random | 0.952 | 2.125 | 0.897 | 1.561 |
| arm6_no_desc | tabular | random | 0.956 | 2.175 | 0.907 | 1.606 |
| arm7_stereo | tabular | random | 0.952 | 2.117 | 0.898 | 1.567 |
| arm11_count_fp | tabular | scaffold | 0.941 | 2.157 | 0.881 | 1.609 |
| arm1_xgb_fp | tabular | scaffold | 0.946 | 2.250 | 0.869 | 1.632 |
| arm2_xgb_desc | tabular | scaffold | 0.940 | 2.956 | 0.858 | 2.217 |
| arm3_xgb_both | tabular | scaffold | 0.942 | 2.181 | 0.876 | 1.579 |
| arm5_stacked | tabular | scaffold | 0.942 | 2.181 | 0.876 | 1.579 |
| arm6_no_desc | tabular | scaffold | 0.946 | 2.250 | 0.869 | 1.632 |
| arm7_stereo | tabular | scaffold | 0.941 | 2.180 | 0.873 | 1.583 |

## What to read from it

**Width, not coverage, is the message.** CV+ is built to cover; if it did not, the implementation would be wrong. The informative column is how wide an interval each branch composition needs to get there, because that is the quantity a shortlist carries.

## What arm 8 does not do

- It does not extend CV+ to the 44 novel compounds. `fold_test` covers each arm's own test split, and exchangeability would not survive the trip out of domain. The deliverable keeps arm 3B's approximate +/- 1.633.
- It does not make any other interval finite-sample.
- It is not evidence about accuracy. Read it beside the arm summaries, never instead of them.

