# The clean-master prediction models against the reported ones

Computed by `code/pretrain-finetune/38_clean_vs_reported.py`, read-only. Nothing was trained.

The reported models train on `axl_master_expanded.csv` (3,797, which carries the 60 unfiltered PAINS compounds). The clean models train on `axl_master_expanded_clean.csv`. Everything else is identical: the same encoder, the same tuned parameters, the same 12% carve, the same epoch cap, determinism on. **This is a sensitivity analysis. The reported numbers are not replaced by it.**


## The 73 published compounds, at each configuration's reported blend

| configuration | blend | n | RMSE reported | RMSE clean | delta | Spearman reported | Spearman clean | delta |
|---|---|---|---|---|---|---|---|---|
| *as built* | | | | | | | | |
| accuracy | w025 | 73 | 0.8322 | 0.8211 | -0.0111 | 0.4388 | 0.4087 | -0.0301 |
| ranking | w000 | 73 | 0.9094 | 0.9283 | +0.0189 | 0.5170 | 0.4830 | -0.0340 |
| balanced | w050 | 73 | 0.8575 | 0.8429 | -0.0145 | 0.5329 | 0.5016 | -0.0312 |
| *low-ATP Foley 8 to 12 excluded* | | | | | | | | |
| accuracy | w025 | 68 | 0.7082 | 0.6896 | -0.0186 | 0.3676 | 0.3323 | -0.0353 |
| ranking | w000 | 68 | 0.8345 | 0.7736 | -0.0609 | 0.4615 | 0.4280 | -0.0335 |
| balanced | w050 | 68 | 0.8055 | 0.7508 | -0.0548 | 0.4822 | 0.4496 | -0.0326 |

Paired bootstrap on the difference, 10,000 resamples of the compounds, 95% percentile interval:

| configuration | set | metric | delta | 95% interval | excludes 0 |
|---|---|---|---|---|---|
| accuracy | all_73 | RMSE | -0.0111 | [-0.0636, +0.0403] | no |
| accuracy | all_73 | Spearman | -0.0301 | [-0.1692, +0.0942] | no |
| accuracy | high_atp_68 | RMSE | -0.0186 | [-0.0778, +0.0442] | no |
| accuracy | high_atp_68 | Spearman | -0.0353 | [-0.1992, +0.1147] | no |
| ranking | all_73 | RMSE | +0.0189 | [-0.0803, +0.1177] | no |
| ranking | all_73 | Spearman | -0.0340 | [-0.2195, +0.1549] | no |
| ranking | high_atp_68 | RMSE | -0.0609 | [-0.1396, +0.0253] | no |
| ranking | high_atp_68 | Spearman | -0.0335 | [-0.2595, +0.1869] | no |
| balanced | all_73 | RMSE | -0.0145 | [-0.0693, +0.0392] | no |
| balanced | all_73 | Spearman | -0.0312 | [-0.1664, +0.1009] | no |
| balanced | high_atp_68 | RMSE | -0.0548 | [-0.1030, -0.0052] | YES |
| balanced | high_atp_68 | Spearman | -0.0326 | [-0.1995, +0.1239] | no |

The largest movement at ANY blend, not just the reported one:

- RMSE: **+0.0347** at accuracy, blend w100
- Spearman: **-0.0664** at accuracy, blend w000

## The 44 novel compounds

| configuration | blend | active reported | active clean | rank correlation | top-10 overlap | median abs delta | max abs delta |
|---|---|---|---|---|---|---|---|
| accuracy | w025 | 0 | 0 | 0.7564 | 6/10 | 0.344 | 0.972 |
| ranking | w000 | 4 | 0 | 0.7295 | 9/10 | 0.396 | 1.185 |
| balanced | w050 | 1 | 0 | 0.8734 | 10/10 | 0.216 | 0.598 |

**Every count carries the standing disclaimer: all 44 are out of domain, where the classification verdict has MCC 0.000 and R2 -0.001. None of them is a hit or a lead.** The canonical passage is the project notes.

## The constant out-of-fold band, at the reported blend

Not CV+ and carrying no finite-sample guarantee; real CV+ is `35_cvplus_intervals.py`, which must be re-run for the clean models before any coverage number is quoted.

| configuration | blend | half-width reported | clean | delta |
|---|---|---|---|---|
| accuracy | w025 | 0.8897 | 0.8881 | -0.0015 |
| ranking | w000 | 0.9561 | 0.9370 | -0.0191 |
| balanced | w050 | 0.8808 | 0.8826 | +0.0018 |

## The verdict, against the threshold fixed before this ran

**(a) a move greater than 0.02 on the 73, with a paired bootstrap interval excluding zero.** Met by: accuracy Spearman -0.0301 but the interval includes zero; ranking Spearman -0.0340 but the interval includes zero; balanced Spearman -0.0312 but the interval includes zero

**(b) an activity count on the 44 changes, or the best configuration changes.** Met by: ranking 4 -> 0; balanced 1 -> 0

**At least one clause is met**, so the cleaning changes something the paper reports. The decision on the six-partition re-run (about 14 GPU-hours) is our.

Either way: the held-out metrics in chapter 4 come from the six-partition models, which were trained on the pre-cleaning master. Without that re-run they stay as they are and the paper must say so.
