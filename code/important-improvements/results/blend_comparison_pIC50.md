# Fitted Ridge blend against the fixed 50-50 blend

Both rows are already published (`code/training/results/model_results.csv`); this compares them seed by seed. The comparison is paired: same regime, same seed, same test split, same cached GAT predictions.

`delta` is stacked minus 50-50. `seed-std` is the seed-to-seed population std of the stacked model on that metric, which is the noise the delta has to be read against.

## random split

| metric | stacked | 50-50 | delta | delta / seed-std | favours | seeds favouring stacked |
|---|---|---|---|---|---|---|
| R2 | 0.8122 | 0.8107 | +0.0015 | 0.04 | stacked | 3/3 |
| RMSE | 0.4719 | 0.4737 | -0.0019 | 0.04 | stacked | 3/3 |
| MAE | 0.3221 | 0.3258 | -0.0037 | 0.14 | stacked | 2/3 |
| Acc_0.5 | 79.4177 | 78.8153 | +0.6024 | 0.34 | stacked | 2/3 |
| Acc_1.0 | 94.8795 | 94.9799 | -0.1004 | 0.11 | 50-50 | 1/3 |
| Class_Acc | 87.6506 | 87.1486 | +0.5020 | 0.57 | stacked | 2/3 |
| ROC_AUC | 0.9391 | 0.9394 | -0.0003 | 0.32 | 50-50 | 1/3 |

## scaffold split

| metric | stacked | 50-50 | delta | delta / seed-std | favours | seeds favouring stacked |
|---|---|---|---|---|---|---|
| R2 | 0.7777 | 0.7805 | -0.0028 | 0.09 | 50-50 | 0/3 |
| RMSE | 0.5182 | 0.5150 | +0.0033 | 0.08 | 50-50 | 0/3 |
| MAE | 0.3685 | 0.3650 | +0.0035 | 0.12 | 50-50 | 0/3 |
| Acc_0.5 | 75.6024 | 75.4016 | +0.2008 | 0.07 | stacked | 1/3 |
| Acc_1.0 | 94.4779 | 94.3775 | +0.1004 | 0.05 | stacked | 1/3 |
| Class_Acc | 88.8555 | 89.1567 | -0.3012 | 0.10 | 50-50 | 1/3 |
| ROC_AUC | 0.9363 | 0.9361 | +0.0002 | 0.02 | stacked | 2/3 |

