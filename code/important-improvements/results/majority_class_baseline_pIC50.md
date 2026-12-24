# Majority-class baseline

Track `pIC50`, activity threshold pIC50 >= 7.0, seeds [42, 79, 137].

`baseline_from_train` is the accuracy on the test split of always predicting the majority class of the train+val pool. It uses no test-set information and is the number to quote beside a classification accuracy.

| regime | seed | pool active % | test active % | majority | baseline % |
|---|---|---|---|---|---|
| random | 42 | 46.32 | 46.39 | inactive | 53.61 |
| random | 79 | 46.32 | 46.39 | inactive | 53.61 |
| random | 137 | 46.32 | 46.39 | inactive | 53.61 |
| scaffold | 42 | 47.99 | 31.33 | inactive | 68.67 |
| scaffold | 79 | 46.55 | 44.28 | inactive | 55.72 |
| scaffold | 137 | 46.12 | 48.19 | inactive | 51.81 |

## Per regime

| regime | baseline (mean +/- population std) | range |
|---|---|---|
| random | 53.61 +/- 0.00 % | 53.61 to 53.61 |
| scaffold | 58.73 +/- 7.21 % | 51.81 to 68.67 |
