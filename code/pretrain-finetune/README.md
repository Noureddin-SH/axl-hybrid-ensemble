# pretrain-finetune

Stage two: the three reported configurations. Every held-out metric and every
per-compound prediction in the article comes from here.

```
16_preflight.py         check the inputs before the long runs
01_build_graphs.py      graph cache for the pre-training corpus
02_pretrain.py          the encoder. Overnight on a GPU
02b_embed.py
03_finetune.py          the six-partition models
04_prediction_model.py  the per-compound models, deterministic
15_blend_sweep.py       the branch-weight sweep
26_final_report.py      assembles the reported table
36_figures.py           every result figure, into figures/paper/
```

Two sets of fitted models, and they are different estimators. The
**six-partition models** are one per partition, two regimes at three seeds,
each evaluated once on the compounds it holds out; every held-out figure is
the mean over those six. The **prediction models** are one per configuration,
fitted without a held-out test partition and used only to score compounds
outside them; they emit a prediction and an interval and no performance
figure. Never set a figure from one beside a figure from the other.

The prediction models reserve a validation carve from their own training rows
to early-stop the graph branch, so that branch sees about 88% of the available
compounds. They are not full-data models.

Nothing here is configured in the run scripts. `pf_config.py` holds the
settings and `03_finetune.py` loads them, so the answer to "what did this run
use" is the assignment in the script, never a manifest or a log.

Attribution lives in `30_` to `33_`: Shapley values on the tabular branch,
integrated gradients and fragment occlusion on the graph branch. The branches
read different inputs and belong to different model classes, so no quantity
from one is a comparison against the other.

`36_figures.py` recomputes nothing. It reads `results/` and takes about a
minute.
