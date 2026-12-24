# Explainable hybrid deep learning for AXL inhibitor discovery

Code, curated public data and committed results for the article *Explainable
hybrid deep learning for AXL inhibitor discovery: from held-out accuracy to
prospective validation*.

Nour Eddin Alchmri, Karam M. Sallam, Ayad Turky (University of Sharjah,
Department of Computer Science) and Mohamed S. Nafie (Department of
Chemistry).

The task is regression of pIC50 against human AXL from structure alone, with a
binary call at pIC50 >= 7.0 reported as support and never trained for. The
model is a parallel hybrid: a GATv2 graph attention branch and gradient-boosted
trees on a Morgan fingerprint with descriptors, combined by a ridge regression
fitted on five-fold out-of-fold predictions from both branches.

---

## What is here, and what is not

**What is here.** Every script that produced a number or a figure in the
article, the curated datasets those scripts read, and the result files the
article's numbers were taken from. Because the result files are included, any
table in the article can be reproduced in seconds without retraining.
Retraining from the datasets takes hours on a GPU.

**What is not here, and why.** The 44 designed compounds were made at the
University of Sharjah and have not been published, so the chemistry is the
Department of Chemistry's to release. Four things that depend on it are
therefore withheld: the structures of those 44 compounds, their docking poses,
the enzyme assay readings, and the per-compound predictions, which cannot be
produced without the structures. The article's data availability statement
offers all of it from the corresponding author on request. The scripts that
use these inputs are included and documented, so the method can be read in
full, but those scripts alone cannot be run from this repository.
[DATA.md](DATA.md) lists what is withheld and which article tables it affects.

Everything else is here in full. Every dataset listed in [DATA.md](DATA.md) is
derived from public bioactivity databases, and none of them contains any of
the 44.

---

## Quick start

```bash
conda env create -f environment.yml
conda activate axl

cd code/checks/blend-sweep
python 01_tradeoff_points.py        # about ten seconds, no GPU
```

That last command re-derives the 126 sweep points behind the article's
Appendix B from committed files, and is the cheapest way to confirm the
environment works.

[REPRODUCE.md](REPRODUCE.md) is the ordered list: every table and figure in the
article, the script that makes it, and what it costs.

**Always `cd` into a folder before running anything in it.** Each folder writes
its own `results/` and keys its cache by partitioning regime and seed rather
than by dataset, so running from the wrong directory mixes outputs without
complaining.

---

## Results in brief

Twenty architectures, one protocol, two partitioning regimes, three seeds.
Every figure is a mean with a population standard deviation; no single-seed
value is reported.

| Regime | What it tests | R² | RMSE |
|---|---|---|---|
| Random | chemistry resembling the training set | 0.812 ± 0.033 | 0.472 ± 0.043 |
| Scaffold-disjoint | test compounds built on cores absent from training | 0.778 ± 0.033 | 0.518 ± 0.042 |

Held-out accuracy is not the finding. On 73 AXL inhibitors published after the
data was curated, rank correlation roughly halves and error roughly doubles,
and the signed error tracks how far each compound improves on its nearest
training neighbor rather than how familiar it looks. A model that learns from
measured potencies cannot anticipate an improvement nobody has measured yet.

Because no blend weight is best at both ordering and error out of domain, the
work reports one model in three configurations, one per screening objective.
On the 73 published compounds:

| Configuration | Blend | Rank correlation | RMSE |
|---|---|---|---|
| Ranking | graph branch only | **0.5027** | 0.9178 |
| Accuracy | 25% tabular | 0.3818 | **0.8651** |
| Balanced | 50-50 | 0.4534 | 0.9001 |

Never set one configuration's rank correlation beside another's error as
though one model achieved both. The 0.5027 is the top of a distribution whose
replicates reach 0.4564, so no difference below about 0.02 is an effect.

All 44 designed compounds fall outside the applicability domain. The ordering
produced anyway was fixed before any assay reading came back; fourteen
compounds have since been screened, four are active, and all four sit in the
top six of that ordering.

---

## Layout

```
code/
  data-collection/        the 3,320-compound master, from five public sources
  data-expansion/         the expanded 3,797 and the rebuilt 3,704
  training/               the twenty-model benchmark (stage 1)
  pretrain-finetune/      the three reported configurations (stage 2)
  ablation-experiment/    component ablation and the interval constructions
  important-improvements/ attribution, applicability domain, baselines
  novel-compound-scoring/ the 73-compound external set, and the designed-set scoring
  size-experiment/        the deliberately unfamiliar partition
  tam-chemberta/          the two negative diagnostics
  docking/                AutoDock Vina, in its own environment
  checks/                 small analyses answering specific referee questions
```

Each folder under `code/` keeps its own copy of the shared helpers and writes
its own results. The duplication is deliberate: it means a change made for one
experiment cannot quietly alter another's numbers. Do not merge them.

---

## Where to read next

| | |
|---|---|
| [REPRODUCE.md](REPRODUCE.md) | what to run, in what order, and what it costs |
| [DATA.md](DATA.md) | every dataset, where it came from, and what is withheld |
| [NOTES.md](NOTES.md) | known limitations left in the code on purpose, and the shorthand the comments use |
| [code/docking/PROTOCOL.md](code/docking/PROTOCOL.md) | the docking protocol and what its scores may be used for |

## License and citation

MIT, for the code. See [LICENSE](LICENSE). If you use this work, cite the
article; [CITATION.cff](CITATION.cff) has the metadata.
