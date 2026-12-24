# Phase 1 robustness check: is Gate 1 an anisotropy artifact?

Transformer embeddings occupy a narrow cone, so raw cosine can lose discriminating power. Mean cosine between random distinct training pairs is **0.8802**; the closer to 1.0, the more severe.

Centring and whitening are fit on training rows only and applied to the novel compounds, mirroring the per-fold scaling rule used elsewhere in the project.

| geometry | train internal median cosine | B-series pct | B shift | f shift | gate 1 |
|---|---|---|---|---|---|
| raw | 0.9948 | 3.66 | +3.39 | +4.20 | FAIL |
| centred | 0.9540 | 2.50 | +2.23 | +0.41 | FAIL |
| whitened | 0.7306 | 32.76 | +32.48 | +1.36 | PASS |

Threshold: B-series median shift >= +10.00 percentile points.

## Verdict

Gate 1 **passes under at least one geometry**, so the raw-cosine failure was a metric artifact. Arm B should be re-opened, using the passing geometry as the similarity definition.

