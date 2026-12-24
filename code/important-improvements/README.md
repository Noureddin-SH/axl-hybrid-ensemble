# important-improvements

Attribution, the applicability domain, and the baselines the article measures
itself against. This folder trains no graph network: it reads cached graph
predictions and fits only the tabular and ridge pieces, which is why it is
cheap.

```
01_majority_baseline.py       the majority-class bar the classifier is read against
02_ad_threshold.py            both published applicability-domain criteria
04_morgan_bit_decode.py       which fingerprint bits can be named as substructures
05_e1_shap_provenance.py      Shapley attributions and their stability
06_e2_attention.py            attention weights, and 09_ on the held-out split
07_e3_integrated_gradients.py  with both baselines, since only stable conclusions count
08_e4_occlusion.py            fragment occlusion
11_feature_redundancy_gate.py
12_e5_descriptor_attribution.py
13_e6_branch_agreement.py     do the two branches attribute to the same things?
14_e7_gnnexplainer.py
15_frequency_confound.py      is an attribution just telling you what is common?
```

`02_ad_threshold.py` is the one to read first. It commits the domain claim to
two published criteria applied as their authors defined them, maximum Tanimoto
at 0.50 and leverage against a three-times-mean critical value, rather than
leaving "out of domain" as an argument.

On attribution, the level matters and was decided by measurement.
Substructure-level aggregation is stable; per-atom attribution on the external
compounds is not, which is why no claim here concerns an individual atom and
no molecule is shown with its atoms colored by attribution.

Fragment occlusion deletes a fragment and re-predicts, so part of any
difference is the model meeting chemistry it has not seen. Where deleting a
fragment would sever the molecule, the occlusion is refused rather than scored
on the largest surviving piece: that would measure what the model does to a
smaller molecule, which is a different question.
