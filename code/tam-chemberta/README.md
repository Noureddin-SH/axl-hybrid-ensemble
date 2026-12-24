# tam-chemberta

Two diagnostics with pass criteria fixed in advance, both negative, and the
article reports them as such.

**Gate 1.** Does a frozen chemical language-model encoder place the designed
compounds closer to the training data than the Morgan fingerprint does?
`00_prepare_chemberta.py`, `01_embed_chemberta.py`, `02_domain_comparison.py`,
with `03_anisotropy_check.py` and `04_whitening_sensitivity.py` ruling out the
obvious artifacts of embedding geometry.

**Gate 2.** Does adding the two remaining TAM-family kinases, MERTK and TYRO3,
give the model enough extra chemistry to help? `05_tam_collect.py` through
`10_tam_pubchem.py` build that corpus; `07_gate2_coverage.py` is the gate.

The arms that follow test what the gates imply: `11_arm3a_control.py` is the
control, `12_arm3b_conformal.py` and `25_arm3b_cvplus.py` the interval work,
`16_arm3d_tam_multitarget.py` the multi-target fit.

This is the only folder that enables fully deterministic computation, at about
2.75 times the wall time. Its cache is read by two other folders and is never
written from them.

A related result is easy to misread, so it is stated plainly here. The
pre-training control held the dataset fixed and compared **two pre-trained
encoders**, at 169k and 262k compounds, for a difference of -0.0032, while 477
extra AXL compounds were worth +0.0735. The finding is that the representation
saturates at roughly 170,000 kinase compounds. It is not a finding that
pre-training does nothing, which this control never tested, and the encoder is
adopted because the hyperparameter search chose it.
