# Docking protocol

Molecular docking of the designed compounds into the AXL kinase domain, used
as a structural cross-check on the model's ordering and not as independent
evidence of activity. Everything below is what the article's methods section
and Appendix A describe.

**The ligand structures are in this repository.** `ligands/` holds the 46
prepared variants as SDF and PDBQT and `results/selected_poses/` holds the
pose selected for each compound, alongside the receptor, the control set and
every derived table, so each section marked *reproducible* can be re-run as
written. The raw pose sweeps the selection was made from are not here; the
selected poses are the part the article uses.

---

## Environment

A separate conda environment from the model code.

| | |
|---|---|
| environment | `docking`, Python 3.10. Not `drug_discovery` |
| docking engine | AutoDock Vina 1.2.7 |
| preparation | Meeko 0.8.0, the first-party tool for Vina and the maintained successor to the MGLTools scripts |
| structure handling | Gemmi for the PDB, RDKit for ligands, bond orders and RMSD |

Meeko and Gemmi were chosen because Meeko comes from the group that develops
Vina, so the atom typing matches the engine, and because the older MGLTools
route is unmaintained and Python 2. The preparation was checked against the
recipe the chemistry laboratory uses and agrees with it.

## Receptor

| | |
|---|---|
| structure | PDB **5U6B**, 2.84 A |
| chain | **B** |
| why B | 5U6B holds four copies. B and D are modeled over 512-811 at **291** residues; A and C over 521-813 at 270. B and D are missing **nine residues in three short internal breaks** (558-559, 606-609, 705-707); A and C are missing 23 in two longer ones. None touches the binding site: the nearest residue flanking a break is 14.3 A from the crystal ligand, and all 20 residues within 4.5 A of it are modeled in chain B |
| removed | the co-crystallized ligand and all other chains. The file holds no waters |
| prepared by | `mk_prepare_receptor --read_pdb ... -p -v`, Gasteiger charges |
| output | `structures/receptor_chainB.pdbqt`, 2,829 atoms |

Say "nine unmodeled residues in three short internal breaks", not "nine
gaps", which invites the wrong reading.

Met623, Asp627 and Asp690 are all present in 5U6B and are the residue types
the chemistry laboratory's own report names, so the two sets of work use the
same numbering.

## Box

Derived from the crystal ligand rather than chosen by eye.

| | |
|---|---|
| method | `--box_enveloping` the crystal ligand, `--padding 8` |
| center | x -23.456, y -5.144, z 15.161 |
| size | 26.442 x 23.133 x 26.225 A |
| check | ligand extent 10.4 x 7.1 x 10.2 A, plus 8 A a side, reproduces the box exactly |

## Search settings

One set of settings for the validation and for every production run.

| | value | where it comes from |
|---|---|---|
| exhaustiveness | **100** | the project proposal, confirmed by the chemistry laboratory |
| energy_range | **3** kcal/mol | the proposal |
| num_modes | 9 | Vina's default; not specified anywhere |
| seed | 42, fixed | not specified; fixed for reproducibility |
| cpu | **8** | half of 16 logical processors, equal to the physical core count |

**Do not vary `--cpu` between runs.** Vina's parallel decomposition can perturb
the search even at a fixed seed. Rather than establish whether it does here,
every run is held at 8, which makes the question moot.

Exhaustiveness is not a sensitive setting on this system. A probe at
exhaustiveness 10 over the twelve bromoisatin hydrazones
(`results/exhaustiveness_probe.txt`) moves the affinity by at most
0.03 kcal/mol and changes no tier.

## Validation: redocking the co-crystallized ligand

*Reproducible.* `02_redock_validate.py`.

The ligand is **7YS**, 32 heavy atoms. Bond orders come from the RCSB chemical
component definition and are mapped onto the crystal coordinates, because a PDB
file carries geometry and not bond orders; the mapped molecule's SMILES is
asserted equal to the template's before use.

| | |
|---|---|
| top pose affinity | **-9.334** kcal/mol |
| top pose RMSD to the crystal pose | **0.213 A** |

RMSD is symmetry aware (`rdMolAlign.CalcRMS`) and computed **without
re-alignment**, both molecules already being in the crystal frame; re-aligning
would flatter the result. The script rebuilds the pose to an RDKit molecule,
asserts identity against the crystal reference, and stops rather than
reporting a number if the two are not the same molecule.

0.213 A is far inside the usual 2 A bar. A redock validates geometry for one
ligand; it says nothing about scoring for a chemotype.

## Ligand preparation

Ligands are built from the same curated isomeric SMILES the model reads, so
the two strands describe the same molecules. Two compounds carry an
unspecified stereocenter and are docked in both configurations, which is why
44 compounds give **46 structures**.

## Pose selection: by interaction, not by score

*Reproducible from the committed interaction tables.*
`22_best_interaction_pose.py`.

Every pose is assigned a tier from the key residue it engages:

| tier | criterion |
|---|---|
| Active | a hydrogen bond to Met623 or Asp690 |
| Moderate | a hydrogen bond to Asp627 |
| Inactive | none of the three |

A compound takes the strongest tier any of its poses reaches, and where more
than one pose reaches that tier, the one Vina ranked highest. That last step is
deliberately conservative: among equally good interactions it prefers the pose
the engine liked best, so the rule never reaches further down the list than it
has to.

**The rule was applied uniformly to all 46 structures but was not fixed in
advance of examining the poses.** What defends it against cherry-picking is
that uniformity, not priority in time, which is why every reported interaction
carries the rank of the pose selected and the affinity given up to select it.
A compound's reported binding energy is always its top-scoring pose's.

Across the 46 structures the rule returns **21 Active, 9 Moderate, 16
Inactive**, against 9, 2 and 35 when the top-scoring pose is read instead.
Nineteen are classified from a pose below the first, at a median cost of
**0.439** kcal/mol and a worst case of 1.116.

### Hydrogen-bond criteria

A hydrogen bond requires all three of: hydrogen-to-acceptor distance
**2.50 A or less**, donor-to-acceptor heavy-atom distance **3.50 A or less**,
and an angle of **at least 120 degrees**.

**Quote the heavy-atom distance, never the hydrogen-to-acceptor one.** 5U6B
contains no hydrogens; all 513 polar hydrogens were placed computationally, and
a ChimeraX hydrogen-bond pseudobond is drawn hydrogen to acceptor, so its label
will contradict these tables.

### What the bromoisatin series does

Not one of the twelve makes a qualifying hydrogen bond at its top-scoring pose.
At a lower-ranked pose, **nine of the twelve do**: four to Met623 and five to
Asp627. Br-11 is the representative case, its hinge hydrogen bond to the
backbone amide of Met623 at a heavy-atom donor-to-acceptor distance of
**3.29 A** and an angle of **140.4 degrees**, in the seventh of eight poses, at
an affinity cost of **1.116** kcal/mol against a top-scoring affinity of
-9.038. It is also the contact the group that designed these compounds
reproduced independently.

What the top-scoring poses place against the hinge instead is the bromine atom,
**3.47 to 3.92 A** from the backbone nitrogen of Met623, an interaction in
which the halogen accepts and does not donate. It fails the criterion chiefly
because those distances exceed the 3.50 A heavy-atom cutoff; scaling that
cutoff for bromine's larger van der Waals radius, to about 3.80 A, admits nine
of the twelve. Which contacts count therefore depends on the acceptor
definition and on the cutoff, and both must be stated with any such claim.

**Lys567 earns no tier.** It is reported descriptively only and is never
offered as mitigation for an Inactive call.

A tier reports what a pose permits, not what a compound does.

## The control set: do the scores rank?

*Reproducible.* `13_control_set.py` builds and docks it;
`../checks/docking-control/01_control_auc_unique.py` computes the figures the
article quotes, from the committed affinities, in about three seconds.

Measured actives (pIC50 >= 8.0) against measured inactives (pIC50 < 5.0), drawn
from the training data, 20 to 40 heavy atoms, one per Murcko scaffold, each
active paired with an inactive within two heavy atoms, docked at identical
settings.

The set holds 20 docked rows but **17 compounds**: three pairs are the same
compound twice, and one of those pairs escapes an InChIKey test because the two
forms differ in the first block of the key. Deduplicated on InChI connectivity
it is **8 unique actives against 9 unique inactives**.

| | value |
|---|---|
| AUC from affinity alone | **0.639**, one-sided p = **0.185** |
| AUC after regressing out heavy-atom count | **0.694**, one-sided p = **0.100** |
| variance in affinity explained by heavy-atom count | 13.5% |

**Every p here is one-sided**, and the deduplication rule has to be named
wherever the AUC is quoted, because the figure moves with which twin survives:
keeping the better-scoring row of each pair gives 0.625 and 0.667 instead.
`results/control_set_matched_summary.txt` and
`results/audit_corrections_20261013.md` record the earlier figures computed
before the third duplicate was found; the numbers above supersede them.

The separation is better than chance, weak, and not significant at this sample
size.

## Size explains most of the score

*Reproducible.* `14_size_regression.py`, from
`results/docking_novel_44_by_compound.csv`.

Over the 44 compounds, heavy-atom count and rotatable-bond count together
account for **92.6%** of the variation in affinity, and heavy-atom count alone
for **68%**. Quote 92.6% when the point is how uninformative the scores are,
and 68% only when the claim is about size.

Both figures are pooled across the three series, and the effect is not uniform
within them: within the bromoisatin series heavy-atom count alone explains
97.9%, within the quinolinone and quinoline series 18.2%. Part of the pooled
fit is therefore a between-series effect, which is a weaker statement than it
first looks, and it has to be said that way.

## What this does not establish

- A docking score is a queue position and a structural cross-check. It is
  never a quantitative ranking.
- The scores carry no detectable ranking signal at n = 11. Say it that way:
  the metric's measured noise floor is 2 of 11 against an always-Moderate
  baseline of 5 of 11, so nothing below about 2 of 11 means anything on it.
  Do not write "worse than random" or "inverted".
- A redock validates the search for one ligand in one site. It says nothing
  about how well the scoring function ranks a chemotype it has not seen.
- The scores do not separate the two compounds of the 44 that differ by a
  single atom. The interaction analysis does. Never write that "docking
  separates" those pairs without saying which part of docking.
