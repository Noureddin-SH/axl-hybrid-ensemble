# The cheap gate in front of M5 to M8

Dr Nafie's four feature-addition points each cost a full GAT retrain, 5.4 to 7.2 GPU-hours in ablation arm 7's sitting. This asks, for minutes of CPU, whether the proposed feature carries information the model does not already receive. Read-only over the locked master; nothing retrained.

**`determinacy` is the best accuracy any function of the existing inputs could reach in predicting the proposed feature.** 1.000 means the feature is already determined and adding it supplies zero new information. The `node+bonds` row is the fair one for a GAT, because a GATv2 layer aggregates over incident edges with `edge_attr` and so sees an atom's bond features in one hop.

## Determinacy

| point | proposed feature | conditioning | determinacy | distinct keys | target values |
|---|---|---|---|---|---|
| M5 | `hybridization` | node | **0.9650** | 38 | 3 |
| M5 | `hybridization` | node+bonds | **1.0000** | 103 | 3 |
| M6 | `IsInRing` | node | **0.9343** | 38 | 2 |
| M6 | `IsInRing` | node+bonds | **1.0000** | 103 | 2 |
| M7 | `chiral_tag` | node | **0.9862** | 38 | 3 |
| M7 | `chiral_tag` | node+bonds | **0.9937** | 103 | 3 |
| M8 | `bond_stereo` | bond+ends | **0.9999** | 220 | 3 |

## Prevalence

A feature that is genuinely new but almost never varies cannot move an aggregate metric either. **Read the molecule-level figure, not the atom-level one, for M7 and M8**: the prediction is per molecule, so a tag on one atom in seventy still reaches every molecule that has one.

| point | feature | prevalence in the master |
|---|---|---|
| M5 | `hybridization` | SP2 70.8%; SP3 28.9%; SP 0.3% |
| M6 | `IsInRing` | 73.3% of atoms are in a ring |
| M7 | `chiral_tag` | 1.38% of atoms carry a real tag, but 32.7% of MOLECULES carry at least one |
| M8 | `bond_stereo` | 0.04% of bonds carry E/Z, and 1.6% of MOLECULES carry at least one |

## M7: are the two enantiomers even different inputs?

Determinacy says the chiral tag is not derivable. This says it more sharply. Every assigned stereocentre was inverted in each of the **1085 master molecules that have one** (32.7% of the master), and every node feature and every bond feature was compared before and after.

**Inputs that changed: 0.** The two enantiomers are literally the same graph to this model, so no amount of training can separate them. That is stereo-blindness stated as a property of the representation rather than as a measured error.


## Verdict per point

### M5, `hybridization`: redundant

Best determinacy **1.0000** under `node+bonds` conditioning, so it is fully determined by what the model already receives, so it supplies no new information.

Conditioning on the atom's own vector alone gives 0.9650; the gap between the two rows is what message passing would have to recover.

### M6, `IsInRing`: redundant

Best determinacy **1.0000** under `node+bonds` conditioning, so it is fully determined by what the model already receives, so it supplies no new information.

Conditioning on the atom's own vector alone gives 0.9343; the gap between the two rows is what message passing would have to recover.

### M7, `chiral_tag`: largely redundant

Best determinacy **0.9937** under `node+bonds` conditioning, so it is almost fully determined; what is left is a small residue.

Conditioning on the atom's own vector alone gives 0.9862; the gap between the two rows is what message passing would have to recover.

### M8, `bond_stereo`: redundant

Best determinacy **0.9999** under `bond+ends` conditioning, so it is fully determined by what the model already receives, so it supplies no new information.

## What this gate does and does not license

- **It bounds the information gain, not the optimization gain.** A fully determined feature supplies nothing new, but an explicit input can still make an existing signal easier to learn. A high determinacy is a weak case for the retrain, never a proof it would fail.
- **A low determinacy is the strong result.** It means the model provably cannot derive the feature from its current inputs, and the retrain has something real to find.
- **It says nothing about accuracy.** No metric here is a model score; the gate is about representation content.
- The decision it informs stays where it was: ablation arm 7 and stage 5.1 of the project notes, in one sitting, after the ablation baseline exists.
