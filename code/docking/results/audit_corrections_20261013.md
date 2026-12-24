# Docking corrections from the 2026-10-12 audit

Computed by `code/docking/26_audit_corrections.py`, read-only, in the `docking` environment. Nothing was re-docked.

## M10. The size R2 of the control set

- as recorded, numpy ddof=0 over pandas ddof=1: **14.7%**
- both population (ddof=0), the project's convention: **10.2%**
- both sample (ddof=1): 10.2%

The two consistent answers agree to 0.000 percentage points, as they must: the ratio is unchanged when the same correction is applied above and below. **Quote 10.2%.** The recorded figure is inflated by 4.5 points, purely from the mismatch.

n = 20 docked control compounds; the regression is affinity on heavy-atom count.

## M9. Is the control set ten against ten?

| group | rows | unique by InChIKey | unique by stereo-stripped SMILES |
|---|---|---|---|
| active | 10 | **8** | 10 |
| inactive | 10 | **10** | 10 |
| both | 20 | **18** | 20 |

The 4 rows that share an InChIKey with another row:

| label | group | pIC50 | heavy atoms | affinity |
|---|---|---|---|---|
| act08 | active | 9.11 | 34 | -8.587 |
| act09 | active | 9.11 | 34 | -8.569 |
| act05 | active | 9.20 | 39 | -7.943 |
| act06 | active | 9.20 | 39 | -7.876 |

Duplicate groups spanning BOTH classes: 0. A compound appearing as both an active and an inactive would be a labelling contradiction, not just a repeat.

**The AUC, recomputed on unique compounds.** Keeping the first row of each InChIKey:

| set | n active | n inactive | AUC raw | p | AUC size-corrected | p |
|---|---|---|---|---|---|---|
| as recorded | 10 | 10 | 0.640 | 0.154 | 0.690 | 0.081 |
| unique compounds | 8 | 10 | 0.637 | 0.180 | 0.700 | 0.086 |

**Both p values are one-sided**, which is how the original computed them and must be stated wherever the AUC is quoted.

## M5. Are the novel compounds larger than the crystal ligand?

The crystal ligand 7YS has **32 heavy atoms** (`PROTOCOL.md` line 236). Across the 46 docked variants:

- larger than 7YS: **11**
- the same size or smaller: **35**
- range: 15 to 36 heavy atoms, median 26

**So the claim is false for most of the set.** The variants larger than the crystal ligand are:

B3, Br-10, Br-11, Br-12, Br-3, Br-4, Br-5, Br-6, Br-7, Br-8, Br-9

The smallest is **Br-1** at 15 heavy atoms, roughly half the crystal ligand. By series, compounds at or below 32 heavy atoms:

| series | variants | at or below 32 heavy atoms |
|---|---|---|
| B | 8 | 7 |
| Br | 12 | 2 |
| f | 24 | 24 |
| precursor | 2 | 2 |

The box-adequacy argument in Chapter 3 and in `PROTOCOL.md` line 189 rests on this premise and needs rewriting rather than patching.
