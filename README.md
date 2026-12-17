# Predicting TADF emitter properties from molecular structure

Machine learning on 386,980 organic molecules, predicting two quantities that decide
whether a molecule works as a **thermally activated delayed fluorescence (TADF)** emitter
in an OLED: the **singlet–triplet gap** and the **oscillator strength**.

## The question

A TADF emitter needs a small singlet–triplet gap, so that a molecule stuck in the triplet
state can be thermally promoted back to the singlet and emit light (reverse intersystem
crossing), and it needs a large oscillator strength, so that the emission is bright.
These two requirements pull against each other, which is why screening matters.

Computing them properly means a quantum chemistry calculation per molecule. This project
asks a cheaper question: **how far can you get from the structure alone?**

> **Result at a glance** — gradient boosting on RDKit descriptors and Morgan fingerprints
> predicts the singlet–triplet gap to **0.221 eV MAE** (R² 0.51) across **386,980 molecules**
> under scaffold-grouped validation, against a 0.323 eV mean baseline. Oscillator strength
> reaches 0.069 MAE against a 0.093 baseline.

![Target distributions](figures/01_distributions.png)

*Left: singlet–triplet gap, the quantity to minimise. Right: oscillator strength, to maximise.*

## Data

| | |
|---|---|
| Source | Tartarus benchmark suite, `gdb13.csv` (Aspuru-Guzik group) |
| Molecules | 398,453 downloaded, 11,473 duplicate SMILES removed, **386,980 used** |
| Target 1 | singlet–triplet gap, 0.02 – 2.87 eV (mean 1.00, sd 0.40) |
| Target 2 | oscillator strength, 0 – 2.97, dimensionless (mean 0.086) |
| Labels from | semi-empirical excited-state calculation (xTB-based). The repository README does not state the functional or basis set — see the Tartarus paper before citing a method |

## Features

| Block | Count | Examples |
|---|---|---|
| RDKit descriptors | 17 | MolLogP, TPSA, molecular weight, aromatic rings, N/O/S counts, Bertz complexity |
| Morgan fingerprint | 256 bits | presence of local substructures, radius 2 |

## Validation

Two schemes, run on identical folds:

- **Random 5-fold** — the usual approach.
- **Scaffold-grouped 5-fold** — molecules sharing a Bemis–Murcko scaffold (the ring core,
  stripped of side chains) are kept in the same fold. 90,388 distinct scaffolds.

The second asks the question a chemist actually cares about: *does this work on a
structural family the model has never seen?*

## Results — singlet–triplet gap (eV)

| Model | Random MAE | Scaffold MAE | Scaffold R² |
|---|---|---|---|
| Mean baseline | 0.323 | 0.323 | 0.00 |
| Ridge regression | 0.294 | 0.295 | 0.14 |
| Gradient boosting (descriptors) | 0.235 | 0.240 | 0.42 |
| Random forest (descriptors) | 0.215 | 0.225 | 0.47 |
| **Gradient boosting + fingerprints** | **0.217** | **0.221** | **0.51** |

## Results — oscillator strength

| Model | Random MAE | Scaffold MAE | Scaffold R² |
|---|---|---|---|
| Mean baseline | 0.093 | 0.093 | 0.00 |
| Gradient boosting + fingerprints | 0.068 | 0.069 | 0.46 |

![Predicted against computed singlet-triplet gap](figures/02_pred_vs_actual.png)

*Predicted against computed singlet–triplet gap, scaffold-grouped cross-validation.*

![Random against scaffold split](figures/04_split_comparison.png)

*Random and scaffold splits differ by only 0.004 eV — see below for why.*

## What the numbers mean

**The model beats the baseline by about a third.** Predicting the mean gives 0.323 eV of
error; the best model gives 0.221 eV. Useful for ranking, not for deciding.

**Scaffold grouping costs almost nothing here — and that is itself the finding.** The gap
between random and scaffold splits is 0.004 eV for the best model, against 0.010 eV for the
random forest. With 90,388 scaffolds across 386,980 molecules, there are so few near-copies
that a random split was not leaking much to begin with. On a smaller dataset the same test
usually exposes a large gap, which is why it is worth running rather than assuming.

**0.22 eV is too coarse to screen on.** The whole TADF design window is roughly 0 – 0.3 eV,
so the error is about the size of the thing being measured. This model can narrow 400,000
molecules to a few thousand worth calculating properly. It cannot tell you which one to
synthesise.

**Linear models fail (R² 0.14), trees succeed (R² 0.51).** The gap is physically sensible:
the singlet–triplet gap depends on the spatial overlap of the frontier orbitals, which no
single descriptor captures and which behaves non-additively.

## What the model uses

![Permutation importance](figures/03_feature_importance.png)

*Permutation importance on a held-out scaffold fold.*


Permutation importance on a held-out scaffold fold:

| Feature | Drop in R² when shuffled |
|---|---|
| MolLogP | 0.251 |
| NumHDonors | 0.235 |
| MolWt | 0.214 |
| TPSA | 0.191 |
| NumAromaticRings | 0.183 |
| NumN | 0.133 |

These are proxies, not causes. A small singlet–triplet gap comes from separating the HOMO
and LUMO onto different parts of the molecule — a donor fragment and an acceptor fragment.
Nitrogen count, hydrogen-bond donors and polar surface area all track the presence of amine
donor groups, and MolLogP and molecular weight track overall size and conjugation. The
model is detecting donor–acceptor character indirectly, through its chemical fingerprints.

## Limits

- Labels are computed, not measured. The model learns to reproduce a simulation, and that
  simulation has its own error against experiment.
- A 2D structure cannot see conformation. Dihedral twist between donor and acceptor is a
  main driver of the singlet–triplet gap and is invisible here.
- No new quantum chemistry was run in this project.
- The exact level of theory behind the labels is undocumented in the source repository.

## Walkthrough

`notebooks/tadf_emitter_walkthrough.ipynb` steps through the targets, both validation schemes, feature importance and the parity
plot on a 60,000-molecule sample, so it runs in a couple of minutes, with the output of each step visible.

## Reproducing

```bash
pip install rdkit scikit-learn pandas matplotlib
python src/featurise.py   # ~2 min, writes data/features.npz
python src/model.py       # ~35 min, writes data/results.json
python src/figures.py     # writes figures/
```

## Files

```
notebooks/         a step-by-step walkthrough of the analysis
src/featurise.py   SMILES -> descriptors, fingerprints, Murcko scaffolds
src/model.py       baselines and models under both CV schemes
src/figures.py     distributions, parity plot, importance, split comparison
data/results.json  every metric reported above
figures/           four figures
```
