# LBEMDA

Corrected fitting-only evaluation for **LBEMDA: Local Bipartite Evidence Matching for Microbe-Drug Association Prediction**.

## Revised evaluation entry point

Use `run_strict.py` from the repository root. It delegates to the self-contained implementation in `strict_revision/`. The historical `scripts/main.py`, `scripts/experiments.py` and related experiment entry points are disabled for command-line use because their fixed similarity files and original settings do not implement the revised protocol. Their source remains for history; their old results must not be presented as fitting-only results.

The principal three-dataset configuration uses fitting-GIP similarities and ranked RWR descriptors. Neighborhood sizes are **24 for MDAD, 8 for DrugVirus and 24 for aBiofilm**. Structural fusion, sequence representations and baseline reconstructions are separate analyses, outside this entry point's scope.

## Environment

Tested: Python 3.8, NumPy 1.24.3, scikit-learn 1.3.2, PyTorch 2.4.1+cu118, Windows and an NVIDIA RTX4060 Laptop GPU. Install the PyTorch build appropriate to your hardware; `requirements-strict.txt` records Python-package versions without selecting a CUDA wheel index. Other versions/hardware may differ numerically.

```bash
python -m pip install -r requirements-strict.txt
```

## Reproduction commands

Start with one fold, then omit `--folds 1` to run all ten:

```bash
python -B run_strict.py --dataset mdad --mode prepare --folds 1
python -B run_strict.py --dataset mdad --mode check --folds 1
python -B run_strict.py --dataset mdad --mode gip --folds 1
python -B run_strict.py --dataset mdad --mode train --folds 1
python -B run_strict.py --dataset mdad --mode replay --folds 1
```

Replace `mdad` with `drugvirus` or `abiofilm` for the other datasets. Default device is CUDA; `--device cpu` follows the model-device path but has not been validated as an identical numerical reproduction. Outputs default to `strict_revision/artifacts/`; choose a new parent with `--output NEW_DIRECTORY`. Existing input/training outputs are not overwritten.

All thirty reference fitting/validation/test pair sets and labels are included under `strict_revision/reference_splits/`. Preparation regenerates them from the indexed source CSVs and checks equality. Outer seed is 42; internal fitting/validation and sampling seed is 42+fold. GIP kernels and bandwidths, ranked RWR, retrieval neighborhoods, hardness and weights are derived from fitting positives. Checks verify pair-set disjointness, held-out-positive exclusion from the graph, numerical reconstruction and hashes.

**Sampling boundary:** the full known-positive catalogue excludes positives from the closed-benchmark unlabeled negative universe. Validation/test pair IDs are also excluded from fitting negative sampling. Association-dependent numerical features use fitting positives only; the whole negative-candidate universe must not be described as using only training labels.

## Branch and initialization controls

```bash
python -B run_strict.py --dataset mdad --mode train --variant prior --seed-offset 0
python -B run_strict.py --dataset mdad --mode train --variant fixed --seed-offset 0
python -B run_strict.py --dataset mdad --mode train --variant gated --seed-offset 1000
python -B run_strict.py --dataset mdad --mode train --variant fixed --seed-offset 1000
```

The default gated offset-0 training is the complete reference. Repeat the last pair at offset 2000. Effective training seed is 42+fold+offset; prepared inputs and candidates stay fixed across seed families. Prior-only removes local matching and inapplicable cross-branch terms. Fixed fusion uses 0.5 times availability and disables the gate-teacher term. Effective configurations and validation-loss traces are saved per model. Checkpoints are selected by validation loss, without selecting seeds or settings from test performance.

## Verification and limitations

`strict_revision/verification.json` records thirty input preparations/checks, one-fold training/replay for each dataset and an independent-directory MDAD test on the same machine. This is not external-machine replication or fresh training of all thirty complete models. `source_provenance.json` records source hashes. Metrics use ROC AUC and trapezoidal PR AUC with grouped thresholds; average precision is not substituted.

The benchmarks use random-pair evaluation among known entity catalogues. They do not establish temporal, entity-disjoint, prospective or taxonomically standardized validation. Gate differences are small and initialization-dependent. Complete historical hyperparameter-search provenance is unavailable. See `strict_revision/README.txt` for details and the accompanying manuscript/supplement for separate analyses.

## Supplementary analyses

[Reproduce Tables S26–S32](supplementary/README.md). This includes label exclusions, MDAD entity holdouts and learning-rate checks, the archived taxonomy audit, and matched DrugVirus and aBiofilm ablations. These separate diagnostics do not change the principal random-pair protocol. The training drivers run against the strict package. Some historical comparisons require the accompanying numerical supplement.
