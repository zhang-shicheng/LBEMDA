Corrected fitting-only LBEMDA workflow, round-two revision (2026-12-09)

Use run_strict.py, not the historical scripts/main.py or experiments.py entry points.
This archive has no dependency on the author's reports directory. The implementation
contains the original training module and an explicit adapter for frozen split,
branch and gate controls. Dataset-specific configurations are under configs/.
The original indexed association/entity CSVs are under data/.

Tested environment: Python 3.8, numpy 1.24.3, scikit-learn 1.3.2, torch 2.4.1+cu118,
threadpoolctl, Windows, NVIDIA RTX4060 Laptop GPU. Install dependencies in your own
environment; the appropriate PyTorch CUDA build depends on your hardware.
The GPU implementation was tested. Other hardware/software versions can differ
numerically, especially when ranking tied scores.

From this directory:
  python -B run_strict.py --dataset mdad --mode prepare
  python -B run_strict.py --dataset mdad --mode check
  python -B run_strict.py --dataset mdad --mode gip
  python -B run_strict.py --dataset mdad --mode train
  python -B run_strict.py --dataset mdad --mode replay

Replace mdad with drugvirus or abiofilm for the other datasets.
Use --folds 1 for a small end-to-end run. Default is all ten folds.
Default top-k values are 24, 8 and 24 for mdad, drugvirus and abiofilm.
The fitting/validation split and all association-dependent numerical inputs are
reconstructed within each outer fold. Source data hashes, input hash, split seeds
and held-out-positive checks are written alongside each input archive.

To reproduce matched branch/seed controls on the frozen prepared inputs:
  python -B run_strict.py --dataset mdad --mode train --variant prior --seed-offset 0
  python -B run_strict.py --dataset mdad --mode train --variant fixed --seed-offset 0
  python -B run_strict.py --dataset mdad --mode train --variant gated --seed-offset 1000
  python -B run_strict.py --dataset mdad --mode train --variant fixed --seed-offset 1000
Repeat the last pair with --seed-offset 2000. Offset is added to 42+fold.
All original fitting samples, weights and validation/test partitions are unchanged
when changing initialization seed. Every family is reported, not the best seed.
Prior-only removes local matching and inapplicable cross-branch terms; fixed fusion
uses 0.5 times availability and disables the gate-teacher term. The explicit
effective configuration is recorded for every trained model.

Input and training outputs are not overwritten. Use --output NEW_DIRECTORY for
another run, or continue an existing prepared directory by selecting a new variant
or seed. --output points to the parent of dataset subdirectories.

Protocol boundary: the complete known-positive catalogue defines the unlabeled
negative-candidate universe. Validation/test pair IDs are also excluded from fitting
negative sampling. Numerical graph-derived features, hardness and sample weights
use fitting positives only. Do not describe the entire sampling universe as defined
solely by training labels.

Metrics: ROC AUC and grouped-threshold trapezoidal precision-recall AUC. Average
precision is a different metric and is not substituted. Checkpoint selection uses
validation loss; test scores do not choose parameters or initialization seeds.

Scope: principal pure-GIP/RWR workflow and matched branch/initialization controls.
The historical SMILES structural acquisition, sequence acquisition/embedding and
independent baseline reconstructions are not reproduced by this entry point.
The frozen-checkpoint prevalence and exploratory name filters are distributed as
separate analysis artifacts. No taxonomy standardization or cold-start claim.

Original training-module sources are copied with SHA256 provenance. The new adapter
removes unused workspace-dependent convenience entry functions, extracts the old
sampling/indexing helpers without the obsolete executable main loop, and makes
prediction-device selection follow the model device. The scientific training
implementation is retained. This archive is a prepared release; uploading it to the
public repository is a separate action and is not asserted to have occurred here.
