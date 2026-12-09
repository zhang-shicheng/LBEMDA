# Corrected workflow release, 2026-12-10

The corrected public entry point is `python -B run_strict.py`. It delegates to the verified package in `strict_revision/`; see the root README for commands.

The self-contained package and its `verification.json` were prepared and validated on 2026-12-09. That historical record's `public_repository_updated: false` describes the state at validation time, before this release. It is retained as an original validation record, not silently rewritten.

An additional deployment check ran the new repository-root entry point on MDAD fold 1: prepare, check, full training and checkpoint replay all completed. The maximum replay logit difference was 0.0. Python syntax was checked for all 20 Python files; obsolete command-line entry points exit before running historical training. This same-machine deployment check does not claim external-machine replication or retraining of all complete folds.

Data and configurations in the strict package are the previously tested indexed source files and dataset-specific settings. Old fixed full-target similarities retained under the legacy repository data are not loaded by the corrected entry point. The old result-producing scripts are disabled for command-line use and retained for source history.

The revision continues to acknowledge the closed-benchmark negative-universe boundary, incomplete taxonomy resolution, limited historical hyperparameter-search provenance, and lack of temporal/entity-disjoint/prospective validation. These limitations have not been resolved by publishing this corrected workflow.
