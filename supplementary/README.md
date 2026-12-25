# Supplementary analyses for Tables S26–S32

Run these commands from the repository root, using the environment in the main README. Keep assertions enabled. Use a new output directory for each training run. The recorded fits used CUDA and the original indexed benchmark catalogues. Keep the folder names and file bytes intact. The driver hashes identify the versions used for Tables S26–S28 and S31.

## Tables S26–S28 and S31

The training drivers use the indexed tables, configurations and reference partitions in this repository. The MDAD holdouts separate existing IDs with no fitting edges on the held-out side. They do not test new identifiers or guarantee separation by biological taxon. Exclusions alter the input dimensions and the sample of fitting negatives.

~~~bash
python supplementary/Followup/followup.py strict_revision --output supplementary_runs/initial
python supplementary/Followup/followup.py strict_revision --mode lr --output supplementary_runs/initial
python supplementary/Exclusion/repeat.py strict_revision --output supplementary_runs/additional
python supplementary/Exclusion/verify_splits.py strict_revision supplementary_runs/additional
~~~

## Tables S29–S30 and comparisons with historical predictions

Extract the accompanying 06 numerical archive into a working directory called results. Its original predictions and frozen taxonomy responses are needed for the historical comparisons. The taxonomy audit is offline and regenerates crosswalk.csv, shared_IDs.csv and counts.json in the supplied Taxonomy directory. The next three commands check the archived training outputs and write summaries next to the respective scripts. To compare newly fitted models against the archived references, append supplementary_runs/initial to the Followup summary command and supplementary_runs/additional to the Exclusion summary command. The last S31 comparison always uses the archived eight-ID S26 reference.

~~~bash
python supplementary/Taxonomy/audit.py results/Taxonomy
python supplementary/Followup/summarize.py results
python supplementary/Exclusion/verify_splits.py strict_revision results/Exclusion/runs
python supplementary/Exclusion/summarize.py results
~~~

## Table S32

The first two commands below work directly from this repository. The third command instead checks the saved scores in 06 without retraining.

~~~bash
python supplementary/Matched/run.py strict_revision supplementary_runs/matched
python supplementary/Matched/summarize.py strict_revision supplementary_runs/matched supplementary_runs/summary
python supplementary/Matched/summarize.py strict_revision results/Matched/runs supplementary_runs/replay
~~~

Each of the ten DrugVirus and ten aBiofilm folds uses one checked input file for all four comparisons. GIP alone has no trainable parameters. Prior-only, fixed fusion and gated fusion use independent fits with batch size 1024 and the same seed (42 + fold). The GIP coefficient in all three neural variants is 0.2 for DrugVirus and 0.4 for aBiofilm. Prior-only disables local matching, prior-branch dropout and inapplicable cross-branch terms. Fixed fusion uses half the availability indicator and disables gate supervision. Other settings follow the dataset configuration. The training entry point replays each selected checkpoint and checks its test logits.

The summary program writes compact GIP scores in fresh run directories. It verifies fold membership and labels against the repository, checks input file hashes and checkpoint hashes when present, and reconstructs the recorded AUROC and trapezoidal AUPR. The reference directory contains fold-level metrics and summaries only. Paired changes use gated minus comparator, with means and sample SDs over the ten folds. These new fits do not replace the earlier principal test scores in Table S18. Numerical differences across runs or environments can affect ranks near ties. Raw checkpoints and manuscript files are not part of this repository update.
