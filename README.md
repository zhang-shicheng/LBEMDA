# LBEMDA

Official reproducibility package for **LBEMDA: Local Bipartite Evidence
Matching for Microbe-Drug Association Prediction**.

LBEMDA represents each candidate microbe-drug pair with entity encodings and
pair-specific local evidence. It matches evidence from the microbe and drug
neighborhoods, combines the local matching and prior prediction branches with
a learned gate, and uses confusion-aware negative mining during training.

## Repository Layout

```text
LBEMDA/
|-- data/                    Benchmark inputs and processed tables
|-- scripts/                 Training and experiment entry points
|-- src/
|   |-- data/                Data loading utilities
|   |-- eval/                Evaluation metrics
|   `-- train/               LBEMDA model and training implementation
|-- requirements.txt
`-- README.md
```

Generated outputs are written under `results/`, which is excluded from Git by
default.

## Requirements

- Python 3.9 or later
- PyTorch 2.0 or later
- CUDA-capable GPU recommended for the full experiments

Create an isolated environment and install the dependencies:

```bash
python -m venv .venv
```

On Windows:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For a CUDA-specific PyTorch build, install PyTorch using the command provided
for your platform at <https://pytorch.org/get-started/locally/>, then install
the remaining requirements.

## Reproduce The Paper Experiments

Run all formal experiments from the repository root:

```bash
python scripts/experiments.py
```

This command runs the final MDAD experiment, ablations, low-degree evaluation,
and the DrugVirus and aBiofilm generalization tests.
The formal configuration uses 10 folds, seed 42, `topk=48`,
`neighbor_blend=0.8`, `match_aux_weight=0.18`, and
`confusion_mining_weight=0.9`. The orchestration scripts use CUDA by default.

To retain the exact formal configuration while using CPU, set
`LBEMDA_DEVICE=cpu` before running the orchestration script. CPU training is
substantially slower.

```powershell
$env:LBEMDA_DEVICE = "cpu"
python scripts/experiments.py
```

```bash
LBEMDA_DEVICE=cpu python scripts/experiments.py
```

The same environment variable is respected by the sensitivity, ablation-curve,
and generalization orchestration scripts. The exact formal configuration,
including all auxiliary loss weights, is defined in
`scripts/experiments.py`.

### Parameter Sensitivity

```bash
python scripts/sensitivity.py
```

### Ablation Runs

```bash
python scripts/ablation.py
```

## Data

The similarity features and known associations of microbes (or viruses) and
drugs are stored in the `data/` directory. The datasets include MDAD, aBiofilm,
and DrugVirus. Each dataset folder contains the original benchmark files in
`raw/` and the normalized CSV tables used by the code in `processed/`.

Unknown pairs are treated as unlabeled candidates and sampled as negatives for
the balanced evaluation protocol; they are not claimed to be biologically
verified negative associations.

## Reproducibility Notes

- Run commands from the repository root.
- All packaged paths are relative to the repository; no original-machine path
  is required.
- Balanced cross-validation folds are generated deterministically from the
  configured random seed.
- Stochastic GPU operations and library-version differences may cause small
  numerical variation.
- Third-party baseline repositories and pretrained weights are not
  redistributed here.

## Citation

If you use this code or the packaged benchmark preparation in academic work,
please cite the LBEMDA paper. Dataset users should also cite the original MDAD,
DrugVirus, and aBiofilm publications.

## License

No open-source license has been assigned yet. Until a license is added, the
default copyright restrictions apply. Select and add a license before making
the repository public if reuse permissions should be granted.
