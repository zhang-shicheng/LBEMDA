
if __name__ == "__main__":
    raise SystemExit("Historical entry point disabled for the corrected evaluation. From the repository root use: python -B run_strict.py --dataset mdad --mode prepare. See README.md for all datasets and modes.")

import os
import subprocess
import sys
from pathlib import Path
from typing import List


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "results" / "logs" / "ablation_curves"
LOG_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = os.environ.get("LBEMDA_DEVICE", "cuda")


COMMON_ARGS = [
    "--dataset_root", str(ROOT / "data" / "mdad" / "processed"),
    "--raw_data_root", str(ROOT / "data" / "mdad" / "raw"),
    "--n_splits", "10",
    "--epochs", "35",
    "--patience", "8",
    "--batch_size", "1024",
    "--seed", "42",
    "--hidden_dim", "64",
    "--match_hidden_dim", "160",
    "--lr", "0.0008",
    "--dropout", "0.04",
    "--topk", "48",
    "--neighbor_blend", "0.8",
    "--evidence_temperature", "0.85",
    "--prior_aux_weight", "0.0",
    "--match_aux_weight", "0.18",
    "--match_gate_floor", "0.0",
    "--prior_branch_dropout", "0.35",
    "--match_preference_weight", "0.16",
    "--evidence_rich_aux_scale", "1.5",
    "--uncertainty_weight", "0.0",
    "--uncertainty_scale", "0.05",
    "--hierarchy_consistency_weight", "0.002",
    "--hierarchy_low_degree_quantile", "0.2",
    "--hard_negative_ratio", "0.45",
    "--hard_negative_weight", "0.7",
    "--positive_evidence_weight", "0.3",
    "--candidate_multiplier", "6",
    "--low_rank_prior_rank", "0",
    "--low_rank_prior_weight", "0.0",
    "--enable_uncertainty_calibration",
    "--save_fold_predictions",
    "--device", DEVICE,
]


JOBS = [
    (
        "wo_microbe_evidence",
        ["--disable_microbe_evidence", "--confusion_mining_weight", "0.9"],
    ),
    (
        "wo_drug_evidence",
        ["--disable_drug_evidence", "--confusion_mining_weight", "0.9"],
    ),
    (
        "wo_bipartite_matching",
        ["--disable_bipartite_matching", "--confusion_mining_weight", "0.9"],
    ),
    (
        "wo_confusion_mining",
        ["--confusion_mining_weight", "0.0"],
    ),
]


def run_job(name: str, extra_args: List[str]) -> None:
    tag = f"paper_ablation_curve_{name}"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "main.py"),
        *COMMON_ARGS,
        *extra_args,
        "--tag",
        tag,
    ]
    log_path = LOG_DIR / f"{name}.log"
    err_path = LOG_DIR / f"{name}.err.log"
    print(f"[start] {name}", flush=True)
    print(" ".join(cmd), flush=True)
    with log_path.open("w", encoding="utf-8") as out, err_path.open("w", encoding="utf-8") as err:
        result = subprocess.run(cmd, cwd=str(ROOT), stdout=out, stderr=err, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{name} failed with exit code {result.returncode}; see {err_path}")
    (LOG_DIR / f"{name}.done").write_text("done\n", encoding="utf-8")
    print(f"[done] {name}; log={log_path}", flush=True)


def main() -> None:
    for name, extra_args in JOBS:
        run_job(name, extra_args)


if __name__ == "__main__":
    main()
