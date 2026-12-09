from __future__ import annotations

if __name__ == "__main__":
    raise SystemExit("Historical entry point disabled for the corrected evaluation. From the repository root use: python -B run_strict.py --dataset mdad --mode prepare. See README.md for all datasets and modes.")


import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "results" / "logs" / "paper_experiments"
DEVICE = os.environ.get("LBEMDA_DEVICE", "cuda")

COMMON = [
    "--dataset_root", str(ROOT / "data" / "mdad" / "processed"),
    "--raw_data_root", str(ROOT / "data" / "mdad" / "raw"),
    "--n_splits", "10",
    "--epochs", "35",
    "--lr", "0.0008",
    "--dropout", "0.04",
    "--hidden_dim", "64",
    "--match_hidden_dim", "160",
    "--patience", "8",
    "--batch_size", "1024",
    "--seed", "42",
    "--device", DEVICE,
    "--topk", "48",
    "--neighbor_blend", "0.8",
    "--evidence_temperature", "0.85",
    "--prior_aux_weight", "0.0",
    "--match_aux_weight", "0.18",
    "--support_margin_weight", "0.05",
    "--support_margin", "0.05",
    "--gate_teacher_weight", "0.06",
    "--match_preference_weight", "0.16",
    "--match_positive_margin", "0.08",
    "--evidence_rich_aux_scale", "1.5",
    "--decorrelation_weight", "0.01",
    "--prior_branch_dropout", "0.35",
    "--match_gate_floor", "0.0",
    "--selector_keep_ratio", "0.35",
    "--selector_temperature", "0.7",
    "--selector_floor", "0.6",
    "--sparse_selection_weight", "0.01",
    "--enable_uncertainty_calibration",
    "--uncertainty_weight", "0.0",
    "--uncertainty_scale", "0.05",
    "--prior_bias_weight", "0.02",
    "--prior_bias_scale", "0.2",
    "--drug_confusion_weight", "0.03",
    "--drug_confusion_floor", "0.55",
    "--drug_confusion_margin", "0.08",
    "--hierarchy_consistency_weight", "0.002",
    "--hierarchy_low_degree_quantile", "0.2",
    "--hard_negative_ratio", "0.45",
    "--hard_negative_weight", "0.7",
    "--positive_evidence_weight", "0.3",
    "--curriculum_sharpness", "6.0",
    "--negative_sampler", "conflict",
    "--distribution_random_ratio", "0.35",
    "--distribution_matched_ratio", "0.4",
    "--confusion_mining_weight", "0.9",
]

SCENARIO_COMMON = [
    item
    for idx, item in enumerate(COMMON)
    if item not in {"--negative_sampler", "--distribution_random_ratio", "--distribution_matched_ratio"}
    and (idx == 0 or COMMON[idx - 1] not in {"--negative_sampler", "--distribution_random_ratio", "--distribution_matched_ratio"})
]


def run_job(name: str, script: str, args: list[str]) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out_log = LOG_DIR / f"{name}.log"
    marker = LOG_DIR / f"{name}.done"
    if marker.exists():
        print(f"SKIP {name}")
        return
    cmd = [sys.executable, script, *args]
    print("RUN", name)
    with out_log.open("w", encoding="utf-8") as out:
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=out, stderr=subprocess.STDOUT)
    marker.write_text("done\n", encoding="utf-8")


def main() -> None:
    # Main result with fold predictions for ROC/PR curves.
    run_job(
        "main_predictions",
        "scripts/main.py",
        [*COMMON, "--save_fold_predictions", "--tag", "paper_main"],
    )

    ablations = [
        ("ablation_wo_microbe_evidence", ["--disable_microbe_evidence"]),
        ("ablation_wo_drug_evidence", ["--disable_drug_evidence"]),
        ("ablation_wo_bipartite_matching", ["--disable_bipartite_matching"]),
        ("ablation_wo_genus_prior", ["--disable_genus_prior"]),
        ("ablation_wo_confusion_mining", ["--confusion_mining_weight", "0.0"]),
        ("ablation_wo_conflict_curriculum", ["--disable_conflict_curriculum"]),
    ]
    for name, extra in ablations:
        run_job(
            name,
            "scripts/main.py",
            [*COMMON, *extra, "--tag", f"paper_{name}"],
        )

    run_job(
        "low_degree_microbe",
        "scripts/low_degree.py",
        [*SCENARIO_COMMON, "--low_degree_quantile", "0.25", "--tag", "paper_low_degree"],
    )

    run_job(
        "generalization",
        "scripts/generalization.py",
        ["--datasets", "abiofilm,drugvirus", "--mode", "full", "--tag", "paper_generalization"],
    )


if __name__ == "__main__":
    main()
