from __future__ import annotations

if __name__ == "__main__":
    raise SystemExit("Historical entry point disabled for the corrected evaluation. From the repository root use: python -B run_strict.py --dataset mdad --mode prepare. See README.md for all datasets and modes.")


import csv
import json
import os
import re
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "results" / "tables"
RUNNER = ROOT / "scripts" / "main.py"
LOG_PATH = ROOT / "results" / "logs" / "sensitivity.log"
DEVICE = os.environ.get("LBEMDA_DEVICE", "cuda")

GRID = OrderedDict(
    [
        ("topk", [24, 32, 40, 48, 56]),
        ("neighbor_blend", [0.6, 0.7, 0.8, 0.9]),
        ("match_aux_weight", [0.0, 0.1, 0.18, 0.3, 0.5]),
        ("confusion_mining_weight", [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
    ]
)

SELECTED = {
    "topk": 48,
    "neighbor_blend": 0.8,
    "match_aux_weight": 0.18,
    "confusion_mining_weight": 0.9,
}

BASE_ARGS = [
    "--dataset_root", str(ROOT / "data" / "mdad" / "processed"),
    "--raw_data_root", str(ROOT / "data" / "mdad" / "raw"),
    "--n_splits", "10",
    "--epochs", "35",
    "--patience", "8",
    "--batch_size", "1024",
    "--seed", "42",
    "--device", DEVICE,
    "--prior_aux_weight", "0.0",
    "--prior_branch_dropout", "0.35",
    "--match_aux_weight", "0.18",
    "--match_preference_weight", "0.16",
    "--match_gate_floor", "0.0",
    "--evidence_rich_aux_scale", "1.5",
    "--hierarchy_consistency_weight", "0.002",
    "--hierarchy_low_degree_quantile", "0.2",
    "--topk", "48",
    "--neighbor_blend", "0.8",
    "--evidence_temperature", "0.85",
    "--lr", "0.0008",
    "--dropout", "0.04",
    "--hidden_dim", "64",
    "--match_hidden_dim", "160",
    "--candidate_multiplier", "6",
    "--hard_negative_ratio", "0.45",
    "--hard_negative_weight", "0.7",
    "--positive_evidence_weight", "0.3",
    "--enable_uncertainty_calibration",
    "--uncertainty_weight", "0.0",
    "--uncertainty_scale", "0.05",
    "--confusion_mining_weight", "0.9",
]

REUSE = {}


def tag_value(value: float | int) -> str:
    if isinstance(value, int) or float(value).is_integer():
        return str(int(value))
    return f"{value:g}".replace(".", "p")


def result_tag(parameter: str, value: float | int) -> str:
    return f"sensitivity_{parameter}_{tag_value(value)}"


def find_result(tag: str) -> Path | None:
    matches = sorted(TABLE_DIR.glob(f"local_bipartite_match*_{tag}_10fold.json"))
    return matches[-1] if matches else None


def log(message: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def summary_from_file(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8")
    match = re.search(r'"summary"\s*:\s*\{(.*?)\}\s*\}?\s*$', text, flags=re.S)
    if not match:
        raise RuntimeError(f"No summary block found in {path}")
    return json.loads("{" + match.group(1) + "}")


def run_setting(parameter: str, value: float | int) -> Path:
    reused = REUSE.get((parameter, value))
    if reused:
        path = TABLE_DIR / reused
        if path.exists():
            log(f"REUSE {parameter}={value}: {path}")
            return path

    tag = result_tag(parameter, value)
    existing = find_result(tag)
    if existing:
        log(f"SKIP {parameter}={value}: {existing}")
        return existing

    cmd = [
        sys.executable,
        str(RUNNER.relative_to(ROOT)),
        *BASE_ARGS,
        f"--{parameter}",
        str(value),
        "--tag",
        tag,
    ]
    log("RUN " + " ".join(cmd))
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as log_file:
        subprocess.run(
            cmd,
            cwd=ROOT,
            check=True,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    out = find_result(tag)
    if out is None:
        raise RuntimeError(f"Missing output for {tag}")
    return out


def main() -> None:
    rows: list[dict[str, object]] = []
    for parameter, values in GRID.items():
        for value in values:
            path = run_setting(parameter, value)
            summary = summary_from_file(path)
            row: dict[str, object] = {
                "parameter": parameter,
                "value": f"{value:g}" if isinstance(value, float) else str(value),
                "result_file": str(path),
            }
            for metric in ["auc", "aupr", "accuracy", "precision", "recall", "f1", "mcc"]:
                row[metric] = summary[metric]
                row[f"{metric}_std"] = summary[f"{metric}_std"]
            rows.append(row)

    out_csv = TABLE_DIR / "sensitivity_results.csv"
    fields = [
        "parameter", "value",
        "auc", "auc_std", "aupr", "aupr_std", "accuracy", "accuracy_std",
        "precision", "precision_std", "recall", "recall_std", "f1", "f1_std",
        "mcc", "mcc_std", "result_file",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for parameter, values in GRID.items():
        group = [row for row in rows if row["parameter"] == parameter]
        selected = next(row for row in group if abs(float(row["value"]) - SELECTED[parameter]) < 1e-12)
        best = max(group, key=lambda row: float(row["aupr"]))
        summary_rows.append(
            {
                "parameter": parameter,
                "selected_value": f"{SELECTED[parameter]:g}",
                "best_value_by_aupr": best["value"],
                "selected_aupr": f"{float(selected['aupr']):.6f}",
                "best_aupr": f"{float(best['aupr']):.6f}",
                "delta_aupr": f"{float(best['aupr']) - float(selected['aupr']):.6f}",
                "selected_recall": f"{float(selected['recall']):.6f}",
                "best_recall": f"{float(best['recall']):.6f}",
                "selected_f1": f"{float(selected['f1']):.6f}",
                "best_f1": f"{float(best['f1']):.6f}",
                "selected_mcc": f"{float(selected['mcc']):.6f}",
                "best_mcc": f"{float(best['mcc']):.6f}",
            }
        )

    out_summary = TABLE_DIR / "sensitivity_summary.csv"
    with out_summary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    log(f"SAVED {out_csv}")
    log(f"SAVED {out_summary}")


if __name__ == "__main__":
    main()
