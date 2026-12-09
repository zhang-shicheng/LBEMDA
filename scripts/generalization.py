from __future__ import annotations

if __name__ == "__main__":
    raise SystemExit("Historical entry point disabled for the corrected evaluation. From the repository root use: python -B run_strict.py --dataset mdad --mode prepare. See README.md for all datasets and modes.")


import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / 'scripts' / 'preprocessing.py'
RUNNER = ROOT / 'scripts' / 'main.py'
TABLE_DIR = ROOT / 'results' / 'tables'
DEVICE = os.environ.get('LBEMDA_DEVICE', 'cuda')

DATASETS = {
    'abiofilm': {
        'dataset_name': 'aBiofilm',
        'input_root': str(ROOT / 'data' / 'abiofilm' / 'raw'),
        'output_root': ROOT / 'data' / 'abiofilm' / 'processed',
        'entity1_label': 'microbe',
        'entity1_file': None,
    },
    'drugvirus': {
        'dataset_name': 'DrugVirus',
        'input_root': str(ROOT / 'data' / 'drugvirus' / 'raw'),
        'output_root': ROOT / 'data' / 'drugvirus' / 'processed',
        'entity1_label': 'virus',
        'entity1_file': 'viruses.xlsx',
    },
}

METRICS = ['auc', 'aupr', 'f1', 'mcc']


def parse_args():
    parser = argparse.ArgumentParser(description='Run cross-dataset generalization experiments for local_bipartite_match.')
    parser.add_argument('--datasets', type=str, default='abiofilm,drugvirus')
    parser.add_argument('--mode', choices=['full', 'core'], default='full')
    parser.add_argument('--n_splits', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tag', type=str, default='generalization')
    return parser.parse_args()


def run_command(cmd: list[str]):
    print('RUN', ' '.join(cmd))
    result = subprocess.run(cmd, cwd=ROOT, text=True)
    if result.returncode != 0:
        raise RuntimeError(f'Command failed: {cmd}')


def prepare_dataset(spec: dict):
    cmd = [
        sys.executable,
        str(PREP.relative_to(ROOT)),
        '--input_root', spec['input_root'],
        '--output_root', str(spec['output_root']),
        '--name', spec['dataset_name'],
        '--entity1_label', spec['entity1_label'],
    ]
    if spec.get('entity1_file'):
        cmd.extend(['--entity1_file', spec['entity1_file']])
    run_command(cmd)


def build_runner_cmd(args, dataset_key: str, spec: dict):
    cmd = [
        sys.executable,
        str(RUNNER.relative_to(ROOT)),
        '--dataset_root', str(spec['output_root']),
        '--dataset_name', spec['dataset_name'],
        '--dataset_tag', dataset_key,
        '--raw_data_root', spec['input_root'],
        '--n_splits', str(args.n_splits),
        '--epochs', str(args.epochs),
        '--lr', '0.0008',
        '--dropout', '0.04',
        '--hidden_dim', '64',
        '--match_hidden_dim', '160',
        '--patience', str(args.patience),
        '--batch_size', str(args.batch_size),
        '--seed', str(args.seed),
        '--device', DEVICE,
        '--topk', '48',
        '--neighbor_blend', '0.8',
        '--evidence_temperature', '0.85',
        '--prior_aux_weight', '0.0',
        '--prior_branch_dropout', '0.35',
        '--match_aux_weight', '0.18',
        '--match_preference_weight', '0.16',
        '--match_gate_floor', '0.0',
        '--evidence_rich_aux_scale', '1.5',
        '--hierarchy_consistency_weight', '0.002',
        '--hierarchy_low_degree_quantile', '0.2',
        '--candidate_multiplier', '6',
        '--hard_negative_ratio', '0.45',
        '--hard_negative_weight', '0.7',
        '--positive_evidence_weight', '0.3',
        '--tag', f'{args.tag}_{args.mode}',
    ]
    if args.mode == 'full':
        cmd.extend([
            '--enable_uncertainty_calibration',
            '--uncertainty_weight', '0.0',
            '--uncertainty_scale', '0.05',
            '--confusion_mining_weight', '0.9',
        ])
    return cmd


def locate_result(dataset_key: str, tag: str, mode: str, n_splits: int):
    pattern = f'local_bipartite_match_{dataset_key}*_{tag}_{mode}_{n_splits}fold.json'
    matches = sorted(TABLE_DIR.glob(pattern))
    if not matches:
        raise FileNotFoundError(f'No result file matched: {pattern}')
    return matches[-1]


def load_summary(path: Path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    row = {
        'dataset': data['dataset'],
        'result_file': str(path),
    }
    for metric in METRICS:
        row[metric] = float(data['summary'][metric])
        row[f'{metric}_std'] = float(data['summary'][f'{metric}_std'])
    return row


def save_outputs(rows: list[dict], args):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLE_DIR / f'local_bipartite_match_generalization_{args.mode}_{args.n_splits}fold.csv'
    json_path = TABLE_DIR / f'local_bipartite_match_generalization_{args.mode}_{args.n_splits}fold.json'
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['dataset', 'auc', 'auc_std', 'aupr', 'aupr_std', 'f1', 'f1_std', 'mcc', 'mcc_std', 'result_file'],
        )
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({'mode': args.mode, 'n_splits': args.n_splits, 'rows': rows}, f, ensure_ascii=False, indent=2)
    print('Saved CSV to', csv_path)
    print('Saved JSON to', json_path)


if __name__ == '__main__':
    args = parse_args()
    dataset_keys = [item.strip().lower() for item in args.datasets.split(',') if item.strip()]
    rows = []
    for dataset_key in dataset_keys:
        if dataset_key not in DATASETS:
            raise KeyError(f'Unknown dataset: {dataset_key}')
        spec = DATASETS[dataset_key]
        prepare_dataset(spec)
        run_command(build_runner_cmd(args, dataset_key, spec))
        result_path = locate_result(dataset_key, args.tag, args.mode, args.n_splits)
        rows.append(load_summary(result_path))
    save_outputs(rows, args)
