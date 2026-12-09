
if __name__ == "__main__":
    raise SystemExit("Historical entry point disabled for the corrected evaluation. From the repository root use: python -B run_strict.py --dataset mdad --mode prepare. See README.md for all datasets and modes.")

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.vendor'))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.data.dataset import build_index_maps, load_dataset
from src.data.similarity import build_interaction_matrix
from src.eval.metrics import compute_metrics
from src.train.lbemda import (
    LocalBipartiteMatchConfig,
    train_local_bipartite_match_tower,
)
from src.train.negative_sampling import build_conflict_weights, sample_conflict_negatives


DATA_BASE = ROOT / 'data'
RAW_DATA_DEFAULT = DATA_BASE / 'mdad' / 'raw'
DEFAULT_DATASET_ROOT = ROOT / 'data' / 'mdad' / 'processed'


def infer_raw_data_root(dataset_name: str) -> Path:
    normalized = (dataset_name or 'mdad').strip().lower()
    mapping = {
        'mdad': 'mdad',
        'abiofilm': 'abiofilm',
        'drugvirus': 'drugvirus',
    }
    folder = mapping.get(normalized, dataset_name)
    return DATA_BASE / folder / 'raw'


def infer_dataset_name(dataset_root: Path) -> str:
    try:
        stats_path = dataset_root / 'stats.json'
        if stats_path.exists():
            import json as _json
            with open(stats_path, 'r', encoding='utf-8') as f:
                stats = _json.load(f)
            if isinstance(stats, dict) and stats.get('dataset_name'):
                return str(stats['dataset_name'])
    except Exception:
        pass
    return dataset_root.parent.name


def sample_balanced_dataset(interaction: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    pos_pairs = np.argwhere(interaction == 1)
    neg_pairs = np.argwhere(interaction == 0)
    neg_sampled = neg_pairs[rng.choice(len(neg_pairs), size=len(pos_pairs), replace=False)]
    all_pairs = np.vstack([pos_pairs, neg_sampled]).astype(np.int64)
    all_labels = np.concatenate([
        np.ones(len(pos_pairs), dtype=np.int64),
        np.zeros(len(neg_sampled), dtype=np.int64),
    ])
    perm = rng.permutation(len(all_pairs))
    return all_pairs[perm], all_labels[perm]


def balanced_kfold_splits(num_samples: int, n_splits: int, seed: int):
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(num_samples)
    folds = np.array_split(shuffled, n_splits)
    for fold_id in range(len(folds)):
        test_idx = folds[fold_id]
        train_idx = np.concatenate([folds[idx] for idx in range(len(folds)) if idx != fold_id])
        yield train_idx, test_idx


def summarize_metrics(fold_metrics):
    if not fold_metrics:
        raise RuntimeError('No valid low-degree folds were produced.')
    summary = {}
    for key in ['auc', 'aupr', 'accuracy', 'precision', 'recall', 'f1', 'mcc']:
        values = np.array([row[key] for row in fold_metrics], dtype=float)
        summary[key] = float(values.mean())
        summary[f'{key}_std'] = float(values.std(ddof=0))
    return summary


def build_train_interaction(shape, train_pairs: np.ndarray, train_labels: np.ndarray):
    interaction = np.zeros(shape, dtype=np.float32)
    pos_pairs = train_pairs[train_labels > 0.5]
    if len(pos_pairs) > 0:
        interaction[pos_pairs[:, 0], pos_pairs[:, 1]] = 1.0
    return interaction


def normalize_rows(x: np.ndarray):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return x / norms


def build_neighbor_graph(similarity: np.ndarray, feature: np.ndarray, topk: int, blend: float):
    feature_norm = normalize_rows(feature)
    feature_cos = feature_norm @ feature_norm.T
    fused = blend * similarity + (1.0 - blend) * feature_cos
    fused = fused.copy()
    np.fill_diagonal(fused, -np.inf)
    order = np.argsort(fused, axis=1)[:, ::-1]
    idx = order[:, :topk].astype(np.int64)
    row_idx = np.arange(fused.shape[0])[:, None]
    score = fused[row_idx, idx].astype(np.float32)
    score[~np.isfinite(score)] = 0.0
    return idx, score


def extract_genus(name: str) -> str:
    if not name:
        return ''
    parts = re.split(r'\s+', name.strip())
    for part in parts:
        token = re.sub(r'[^A-Za-z]', '', part)
        if token:
            return token.lower()
    return ''


def build_genus_prior(microbe_rows):
    genera = [extract_genus(row.get('microbe_name', '')) for row in microbe_rows]
    size = len(genera)
    prior = np.zeros((size, size), dtype=np.float32)
    for i, genus_i in enumerate(genera):
        for j, genus_j in enumerate(genera):
            if genus_i and genus_i == genus_j:
                prior[i, j] = 1.0
    np.fill_diagonal(prior, 1.0)
    return prior


def build_low_degree_mask(train_interaction: np.ndarray, test_pairs: np.ndarray, quantile: float):
    microbe_degree = train_interaction.sum(axis=1)
    active = microbe_degree > 0
    active_degrees = microbe_degree[active]
    if len(active_degrees) == 0:
        threshold = 0.0
    else:
        threshold = float(np.quantile(active_degrees, quantile))
    low_degree_microbes = np.flatnonzero((microbe_degree <= threshold) & (microbe_degree > 0))
    if len(low_degree_microbes) == 0 and np.any(microbe_degree > 0):
        min_positive_degree = microbe_degree[microbe_degree > 0].min()
        low_degree_microbes = np.flatnonzero(microbe_degree == min_positive_degree)
    mask = np.isin(test_pairs[:, 0], low_degree_microbes)
    return mask, low_degree_microbes.astype(np.int64), threshold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_splits', type=int, default=3)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--prior_hidden_dim', type=int, default=48)
    parser.add_argument('--match_map_channels', type=int, default=16)
    parser.add_argument('--match_conv_dim', type=int, default=32)
    parser.add_argument('--match_hidden_dim', type=int, default=160)
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--lr', type=float, default=0.0015)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--dropout', type=float, default=0.08)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--topk', type=int, default=24)
    parser.add_argument('--neighbor_blend', type=float, default=0.7)
    parser.add_argument('--view_dropout', type=float, default=0.05)
    parser.add_argument('--evidence_temperature', type=float, default=0.65)
    parser.add_argument('--prior_aux_weight', type=float, default=0.0)
    parser.add_argument('--match_aux_weight', type=float, default=0.3)
    parser.add_argument('--support_margin_weight', type=float, default=0.05)
    parser.add_argument('--support_margin', type=float, default=0.05)
    parser.add_argument('--gate_teacher_weight', type=float, default=0.06)
    parser.add_argument('--match_preference_weight', type=float, default=0.16)
    parser.add_argument('--match_positive_margin', type=float, default=0.08)
    parser.add_argument('--evidence_rich_aux_scale', type=float, default=1.5)
    parser.add_argument('--decorrelation_weight', type=float, default=0.01)
    parser.add_argument('--prior_branch_dropout', type=float, default=0.35)
    parser.add_argument('--match_gate_floor', type=float, default=0.0)
    parser.add_argument('--selector_keep_ratio', type=float, default=0.35)
    parser.add_argument('--selector_temperature', type=float, default=0.70)
    parser.add_argument('--selector_floor', type=float, default=0.60)
    parser.add_argument('--sparse_selection_weight', type=float, default=0.01)
    parser.add_argument('--uncertainty_weight', type=float, default=0.0)
    parser.add_argument('--uncertainty_scale', type=float, default=0.05)
    parser.add_argument('--prior_bias_weight', type=float, default=0.02)
    parser.add_argument('--prior_bias_scale', type=float, default=0.20)
    parser.add_argument('--drug_confusion_weight', type=float, default=0.03)
    parser.add_argument('--drug_confusion_floor', type=float, default=0.55)
    parser.add_argument('--drug_confusion_margin', type=float, default=0.08)
    parser.add_argument('--candidate_multiplier', type=int, default=6)
    parser.add_argument('--hard_negative_ratio', type=float, default=0.45)
    parser.add_argument('--hard_negative_weight', type=float, default=0.70)
    parser.add_argument('--positive_evidence_weight', type=float, default=0.30)
    parser.add_argument('--curriculum_sharpness', type=float, default=6.0)
    parser.add_argument('--confusion_mining_weight', type=float, default=0.8)
    parser.add_argument('--hierarchy_consistency_weight', type=float, default=0.0)
    parser.add_argument('--hierarchy_low_degree_quantile', type=float, default=0.2)
    parser.add_argument('--low_degree_quantile', type=float, default=0.25)
    parser.add_argument('--dataset_root', type=str, default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument('--dataset_name', type=str, default='')
    parser.add_argument('--dataset_tag', type=str, default='')
    parser.add_argument('--raw_data_root', type=str, default='')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--disable_microbe_evidence', action='store_true')
    parser.add_argument('--disable_drug_evidence', action='store_true')
    parser.add_argument('--disable_genus_prior', action='store_true')
    parser.add_argument('--disable_bipartite_matching', action='store_true')
    parser.add_argument('--enable_sparse_selection', action='store_true')
    parser.add_argument('--enable_uncertainty_calibration', action='store_true')
    parser.add_argument('--enable_prior_bias_correction', action='store_true')
    parser.add_argument('--enable_drug_confusion_suppression', action='store_true')
    parser.add_argument('--disable_conflict_curriculum', action='store_true')
    parser.add_argument('--tag', type=str, default='')
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    dataset_name = args.dataset_name or infer_dataset_name(dataset_root)
    dataset = load_dataset(dataset_root)
    maps = build_index_maps(dataset)
    full_interaction = build_interaction_matrix(dataset.associations, maps['microbe_to_idx'], maps['drug_to_idx'])
    all_pairs, all_labels = sample_balanced_dataset(full_interaction, seed=args.seed)

    raw_data_root = Path(args.raw_data_root) if args.raw_data_root else infer_raw_data_root(dataset_name)
    microbe_similarity = np.loadtxt(raw_data_root / 'microbe_similarity.txt').astype(np.float32)
    drug_similarity = np.loadtxt(raw_data_root / 'drug_similarity.txt').astype(np.float32)
    microbe_feature = np.loadtxt(raw_data_root / 'microbe_features.txt').astype(np.float32)
    drug_feature = np.loadtxt(raw_data_root / 'drug_features.txt').astype(np.float32)

    microbe_neighbor_idx, microbe_neighbor_score = build_neighbor_graph(
        similarity=microbe_similarity,
        feature=microbe_feature,
        topk=args.topk,
        blend=args.neighbor_blend,
    )
    drug_neighbor_idx, drug_neighbor_score = build_neighbor_graph(
        similarity=drug_similarity,
        feature=drug_feature,
        topk=args.topk,
        blend=args.neighbor_blend,
    )
    genus_prior = build_genus_prior(dataset.microbes)

    fold_metrics = []
    fold_info = []
    for fold_id, (train_idx, test_idx) in enumerate(balanced_kfold_splits(len(all_pairs), args.n_splits, args.seed), start=1):
        raw_train_pairs = all_pairs[train_idx]
        raw_train_labels = all_labels[train_idx].astype(np.float32)
        test_pairs = all_pairs[test_idx]
        test_labels = all_labels[test_idx]
        train_interaction = build_train_interaction(full_interaction.shape, raw_train_pairs, raw_train_labels)
        train_pos_pairs = raw_train_pairs[raw_train_labels > 0.5]

        if args.disable_conflict_curriculum:
            train_pairs = raw_train_pairs
            train_labels = raw_train_labels
            train_weights = np.ones_like(train_labels, dtype=np.float32)
            curriculum_info = {'curriculum': 'disabled'}
        else:
            test_negative_pairs = test_pairs[test_labels < 0.5]
            train_neg_pairs, negative_info = sample_conflict_negatives(
                full_interaction=full_interaction,
                train_interaction=train_interaction,
                exclude_pairs=test_negative_pairs,
                count=len(train_pos_pairs),
                seed=args.seed + fold_id,
                hard_negative_ratio=args.hard_negative_ratio,
                candidate_multiplier=args.candidate_multiplier,
                microbe_neighbor_idx=microbe_neighbor_idx,
                microbe_neighbor_score=microbe_neighbor_score,
                drug_neighbor_idx=drug_neighbor_idx,
                drug_neighbor_score=drug_neighbor_score,
                genus_prior=genus_prior,
                confusion_mining_weight=args.confusion_mining_weight,
            )
            train_pairs = np.vstack([train_pos_pairs, train_neg_pairs]).astype(np.int64)
            train_labels = np.concatenate([
                np.ones(len(train_pos_pairs), dtype=np.float32),
                np.zeros(len(train_neg_pairs), dtype=np.float32),
            ])
            train_weights, weight_info = build_conflict_weights(
                train_pairs=train_pairs,
                train_labels=train_labels,
                train_interaction=train_interaction,
                microbe_neighbor_idx=microbe_neighbor_idx,
                microbe_neighbor_score=microbe_neighbor_score,
                drug_neighbor_idx=drug_neighbor_idx,
                drug_neighbor_score=drug_neighbor_score,
                genus_prior=genus_prior,
                positive_evidence_weight=args.positive_evidence_weight,
                hard_negative_weight=args.hard_negative_weight,
                sharpness=args.curriculum_sharpness,
                confusion_mining_weight=args.confusion_mining_weight,
            )
            perm = np.random.default_rng(args.seed + fold_id).permutation(len(train_pairs))
            train_pairs = train_pairs[perm]
            train_labels = train_labels[perm]
            train_weights = train_weights[perm]
            curriculum_info = {'curriculum': 'enabled', **negative_info, **weight_info}

        subset_mask, low_degree_microbes, threshold = build_low_degree_mask(
            train_interaction=train_interaction,
            test_pairs=test_pairs,
            quantile=args.low_degree_quantile,
        )
        subset_pairs = test_pairs[subset_mask]
        subset_labels = test_labels[subset_mask]
        if len(subset_pairs) == 0 or np.unique(subset_labels).size < 2:
            print(
                f'fold {fold_id}: skipped because low-degree subset is invalid '
                f'(pairs={len(subset_pairs)}, labels={np.unique(subset_labels).size})'
            )
            continue

        config = LocalBipartiteMatchConfig(
            hidden_dim=args.hidden_dim,
            prior_hidden_dim=args.prior_hidden_dim,
            match_map_channels=args.match_map_channels,
            match_conv_dim=args.match_conv_dim,
            match_hidden_dim=args.match_hidden_dim,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            val_ratio=args.val_ratio,
            patience=args.patience,
            batch_size=args.batch_size,
            seed=args.seed + fold_id,
            device=args.device,
            view_dropout=args.view_dropout,
            evidence_temperature=args.evidence_temperature,
            prior_aux_weight=args.prior_aux_weight,
            match_aux_weight=args.match_aux_weight,
            support_margin_weight=args.support_margin_weight,
            support_margin=args.support_margin,
            gate_teacher_weight=args.gate_teacher_weight,
            match_preference_weight=args.match_preference_weight,
            match_positive_margin=args.match_positive_margin,
            evidence_rich_aux_scale=args.evidence_rich_aux_scale,
            decorrelation_weight=args.decorrelation_weight,
            prior_branch_dropout=args.prior_branch_dropout,
            match_gate_floor=args.match_gate_floor,
            selector_keep_ratio=args.selector_keep_ratio,
            selector_temperature=args.selector_temperature,
            selector_floor=args.selector_floor,
            sparse_selection_weight=args.sparse_selection_weight,
            uncertainty_weight=args.uncertainty_weight,
            uncertainty_scale=args.uncertainty_scale,
            prior_bias_weight=args.prior_bias_weight,
            prior_bias_scale=args.prior_bias_scale,
            drug_confusion_weight=args.drug_confusion_weight,
            drug_confusion_floor=args.drug_confusion_floor,
            drug_confusion_margin=args.drug_confusion_margin,
            hierarchy_consistency_weight=args.hierarchy_consistency_weight,
            hierarchy_low_degree_quantile=args.hierarchy_low_degree_quantile,
            use_microbe_evidence=not args.disable_microbe_evidence,
            use_drug_evidence=not args.disable_drug_evidence,
            use_genus_prior=not args.disable_genus_prior,
            use_bipartite_matching=not args.disable_bipartite_matching,
            use_sparse_selection=args.enable_sparse_selection,
            use_uncertainty_calibration=args.enable_uncertainty_calibration,
            use_prior_bias_correction=args.enable_prior_bias_correction,
            use_drug_confusion_suppression=args.enable_drug_confusion_suppression,
            use_early_stopping=True,
        )
        model = train_local_bipartite_match_tower(
            train_pairs=train_pairs,
            train_labels=train_labels,
            microbe_similarity=microbe_similarity,
            microbe_attribute=microbe_feature,
            drug_similarity=drug_similarity,
            drug_attribute=drug_feature,
            train_interaction=train_interaction,
            microbe_neighbor_idx=microbe_neighbor_idx,
            microbe_neighbor_score=microbe_neighbor_score,
            drug_neighbor_idx=drug_neighbor_idx,
            drug_neighbor_score=drug_neighbor_score,
            genus_prior=genus_prior,
            config=config,
            train_weights=train_weights,
        )
        scores = model.predict_pairs(
            microbe_similarity=microbe_similarity,
            microbe_attribute=microbe_feature,
            drug_similarity=drug_similarity,
            drug_attribute=drug_feature,
            pairs=subset_pairs,
            device=args.device,
        )
        metrics = compute_metrics(subset_labels, scores)
        metrics['fold'] = fold_id
        metrics['subset_pairs'] = int(len(subset_pairs))
        metrics['subset_positives'] = int(subset_labels.sum())
        metrics['low_degree_microbes'] = int(len(low_degree_microbes))
        metrics['degree_threshold'] = float(threshold)
        fold_metrics.append(metrics)
        fold_info.append({
            'fold': fold_id,
            'subset_pairs': int(len(subset_pairs)),
            'subset_positives': int(subset_labels.sum()),
            'subset_negatives': int(len(subset_labels) - subset_labels.sum()),
            'low_degree_microbes': low_degree_microbes.tolist(),
            'degree_threshold': float(threshold),
            'train_size': int(len(train_pairs)),
            'positive_train_size': int(np.sum(train_labels > 0.5)),
            'negative_train_size': int(np.sum(train_labels < 0.5)),
            **curriculum_info,
        })
        print(
            f"fold {fold_id}: auc={metrics['auc']:.4f}, aupr={metrics['aupr']:.4f}, "
            f"f1={metrics['f1']:.4f}, mcc={metrics['mcc']:.4f}, "
            f"subset_pairs={len(subset_pairs)}, low_degree_microbes={len(low_degree_microbes)}"
        )

    result = {
        'dataset': dataset_name,
        'model': 'local_bipartite_match',
        'protocol': f'low_degree_microbe_subset_q{args.low_degree_quantile}_{args.n_splits}fold',
        'config': {**vars(args), 'dataset_root': str(dataset_root), 'raw_data_root': str(raw_data_root)},
        'folds': fold_metrics,
        'fold_info': fold_info,
        'summary': summarize_metrics(fold_metrics),
    }

    out_dir = ROOT / 'results' / 'tables'
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix_parts = [f'low_degree_microbe_q{str(args.low_degree_quantile).replace(".", "p")}']
    if args.disable_microbe_evidence:
        suffix_parts.append('w_o_microbe_evidence')
    if args.disable_drug_evidence:
        suffix_parts.append('w_o_drug_evidence')
    if args.disable_genus_prior:
        suffix_parts.append('w_o_genus_prior')
    if args.disable_bipartite_matching:
        suffix_parts.append('w_o_bipartite_matching')
    if args.enable_sparse_selection:
        suffix_parts.append('sparse_selection')
    if args.enable_uncertainty_calibration:
        suffix_parts.append('uncertainty_calibration')
    if args.hierarchy_consistency_weight > 0:
        suffix_parts.append('hierarchy_consistency')
    if args.enable_prior_bias_correction:
        suffix_parts.append('prior_bias_correction')
    if args.enable_drug_confusion_suppression:
        suffix_parts.append('drug_confusion_suppression')
    if args.confusion_mining_weight > 0:
        suffix_parts.append('confusion_mining')
    if args.disable_conflict_curriculum:
        suffix_parts.append('w_o_conflict_curriculum')
    dataset_suffix = f'_{args.dataset_tag}' if args.dataset_tag else ''
    tag_suffix = f'_{args.tag}' if args.tag else ''
    out_path = out_dir / f"local_bipartite_match{dataset_suffix}_{'_'.join(suffix_parts)}{tag_suffix}_{args.n_splits}fold.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(result['summary'], ensure_ascii=False, indent=2))
    print(f'Results saved to: {out_path}')


if __name__ == '__main__':
    main()
