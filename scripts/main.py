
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
import torch

from src.data.dataset import build_index_maps, load_dataset
from src.data.similarity import build_interaction_matrix
from src.eval.metrics import compute_metrics
from src.train.lbemda import (
    LocalBipartiteMatchConfig,
    train_local_bipartite_match_tower,
)
from src.train.negative_sampling import (
    build_conflict_weights,
    sample_conflict_negatives,
    sample_distribution_balanced_negatives,
)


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


def recalibrate_similarity(similarity: np.ndarray, feature: np.ndarray, strength: float):
    if strength <= 0.0:
        return similarity.astype(np.float32)
    feature_norm = normalize_rows(feature)
    feature_cos = feature_norm @ feature_norm.T
    agreement = np.clip(1.0 - np.abs(similarity - feature_cos), 0.0, 1.0)
    recalibrated = similarity * (1.0 + strength * (agreement - 0.5))
    recalibrated = np.clip(recalibrated, 0.0, None).astype(np.float32)
    np.fill_diagonal(recalibrated, 1.0)
    return recalibrated


def build_low_rank_prior(train_interaction: np.ndarray, rank: int):
    if rank <= 0:
        return None
    u, s, vt = np.linalg.svd(train_interaction.astype(np.float32), full_matrices=False)
    keep = min(rank, len(s))
    if keep <= 0:
        return None
    reconstructed = (u[:, :keep] * s[:keep]) @ vt[:keep]
    finite = reconstructed[np.isfinite(reconstructed)]
    if finite.size == 0:
        return np.zeros_like(train_interaction, dtype=np.float32)
    lo, hi = np.percentile(finite, [1.0, 99.0])
    if hi - lo < 1e-8:
        return np.zeros_like(train_interaction, dtype=np.float32)
    prior = np.clip((reconstructed - lo) / (hi - lo), 0.0, 1.0)
    prior = np.log(np.clip(prior, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - prior, 1e-4, 1.0))
    return prior.astype(np.float32)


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_splits', type=int, default=3)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--prior_hidden_dim', type=int, default=48)
    parser.add_argument('--match_map_channels', type=int, default=16)
    parser.add_argument('--match_conv_dim', type=int, default=32)
    parser.add_argument('--match_hidden_dim', type=int, default=160)
    parser.add_argument('--epochs', type=int, default=220)
    parser.add_argument('--lr', type=float, default=0.0015)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--dropout', type=float, default=0.08)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--patience', type=int, default=25)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--topk', type=int, default=12)
    parser.add_argument('--neighbor_blend', type=float, default=0.7)
    parser.add_argument('--view_dropout', type=float, default=0.05)
    parser.add_argument('--evidence_temperature', type=float, default=0.45)
    parser.add_argument('--prior_aux_weight', type=float, default=0.02)
    parser.add_argument('--match_aux_weight', type=float, default=0.10)
    parser.add_argument('--support_margin_weight', type=float, default=0.05)
    parser.add_argument('--support_margin', type=float, default=0.05)
    parser.add_argument('--gate_teacher_weight', type=float, default=0.06)
    parser.add_argument('--match_preference_weight', type=float, default=0.08)
    parser.add_argument('--match_positive_margin', type=float, default=0.08)
    parser.add_argument('--evidence_rich_aux_scale', type=float, default=1.25)
    parser.add_argument('--decorrelation_weight', type=float, default=0.01)
    parser.add_argument('--prior_branch_dropout', type=float, default=0.10)
    parser.add_argument('--match_gate_floor', type=float, default=0.35)
    parser.add_argument('--selector_keep_ratio', type=float, default=0.35)
    parser.add_argument('--selector_temperature', type=float, default=0.70)
    parser.add_argument('--selector_floor', type=float, default=0.60)
    parser.add_argument('--sparse_selection_weight', type=float, default=0.01)
    parser.add_argument('--uncertainty_weight', type=float, default=0.03)
    parser.add_argument('--uncertainty_scale', type=float, default=0.35)
    parser.add_argument('--prior_bias_weight', type=float, default=0.02)
    parser.add_argument('--prior_bias_scale', type=float, default=0.20)
    parser.add_argument('--drug_confusion_weight', type=float, default=0.03)
    parser.add_argument('--drug_confusion_floor', type=float, default=0.55)
    parser.add_argument('--drug_confusion_margin', type=float, default=0.08)
    parser.add_argument('--similarity_recalibration_strength', type=float, default=0.0)
    parser.add_argument('--low_rank_prior_rank', type=int, default=0)
    parser.add_argument('--low_rank_prior_weight', type=float, default=0.0)
    parser.add_argument('--profile_consistency_weight', type=float, default=0.0)
    parser.add_argument('--profile_consistency_topk', type=int, default=0)
    parser.add_argument('--profile_consistency_temperature', type=float, default=0.70)
    parser.add_argument('--hierarchy_consistency_weight', type=float, default=0.0)
    parser.add_argument('--hierarchy_low_degree_quantile', type=float, default=0.25)
    parser.add_argument('--degree_bias_weight', type=float, default=0.0)
    parser.add_argument('--attribute_consistency_weight', type=float, default=0.0)
    parser.add_argument('--attribute_mask_rate', type=float, default=0.0)
    parser.add_argument('--evidence_perturb_consistency_weight', type=float, default=0.0)
    parser.add_argument('--evidence_perturb_rate', type=float, default=0.10)
    parser.add_argument('--evidence_perturb_target', type=str, default='match', choices=['match', 'total'])
    parser.add_argument('--branch_reliability_weight', type=float, default=0.0)
    parser.add_argument('--branch_reliability_residual', type=float, default=0.0)
    parser.add_argument('--scenario_fusion_weight', type=float, default=0.0)
    parser.add_argument('--adaptive_low_rank_scale', type=float, default=0.0)
    parser.add_argument('--residual_fusion_temperature_prior', type=float, default=1.0)
    parser.add_argument('--residual_fusion_temperature_match', type=float, default=1.0)
    parser.add_argument('--topk_evidence_pool_k', type=int, default=0)
    parser.add_argument('--reliability_pool_strength', type=float, default=0.0)
    parser.add_argument('--dual_axis_residual_scale', type=float, default=0.30)
    parser.add_argument('--candidate_attention_residual_scale', type=float, default=0.20)
    parser.add_argument('--row_column_coattention_residual_scale', type=float, default=0.20)
    parser.add_argument('--evidence_token_attention_residual_scale', type=float, default=0.20)
    parser.add_argument('--candidate_multiplier', type=int, default=6)
    parser.add_argument('--hard_negative_ratio', type=float, default=0.45)
    parser.add_argument('--hard_negative_weight', type=float, default=0.70)
    parser.add_argument('--positive_evidence_weight', type=float, default=0.30)
    parser.add_argument('--curriculum_sharpness', type=float, default=6.0)
    parser.add_argument('--confusion_mining_weight', type=float, default=0.0)
    parser.add_argument('--negative_sampler', type=str, default='conflict', choices=['conflict', 'distribution_balanced'])
    parser.add_argument('--distribution_random_ratio', type=float, default=0.35)
    parser.add_argument('--distribution_matched_ratio', type=float, default=0.40)
    parser.add_argument('--dataset_root', type=str, default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument('--dataset_name', type=str, default='')
    parser.add_argument('--dataset_tag', type=str, default='')
    parser.add_argument('--raw_data_root', type=str, default='')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--disable_microbe_evidence', action='store_true')
    parser.add_argument('--disable_drug_evidence', action='store_true')
    parser.add_argument('--disable_genus_prior', action='store_true')
    parser.add_argument('--disable_bipartite_matching', action='store_true')
    parser.add_argument('--enable_dual_axis_evidence_encoder', action='store_true')
    parser.add_argument('--enable_dual_axis_residual_encoder', action='store_true')
    parser.add_argument('--enable_candidate_guided_evidence_attention', action='store_true')
    parser.add_argument('--enable_candidate_attention_residual', action='store_true')
    parser.add_argument('--enable_row_column_coattention', action='store_true')
    parser.add_argument('--enable_row_column_coattention_residual', action='store_true')
    parser.add_argument('--enable_evidence_token_attention', action='store_true')
    parser.add_argument('--enable_evidence_token_attention_residual', action='store_true')
    parser.add_argument('--enable_support_conflict_channels', action='store_true')
    parser.add_argument('--enable_sparse_selection', action='store_true')
    parser.add_argument('--enable_uncertainty_calibration', action='store_true')
    parser.add_argument('--enable_calibrated_branch_fusion', action='store_true')
    parser.add_argument('--enable_scenario_three_source_fusion', action='store_true')
    parser.add_argument('--enable_temperature_residual_fusion', action='store_true')
    parser.add_argument('--enable_prior_bias_correction', action='store_true')
    parser.add_argument('--enable_drug_confusion_suppression', action='store_true')
    parser.add_argument('--disable_conflict_curriculum', action='store_true')
    parser.add_argument('--save_fold_predictions', action='store_true')
    parser.add_argument('--tag', type=str, default='')
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    dataset_name = args.dataset_name or infer_dataset_name(dataset_root)
    dataset = load_dataset(dataset_root)
    maps = build_index_maps(dataset)
    full_interaction = build_interaction_matrix(dataset.associations, maps['microbe_to_idx'], maps['drug_to_idx'])
    all_pairs, all_labels = sample_balanced_dataset(full_interaction, seed=args.seed)
    fold_iterator = [
        (fold_id, train_idx, test_idx)
        for fold_id, (train_idx, test_idx) in enumerate(
            balanced_kfold_splits(len(all_pairs), args.n_splits, args.seed), start=1
        )
    ]
    split_metadata = {
        'strategy': 'balanced_kfold',
        'seed': args.seed,
        'n_splits': args.n_splits,
    }

    raw_data_root = Path(args.raw_data_root) if args.raw_data_root else infer_raw_data_root(dataset_name)
    microbe_similarity = np.loadtxt(raw_data_root / 'microbe_similarity.txt').astype(np.float32)
    drug_similarity = np.loadtxt(raw_data_root / 'drug_similarity.txt').astype(np.float32)
    microbe_feature = np.loadtxt(raw_data_root / 'microbe_features.txt').astype(np.float32)
    drug_feature = np.loadtxt(raw_data_root / 'drug_features.txt').astype(np.float32)
    microbe_similarity = recalibrate_similarity(
        microbe_similarity,
        microbe_feature,
        args.similarity_recalibration_strength,
    )
    drug_similarity = recalibrate_similarity(
        drug_similarity,
        drug_feature,
        args.similarity_recalibration_strength,
    )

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
    fold_predictions = []
    for fold_id, train_idx, test_idx in fold_iterator:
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
            if args.negative_sampler == 'distribution_balanced':
                train_neg_pairs, negative_info = sample_distribution_balanced_negatives(
                    full_interaction=full_interaction,
                    train_interaction=train_interaction,
                    exclude_pairs=test_negative_pairs,
                    count=len(train_pos_pairs),
                    seed=args.seed + fold_id,
                    candidate_multiplier=args.candidate_multiplier,
                    microbe_neighbor_idx=microbe_neighbor_idx,
                    microbe_neighbor_score=microbe_neighbor_score,
                    drug_neighbor_idx=drug_neighbor_idx,
                    drug_neighbor_score=drug_neighbor_score,
                    genus_prior=genus_prior,
                    random_ratio=args.distribution_random_ratio,
                    matched_ratio=args.distribution_matched_ratio,
                )
            else:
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
            low_rank_prior_weight=args.low_rank_prior_weight,
            profile_consistency_weight=args.profile_consistency_weight,
            profile_consistency_topk=args.profile_consistency_topk,
            profile_consistency_temperature=args.profile_consistency_temperature,
            hierarchy_consistency_weight=args.hierarchy_consistency_weight,
            hierarchy_low_degree_quantile=args.hierarchy_low_degree_quantile,
            degree_bias_weight=args.degree_bias_weight,
            attribute_consistency_weight=args.attribute_consistency_weight,
            attribute_mask_rate=args.attribute_mask_rate,
            evidence_perturb_consistency_weight=args.evidence_perturb_consistency_weight,
            evidence_perturb_rate=args.evidence_perturb_rate,
            evidence_perturb_target=args.evidence_perturb_target,
            branch_reliability_weight=args.branch_reliability_weight,
            branch_reliability_residual=args.branch_reliability_residual,
            scenario_fusion_weight=args.scenario_fusion_weight,
            adaptive_low_rank_scale=args.adaptive_low_rank_scale,
            residual_fusion_temperature_prior=args.residual_fusion_temperature_prior,
            residual_fusion_temperature_match=args.residual_fusion_temperature_match,
            topk_evidence_pool_k=args.topk_evidence_pool_k,
            reliability_pool_strength=args.reliability_pool_strength,
            dual_axis_residual_scale=args.dual_axis_residual_scale,
            candidate_attention_residual_scale=args.candidate_attention_residual_scale,
            row_column_coattention_residual_scale=args.row_column_coattention_residual_scale,
            evidence_token_attention_residual_scale=args.evidence_token_attention_residual_scale,
            use_microbe_evidence=not args.disable_microbe_evidence,
            use_drug_evidence=not args.disable_drug_evidence,
            use_genus_prior=not args.disable_genus_prior,
            use_bipartite_matching=not args.disable_bipartite_matching,
            use_dual_axis_evidence_encoder=args.enable_dual_axis_evidence_encoder,
            use_dual_axis_residual_encoder=args.enable_dual_axis_residual_encoder,
            use_candidate_guided_evidence_attention=args.enable_candidate_guided_evidence_attention,
            use_candidate_attention_residual=args.enable_candidate_attention_residual,
            use_row_column_coattention=args.enable_row_column_coattention,
            use_row_column_coattention_residual=args.enable_row_column_coattention_residual,
            use_evidence_token_attention=args.enable_evidence_token_attention,
            use_evidence_token_attention_residual=args.enable_evidence_token_attention_residual,
            use_support_conflict_channels=args.enable_support_conflict_channels,
            use_sparse_selection=args.enable_sparse_selection,
            use_uncertainty_calibration=args.enable_uncertainty_calibration,
            use_calibrated_branch_fusion=args.enable_calibrated_branch_fusion,
            use_scenario_three_source_fusion=args.enable_scenario_three_source_fusion,
            use_temperature_residual_fusion=args.enable_temperature_residual_fusion,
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
            low_rank_prior=build_low_rank_prior(train_interaction, args.low_rank_prior_rank),
            train_weights=train_weights,
        )
        scores = model.predict_pairs(
            microbe_similarity=microbe_similarity,
            microbe_attribute=microbe_feature,
            drug_similarity=drug_similarity,
            drug_attribute=drug_feature,
            pairs=test_pairs,
            device=args.device,
        )
        metrics = compute_metrics(test_labels, scores)
        metrics['fold'] = fold_id
        fold_metrics.append(metrics)
        if args.save_fold_predictions:
            fold_predictions.append({
                'fold': int(fold_id),
                'labels': test_labels.astype(int).tolist(),
                'scores': np.asarray(scores, dtype=float).tolist(),
            })
        fold_info.append({
            'fold': fold_id,
            'train_size': int(len(train_pairs)),
            'positive_train_size': int(np.sum(train_labels > 0.5)),
            'negative_train_size': int(np.sum(train_labels < 0.5)),
            **curriculum_info,
        })
        print(f"fold {fold_id}: auc={metrics['auc']:.4f}, aupr={metrics['aupr']:.4f}, f1={metrics['f1']:.4f}, mcc={metrics['mcc']:.4f}")

    result = {
        'dataset': dataset_name,
        'model': 'local_bipartite_match',
        'protocol': f'balanced_fixed_side_info_{args.n_splits}fold',
        'split_metadata': split_metadata,
        'config': {**vars(args), 'dataset_root': str(dataset_root), 'raw_data_root': str(raw_data_root)},
        'folds': fold_metrics,
        'fold_info': fold_info,
        'summary': summarize_metrics(fold_metrics),
    }
    if args.save_fold_predictions:
        result['fold_predictions'] = fold_predictions

    out_dir = ROOT / 'results' / 'tables'
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix_parts = []
    if args.disable_microbe_evidence:
        suffix_parts.append('w_o_microbe_evidence')
    if args.disable_drug_evidence:
        suffix_parts.append('w_o_drug_evidence')
    if args.disable_genus_prior:
        suffix_parts.append('w_o_genus_prior')
    if args.disable_bipartite_matching:
        suffix_parts.append('w_o_bipartite_matching')
    if args.enable_dual_axis_evidence_encoder:
        suffix_parts.append('dual_axis_evidence')
    if args.enable_dual_axis_residual_encoder:
        suffix_parts.append('dual_axis_residual')
    if args.enable_candidate_guided_evidence_attention:
        suffix_parts.append('candidate_attention')
    if args.enable_candidate_attention_residual:
        suffix_parts.append('candidate_attention_residual')
    if args.enable_row_column_coattention:
        suffix_parts.append('row_column_coattention')
    if args.enable_row_column_coattention_residual:
        suffix_parts.append('row_column_coattention_residual')
    if args.enable_evidence_token_attention:
        suffix_parts.append('evidence_token_attention')
    if args.enable_evidence_token_attention_residual:
        suffix_parts.append('evidence_token_attention_residual')
    if args.enable_support_conflict_channels:
        suffix_parts.append('support_conflict_channels')
    if args.evidence_perturb_consistency_weight > 0.0:
        suffix_parts.append('evidence_perturb_consistency')
        if args.evidence_perturb_target != 'match':
            suffix_parts.append(f'evptarget_{args.evidence_perturb_target}')
    if args.enable_sparse_selection:
        suffix_parts.append('sparse_selection')
    if args.enable_uncertainty_calibration:
        suffix_parts.append('uncertainty_calibration')
    if args.enable_calibrated_branch_fusion:
        suffix_parts.append('calibrated_branch_fusion')
    if args.enable_scenario_three_source_fusion:
        suffix_parts.append('scenario_three_source_fusion')
    if args.enable_temperature_residual_fusion:
        suffix_parts.append('temperature_residual_fusion')
    if args.topk_evidence_pool_k > 0:
        suffix_parts.append('topk_evidence_pool')
    if args.reliability_pool_strength > 0:
        suffix_parts.append('reliability_pool')
    if args.adaptive_low_rank_scale > 0:
        suffix_parts.append('adaptive_low_rank')
    if args.enable_prior_bias_correction:
        suffix_parts.append('prior_bias_correction')
    if args.enable_drug_confusion_suppression:
        suffix_parts.append('drug_confusion_suppression')
    if args.similarity_recalibration_strength > 0:
        suffix_parts.append('similarity_recalibration')
    if args.low_rank_prior_weight > 0 and args.low_rank_prior_rank > 0:
        suffix_parts.append('low_rank_prior')
    if args.profile_consistency_weight > 0 and args.profile_consistency_topk > 0:
        suffix_parts.append('profile_consistency')
    if args.hierarchy_consistency_weight > 0:
        suffix_parts.append('hierarchy_consistency')
    if args.degree_bias_weight > 0:
        suffix_parts.append('degree_bias')
    if args.attribute_consistency_weight > 0 and args.attribute_mask_rate > 0:
        suffix_parts.append('attribute_consistency')
    if args.confusion_mining_weight > 0:
        suffix_parts.append('confusion_mining')
    if args.disable_conflict_curriculum:
        suffix_parts.append('w_o_conflict_curriculum')
    if args.negative_sampler == 'distribution_balanced' and not args.disable_conflict_curriculum:
        suffix_parts.append('distribution_balanced_negative')
    suffix = '_' + '_'.join(suffix_parts) if suffix_parts else ''
    dataset_suffix = f'_{args.dataset_tag}' if args.dataset_tag else ''
    tag_suffix = f'_{args.tag}' if args.tag else ''
    out_path = out_dir / f'local_bipartite_match{dataset_suffix}{suffix}{tag_suffix}_{args.n_splits}fold.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(result['summary'], ensure_ascii=False, indent=2))
    print(f'Results saved to: {out_path}')


if __name__ == '__main__':
    main()
