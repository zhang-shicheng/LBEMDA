from typing import Dict, Optional, Tuple

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def normalize_scores(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return values
    min_value = float(values.min())
    max_value = float(values.max())
    if max_value - min_value < 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return (values - min_value) / (max_value - min_value)


def score_local_evidence_pairs(
    candidate_pairs: np.ndarray,
    train_interaction: np.ndarray,
    microbe_neighbor_idx: np.ndarray,
    microbe_neighbor_score: np.ndarray,
    drug_neighbor_idx: np.ndarray,
    drug_neighbor_score: np.ndarray,
    genus_prior: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    candidate_pairs = np.asarray(candidate_pairs, dtype=np.int64)
    support = np.zeros(len(candidate_pairs), dtype=np.float32)
    balance = np.zeros(len(candidate_pairs), dtype=np.float32)
    availability_any = np.zeros(len(candidate_pairs), dtype=np.float32)
    availability_mean = np.zeros(len(candidate_pairs), dtype=np.float32)
    microbe_strength = np.zeros(len(candidate_pairs), dtype=np.float32)
    drug_strength = np.zeros(len(candidate_pairs), dtype=np.float32)
    drug_confusion = np.zeros(len(candidate_pairs), dtype=np.float32)

    for idx, (microbe_idx, drug_idx) in enumerate(candidate_pairs):
        drug_neighbors = drug_neighbor_idx[drug_idx]
        drug_scores = drug_neighbor_score[drug_idx]
        drug_mask = train_interaction[microbe_idx, drug_neighbors] > 0
        if np.any(drug_mask):
            drug_strength[idx] = float(drug_scores[drug_mask].mean())
            drug_availability = 1.0
        else:
            drug_availability = 0.0
        unsupported_scores = drug_scores[~drug_mask]
        if unsupported_scores.size > 0:
            top_n = min(3, unsupported_scores.size)
            drug_confusion[idx] = float(np.sort(unsupported_scores)[-top_n:].mean())

        microbe_neighbors = microbe_neighbor_idx[microbe_idx]
        microbe_scores = microbe_neighbor_score[microbe_idx]
        if genus_prior is not None:
            microbe_scores = microbe_scores * (1.0 + 0.25 * genus_prior[microbe_idx, microbe_neighbors])
        microbe_mask = train_interaction[microbe_neighbors, drug_idx] > 0
        if np.any(microbe_mask):
            microbe_strength[idx] = float(microbe_scores[microbe_mask].mean())
            microbe_availability = 1.0
        else:
            microbe_availability = 0.0

        support[idx] = 0.5 * (microbe_strength[idx] + drug_strength[idx])
        balance[idx] = 1.0 - abs(microbe_strength[idx] - drug_strength[idx])
        availability_any[idx] = max(microbe_availability, drug_availability)
        availability_mean[idx] = 0.5 * (microbe_availability + drug_availability)

    return {
        'support': support,
        'balance': balance,
        'availability_any': availability_any,
        'availability_mean': availability_mean,
        'microbe_strength': microbe_strength,
        'drug_strength': drug_strength,
        'drug_confusion': drug_confusion,
    }


def sample_conflict_negatives(
    full_interaction: np.ndarray,
    train_interaction: np.ndarray,
    exclude_pairs: np.ndarray,
    count: int,
    seed: int,
    hard_negative_ratio: float,
    candidate_multiplier: int,
    microbe_neighbor_idx: np.ndarray,
    microbe_neighbor_score: np.ndarray,
    drug_neighbor_idx: np.ndarray,
    drug_neighbor_score: np.ndarray,
    genus_prior: Optional[np.ndarray] = None,
    confusion_mining_weight: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    negative_pairs = np.argwhere(full_interaction == 0).astype(np.int64)
    if exclude_pairs is not None and len(exclude_pairs) > 0:
        num_drugs = full_interaction.shape[1]
        negative_ids = negative_pairs[:, 0] * num_drugs + negative_pairs[:, 1]
        exclude_ids = exclude_pairs[:, 0] * num_drugs + exclude_pairs[:, 1]
        keep_mask = ~np.isin(negative_ids, exclude_ids)
        negative_pairs = negative_pairs[keep_mask]

    if len(negative_pairs) < count:
        raise ValueError('Not enough negative pairs left after exclusion.')

    if hard_negative_ratio <= 0.0:
        choice = rng.choice(len(negative_pairs), size=count, replace=False)
        sampled = negative_pairs[choice].astype(np.int64)
        return sampled, {
            'hard_ratio_realized': 0.0,
            'candidate_size': float(count),
            'hardness_mean': 0.0,
            'sample_support_mean': 0.0,
            'sample_availability_mean': 0.0,
            'sample_drug_confusion_mean': 0.0,
        }

    candidate_size = min(len(negative_pairs), max(count * candidate_multiplier, count))
    candidate_idx = rng.choice(len(negative_pairs), size=candidate_size, replace=False)
    candidate_pairs = negative_pairs[candidate_idx].astype(np.int64)
    stats = score_local_evidence_pairs(
        candidate_pairs=candidate_pairs,
        train_interaction=train_interaction,
        microbe_neighbor_idx=microbe_neighbor_idx,
        microbe_neighbor_score=microbe_neighbor_score,
        drug_neighbor_idx=drug_neighbor_idx,
        drug_neighbor_score=drug_neighbor_score,
        genus_prior=genus_prior,
    )
    support_norm = normalize_scores(stats['support'])
    drug_confusion_norm = normalize_scores(stats['drug_confusion'])
    base_hardness = 0.60 * support_norm + 0.20 * stats['balance'] + 0.20 * stats['availability_any']
    confusion_hardness = 0.50 * support_norm + 0.50 * drug_confusion_norm
    mixing = float(np.clip(confusion_mining_weight, 0.0, 1.0))
    hardness = (1.0 - mixing) * base_hardness + mixing * confusion_hardness
    rank = np.argsort(hardness)[::-1]
    hard_count = min(count, max(1, int(round(count * hard_negative_ratio))))
    hard_pairs = candidate_pairs[rank[:hard_count]]

    remaining_need = count - len(hard_pairs)
    if remaining_need > 0:
        candidate_ids = candidate_pairs[:, 0] * full_interaction.shape[1] + candidate_pairs[:, 1]
        hard_ids = hard_pairs[:, 0] * full_interaction.shape[1] + hard_pairs[:, 1]
        remaining_mask = ~np.isin(candidate_ids, hard_ids)
        remaining_pool = candidate_pairs[remaining_mask]
        if len(remaining_pool) >= remaining_need:
            fill_idx = rng.choice(len(remaining_pool), size=remaining_need, replace=False)
            fill_pairs = remaining_pool[fill_idx]
        else:
            used_ids = hard_ids
            negative_ids = negative_pairs[:, 0] * full_interaction.shape[1] + negative_pairs[:, 1]
            global_remaining = negative_pairs[~np.isin(negative_ids, used_ids)]
            fill_idx = rng.choice(len(global_remaining), size=remaining_need, replace=False)
            fill_pairs = global_remaining[fill_idx]
        sampled = np.vstack([hard_pairs, fill_pairs]).astype(np.int64)
    else:
        sampled = hard_pairs[:count].astype(np.int64)

    sample_stats = score_local_evidence_pairs(
        candidate_pairs=sampled,
        train_interaction=train_interaction,
        microbe_neighbor_idx=microbe_neighbor_idx,
        microbe_neighbor_score=microbe_neighbor_score,
        drug_neighbor_idx=drug_neighbor_idx,
        drug_neighbor_score=drug_neighbor_score,
        genus_prior=genus_prior,
    )
    return sampled, {
        'hard_ratio_realized': float(len(hard_pairs) / max(len(sampled), 1)),
        'candidate_size': float(candidate_size),
        'hardness_mean': float(hardness.mean()) if len(hardness) > 0 else 0.0,
        'sample_support_mean': float(sample_stats['support'].mean()) if len(sample_stats['support']) > 0 else 0.0,
        'sample_availability_mean': float(sample_stats['availability_any'].mean()) if len(sample_stats['availability_any']) > 0 else 0.0,
        'sample_drug_confusion_mean': float(sample_stats['drug_confusion'].mean()) if len(sample_stats['drug_confusion']) > 0 else 0.0,
    }


def sample_distribution_balanced_negatives(
    full_interaction: np.ndarray,
    train_interaction: np.ndarray,
    exclude_pairs: np.ndarray,
    count: int,
    seed: int,
    candidate_multiplier: int,
    microbe_neighbor_idx: np.ndarray,
    microbe_neighbor_score: np.ndarray,
    drug_neighbor_idx: np.ndarray,
    drug_neighbor_score: np.ndarray,
    genus_prior: Optional[np.ndarray] = None,
    random_ratio: float = 0.35,
    matched_ratio: float = 0.40,
) -> Tuple[np.ndarray, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    negative_pairs = np.argwhere(full_interaction == 0).astype(np.int64)
    if exclude_pairs is not None and len(exclude_pairs) > 0:
        num_drugs = full_interaction.shape[1]
        negative_ids = negative_pairs[:, 0] * num_drugs + negative_pairs[:, 1]
        exclude_ids = exclude_pairs[:, 0] * num_drugs + exclude_pairs[:, 1]
        negative_pairs = negative_pairs[~np.isin(negative_ids, exclude_ids)]
    if len(negative_pairs) < count:
        raise ValueError('Not enough negative pairs left after exclusion.')

    positive_pairs = np.argwhere(train_interaction > 0).astype(np.int64)
    if len(positive_pairs) == 0:
        choice = rng.choice(len(negative_pairs), size=count, replace=False)
        return negative_pairs[choice], {
            'negative_sampler': 'distribution_balanced',
            'candidate_size': float(count),
            'random_ratio_realized': 1.0,
            'matched_ratio_realized': 0.0,
            'hard_ratio_realized': 0.0,
        }

    candidate_size = min(len(negative_pairs), max(count * candidate_multiplier, count))
    candidate_idx = rng.choice(len(negative_pairs), size=candidate_size, replace=False)
    candidate_pairs = negative_pairs[candidate_idx].astype(np.int64)

    microbe_degree = train_interaction.sum(axis=1).astype(np.float32)
    drug_degree = train_interaction.sum(axis=0).astype(np.float32)
    max_microbe_degree = max(float(microbe_degree.max()), 1.0)
    max_drug_degree = max(float(drug_degree.max()), 1.0)

    def pair_degree_feature(pairs: np.ndarray) -> np.ndarray:
        microbe_score = microbe_degree[pairs[:, 0]] / max_microbe_degree
        drug_score = drug_degree[pairs[:, 1]] / max_drug_degree
        return 0.5 * (microbe_score + drug_score)

    positive_degree = pair_degree_feature(positive_pairs)
    target_degree_mean = float(positive_degree.mean())
    target_degree_std = float(positive_degree.std() + 1e-6)
    candidate_degree = pair_degree_feature(candidate_pairs)
    degree_distance = np.abs(candidate_degree - target_degree_mean) / target_degree_std
    degree_match_score = np.exp(-degree_distance).astype(np.float32)

    stats = score_local_evidence_pairs(
        candidate_pairs=candidate_pairs,
        train_interaction=train_interaction,
        microbe_neighbor_idx=microbe_neighbor_idx,
        microbe_neighbor_score=microbe_neighbor_score,
        drug_neighbor_idx=drug_neighbor_idx,
        drug_neighbor_score=drug_neighbor_score,
        genus_prior=genus_prior,
    )
    support_norm = normalize_scores(stats['support'])
    density_score = normalize_scores(candidate_degree)
    hard_score = 0.45 * degree_match_score + 0.35 * support_norm + 0.20 * density_score

    random_count = min(count, max(0, int(round(count * random_ratio))))
    matched_count = min(count - random_count, max(0, int(round(count * matched_ratio))))
    hard_count = count - random_count - matched_count

    sampled_chunks = []
    selected_ids = np.array([], dtype=np.int64)
    num_drugs = full_interaction.shape[1]
    candidate_ids = candidate_pairs[:, 0] * num_drugs + candidate_pairs[:, 1]

    if random_count > 0:
        random_idx = rng.choice(len(candidate_pairs), size=random_count, replace=False)
        random_pairs = candidate_pairs[random_idx]
        sampled_chunks.append(random_pairs)
        selected_ids = np.concatenate([selected_ids, random_pairs[:, 0] * num_drugs + random_pairs[:, 1]])

    remaining_mask = ~np.isin(candidate_ids, selected_ids)
    remaining_pairs = candidate_pairs[remaining_mask]
    remaining_degree_score = degree_match_score[remaining_mask]
    if matched_count > 0 and len(remaining_pairs) > 0:
        order = np.argsort(remaining_degree_score)[::-1]
        take = min(matched_count, len(order))
        matched_pairs = remaining_pairs[order[:take]]
        sampled_chunks.append(matched_pairs)
        selected_ids = np.concatenate([selected_ids, matched_pairs[:, 0] * num_drugs + matched_pairs[:, 1]])

    remaining_mask = ~np.isin(candidate_ids, selected_ids)
    remaining_pairs = candidate_pairs[remaining_mask]
    remaining_hard_score = hard_score[remaining_mask]
    if hard_count > 0 and len(remaining_pairs) > 0:
        order = np.argsort(remaining_hard_score)[::-1]
        take = min(hard_count, len(order))
        hard_pairs = remaining_pairs[order[:take]]
        sampled_chunks.append(hard_pairs)
        selected_ids = np.concatenate([selected_ids, hard_pairs[:, 0] * num_drugs + hard_pairs[:, 1]])

    sampled = np.vstack(sampled_chunks).astype(np.int64) if sampled_chunks else np.empty((0, 2), dtype=np.int64)
    if len(sampled) < count:
        used_ids = sampled[:, 0] * num_drugs + sampled[:, 1] if len(sampled) > 0 else np.array([], dtype=np.int64)
        negative_ids = negative_pairs[:, 0] * num_drugs + negative_pairs[:, 1]
        fill_pool = negative_pairs[~np.isin(negative_ids, used_ids)]
        fill_idx = rng.choice(len(fill_pool), size=count - len(sampled), replace=False)
        sampled = np.vstack([sampled, fill_pool[fill_idx]]).astype(np.int64)
    if len(sampled) > count:
        sampled = sampled[:count].astype(np.int64)

    sample_stats = score_local_evidence_pairs(
        candidate_pairs=sampled,
        train_interaction=train_interaction,
        microbe_neighbor_idx=microbe_neighbor_idx,
        microbe_neighbor_score=microbe_neighbor_score,
        drug_neighbor_idx=drug_neighbor_idx,
        drug_neighbor_score=drug_neighbor_score,
        genus_prior=genus_prior,
    )
    return sampled, {
        'negative_sampler': 'distribution_balanced',
        'candidate_size': float(candidate_size),
        'target_positive_degree_mean': target_degree_mean,
        'sample_degree_mean': float(pair_degree_feature(sampled).mean()) if len(sampled) > 0 else 0.0,
        'sample_support_mean': float(sample_stats['support'].mean()) if len(sample_stats['support']) > 0 else 0.0,
        'sample_availability_mean': float(sample_stats['availability_any'].mean()) if len(sample_stats['availability_any']) > 0 else 0.0,
        'random_ratio_realized': float(random_count / max(count, 1)),
        'matched_ratio_realized': float(matched_count / max(count, 1)),
        'hard_ratio_realized': float(hard_count / max(count, 1)),
    }


def build_conflict_weights(
    train_pairs: np.ndarray,
    train_labels: np.ndarray,
    train_interaction: np.ndarray,
    microbe_neighbor_idx: np.ndarray,
    microbe_neighbor_score: np.ndarray,
    drug_neighbor_idx: np.ndarray,
    drug_neighbor_score: np.ndarray,
    genus_prior: Optional[np.ndarray],
    positive_evidence_weight: float,
    hard_negative_weight: float,
    sharpness: float,
    confusion_mining_weight: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    train_pairs = np.asarray(train_pairs, dtype=np.int64)
    train_labels = np.asarray(train_labels, dtype=np.float32)
    stats = score_local_evidence_pairs(
        candidate_pairs=train_pairs,
        train_interaction=train_interaction,
        microbe_neighbor_idx=microbe_neighbor_idx,
        microbe_neighbor_score=microbe_neighbor_score,
        drug_neighbor_idx=drug_neighbor_idx,
        drug_neighbor_score=drug_neighbor_score,
        genus_prior=genus_prior,
    )
    support_norm = normalize_scores(stats['support'])
    drug_confusion_norm = normalize_scores(stats['drug_confusion'])
    positive_score = 0.70 * support_norm + 0.30 * stats['availability_any']
    base_negative_score = 0.55 * support_norm + 0.25 * stats['balance'] + 0.20 * stats['availability_any']
    confusion_negative_score = 0.50 * support_norm + 0.50 * drug_confusion_norm
    mixing = float(np.clip(confusion_mining_weight, 0.0, 1.0))
    negative_score = (1.0 - mixing) * base_negative_score + mixing * confusion_negative_score

    positive_weight = 1.0 + positive_evidence_weight * stats['availability_any'] * _sigmoid(sharpness * (positive_score - 0.45))
    negative_weight = 1.0 + hard_negative_weight * stats['availability_any'] * _sigmoid(sharpness * (negative_score - 0.50))
    weights = np.where(train_labels > 0.5, positive_weight, negative_weight).astype(np.float32)
    weights = np.clip(weights, 1.0, 1.0 + positive_evidence_weight + hard_negative_weight).astype(np.float32)

    positive_mask = train_labels > 0.5
    negative_mask = ~positive_mask
    return weights, {
        'train_support_mean': float(stats['support'].mean()) if len(stats['support']) > 0 else 0.0,
        'train_availability_mean': float(stats['availability_any'].mean()) if len(stats['availability_any']) > 0 else 0.0,
        'positive_weight_mean': float(weights[positive_mask].mean()) if np.any(positive_mask) else 0.0,
        'negative_weight_mean': float(weights[negative_mask].mean()) if np.any(negative_mask) else 0.0,
        'drug_confusion_mean': float(stats['drug_confusion'].mean()) if len(stats['drug_confusion']) > 0 else 0.0,
        'weight_max': float(weights.max()) if len(weights) > 0 else 0.0,
    }
