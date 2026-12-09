import re
import numpy as np
from src.data.dataset import build_index_maps, load_dataset
from src.data.similarity import build_interaction_matrix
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