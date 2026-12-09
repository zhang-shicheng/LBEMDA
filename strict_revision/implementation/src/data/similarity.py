from typing import Tuple

import numpy as np


def build_interaction_matrix(associations, microbe_to_idx: dict, drug_to_idx: dict) -> np.ndarray:
    matrix = np.zeros((len(microbe_to_idx), len(drug_to_idx)), dtype=np.float32)
    for row in associations:
        matrix[microbe_to_idx[row['microbe_id']], drug_to_idx[row['drug_id']]] = float(row.get('label', 1))
    return matrix


def gip_similarity(matrix: np.ndarray, axis: int) -> np.ndarray:
    profiles = matrix if axis == 0 else matrix.T
    squared_norm = np.sum(profiles * profiles) / max(len(profiles), 1)
    gamma = 1.0 / max(squared_norm, 1e-8)
    sim = np.zeros((profiles.shape[0], profiles.shape[0]), dtype=np.float32)
    for i in range(profiles.shape[0]):
        diff = profiles[i] - profiles
        sim[i] = np.exp(-gamma * np.sum(diff * diff, axis=1))
    return sim


def build_gip_similarities(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    microbe_sim = gip_similarity(matrix, axis=0)
    drug_sim = gip_similarity(matrix, axis=1)
    return microbe_sim, drug_sim
