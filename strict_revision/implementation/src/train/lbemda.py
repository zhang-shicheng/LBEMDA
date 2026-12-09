from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Identity(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


@dataclass
class LocalBipartiteMatchConfig:
    hidden_dim: int = 64
    prior_hidden_dim: int = 48
    match_map_channels: int = 16
    match_conv_dim: int = 32
    match_hidden_dim: int = 160
    epochs: int = 220
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    dropout: float = 0.08
    val_ratio: float = 0.1
    patience: int = 25
    batch_size: int = 512
    seed: int = 42
    device: str = 'cpu'
    use_layernorm: bool = True
    view_dropout: float = 0.05
    evidence_temperature: float = 0.45
    prior_aux_weight: float = 0.02
    match_aux_weight: float = 0.10
    support_margin_weight: float = 0.05
    support_margin: float = 0.05
    gate_teacher_weight: float = 0.06
    match_preference_weight: float = 0.08
    match_positive_margin: float = 0.08
    evidence_rich_aux_scale: float = 1.25
    decorrelation_weight: float = 0.01
    prior_branch_dropout: float = 0.10
    match_gate_floor: float = 0.35
    selector_keep_ratio: float = 0.35
    selector_temperature: float = 0.70
    selector_floor: float = 0.60
    sparse_selection_weight: float = 0.01
    uncertainty_weight: float = 0.03
    uncertainty_scale: float = 0.35
    prior_bias_weight: float = 0.02
    prior_bias_scale: float = 0.20
    drug_confusion_weight: float = 0.03
    drug_confusion_floor: float = 0.55
    drug_confusion_margin: float = 0.08
    low_rank_prior_weight: float = 0.0
    profile_consistency_weight: float = 0.0
    profile_consistency_topk: int = 0
    profile_consistency_temperature: float = 0.70
    hierarchy_consistency_weight: float = 0.0
    hierarchy_low_degree_quantile: float = 0.25
    degree_bias_weight: float = 0.0
    attribute_consistency_weight: float = 0.0
    attribute_mask_rate: float = 0.0
    evidence_perturb_consistency_weight: float = 0.0
    evidence_perturb_rate: float = 0.10
    evidence_perturb_target: str = 'match'
    branch_reliability_weight: float = 0.0
    branch_reliability_residual: float = 0.0
    scenario_fusion_weight: float = 0.0
    scenario_fusion_residual: float = 0.0
    adaptive_low_rank_scale: float = 0.0
    residual_fusion_temperature_prior: float = 1.0
    residual_fusion_temperature_match: float = 1.0
    topk_evidence_pool_k: int = 0
    reliability_pool_strength: float = 0.0
    use_dual_axis_evidence_encoder: bool = False
    use_dual_axis_residual_encoder: bool = False
    dual_axis_residual_scale: float = 0.30
    use_candidate_guided_evidence_attention: bool = False
    use_candidate_attention_residual: bool = False
    candidate_attention_residual_scale: float = 0.20
    use_row_column_coattention: bool = False
    use_row_column_coattention_residual: bool = False
    row_column_coattention_residual_scale: float = 0.20
    use_evidence_token_attention: bool = False
    use_evidence_token_attention_residual: bool = False
    evidence_token_attention_residual_scale: float = 0.20
    use_support_conflict_channels: bool = False
    use_microbe_evidence: bool = True
    use_drug_evidence: bool = True
    use_genus_prior: bool = True
    use_bipartite_matching: bool = True
    use_sparse_selection: bool = False
    use_uncertainty_calibration: bool = False
    use_calibrated_branch_fusion: bool = False
    use_scenario_three_source_fusion: bool = False
    use_temperature_residual_fusion: bool = False
    use_prior_bias_correction: bool = False
    use_drug_confusion_suppression: bool = False
    use_early_stopping: bool = True


class LocalBipartiteMatchTower(nn.Module):
    def __init__(
        self,
        microbe_similarity_dim: int,
        microbe_attribute_dim: int,
        drug_similarity_dim: int,
        drug_attribute_dim: int,
        hidden_dim: int,
        prior_hidden_dim: int,
        match_map_channels: int,
        match_conv_dim: int,
        match_hidden_dim: int,
        dropout: float,
        use_layernorm: bool,
        view_dropout: float,
        evidence_temperature: float,
        prior_branch_dropout: float,
        match_gate_floor: float,
        selector_keep_ratio: float,
        selector_temperature: float,
        selector_floor: float,
        uncertainty_scale: float,
        prior_bias_scale: float,
        drug_confusion_floor: float,
        low_rank_prior_weight: float,
        adaptive_low_rank_scale: float,
        branch_reliability_residual: float,
        residual_fusion_temperature_prior: float,
        residual_fusion_temperature_match: float,
        topk_evidence_pool_k: int,
        reliability_pool_strength: float,
        use_dual_axis_evidence_encoder: bool,
        use_dual_axis_residual_encoder: bool,
        dual_axis_residual_scale: float,
        use_candidate_guided_evidence_attention: bool,
        use_candidate_attention_residual: bool,
        candidate_attention_residual_scale: float,
        use_row_column_coattention: bool,
        use_row_column_coattention_residual: bool,
        row_column_coattention_residual_scale: float,
        use_evidence_token_attention: bool,
        use_evidence_token_attention_residual: bool,
        evidence_token_attention_residual_scale: float,
        use_support_conflict_channels: bool,
        use_microbe_evidence: bool,
        use_drug_evidence: bool,
        use_genus_prior: bool,
        use_bipartite_matching: bool,
        use_sparse_selection: bool,
        use_uncertainty_calibration: bool,
        use_calibrated_branch_fusion: bool,
        use_scenario_three_source_fusion: bool,
        use_temperature_residual_fusion: bool,
        use_prior_bias_correction: bool,
        use_drug_confusion_suppression: bool,
        train_interaction: np.ndarray,
        microbe_neighbor_idx: np.ndarray,
        microbe_neighbor_score: np.ndarray,
        drug_neighbor_idx: np.ndarray,
        drug_neighbor_score: np.ndarray,
        genus_prior: np.ndarray,
        low_rank_prior: Optional[np.ndarray],
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.match_map_channels = match_map_channels
        self.match_conv_dim = match_conv_dim
        self.view_dropout = view_dropout
        self.evidence_temperature = evidence_temperature
        self.prior_branch_dropout = prior_branch_dropout
        self.match_gate_floor = match_gate_floor
        self.selector_keep_ratio = selector_keep_ratio
        self.selector_temperature = selector_temperature
        self.selector_floor = selector_floor
        self.uncertainty_scale = uncertainty_scale
        self.prior_bias_scale = prior_bias_scale
        self.drug_confusion_floor = drug_confusion_floor
        self.low_rank_prior_weight = low_rank_prior_weight
        self.adaptive_low_rank_scale = adaptive_low_rank_scale
        self.branch_reliability_residual = branch_reliability_residual
        self.residual_fusion_temperature_prior = residual_fusion_temperature_prior
        self.residual_fusion_temperature_match = residual_fusion_temperature_match
        self.topk_evidence_pool_k = topk_evidence_pool_k
        self.reliability_pool_strength = reliability_pool_strength
        self.use_dual_axis_evidence_encoder = use_dual_axis_evidence_encoder
        self.use_dual_axis_residual_encoder = use_dual_axis_residual_encoder
        self.dual_axis_residual_scale = dual_axis_residual_scale
        self.use_candidate_guided_evidence_attention = use_candidate_guided_evidence_attention
        self.use_candidate_attention_residual = use_candidate_attention_residual
        self.candidate_attention_residual_scale = candidate_attention_residual_scale
        self.use_row_column_coattention = use_row_column_coattention
        self.use_row_column_coattention_residual = use_row_column_coattention_residual
        self.row_column_coattention_residual_scale = row_column_coattention_residual_scale
        self.use_evidence_token_attention = use_evidence_token_attention
        self.use_evidence_token_attention_residual = use_evidence_token_attention_residual
        self.evidence_token_attention_residual_scale = evidence_token_attention_residual_scale
        self.use_support_conflict_channels = use_support_conflict_channels
        self.use_microbe_evidence = use_microbe_evidence
        self.use_drug_evidence = use_drug_evidence
        self.use_genus_prior = use_genus_prior
        self.use_bipartite_matching = use_bipartite_matching
        self.use_sparse_selection = use_sparse_selection
        self.use_uncertainty_calibration = use_uncertainty_calibration
        self.use_calibrated_branch_fusion = use_calibrated_branch_fusion
        self.use_scenario_three_source_fusion = use_scenario_three_source_fusion
        self.use_temperature_residual_fusion = use_temperature_residual_fusion
        self.use_prior_bias_correction = use_prior_bias_correction
        self.use_drug_confusion_suppression = use_drug_confusion_suppression
        norm = lambda dim=hidden_dim: nn.LayerNorm(dim) if use_layernorm else Identity()
        self.microbe_similarity_encoder = nn.Sequential(
            nn.Linear(microbe_similarity_dim, hidden_dim),
            norm(),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.microbe_attribute_encoder = nn.Sequential(
            nn.Linear(microbe_attribute_dim, hidden_dim),
            norm(),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.drug_similarity_encoder = nn.Sequential(
            nn.Linear(drug_similarity_dim, hidden_dim),
            norm(),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.drug_attribute_encoder = nn.Sequential(
            nn.Linear(drug_attribute_dim, hidden_dim),
            norm(),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.microbe_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            norm(),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.drug_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            norm(),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.prior_head = nn.Sequential(
            nn.Linear(hidden_dim, prior_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prior_hidden_dim, 1),
        )
        evidence_scalar_channels = 11 if use_support_conflict_channels else 7
        evidence_input_channels = match_map_channels + evidence_scalar_channels
        self.microbe_map_proj = nn.Linear(hidden_dim, match_map_channels)
        self.drug_map_proj = nn.Linear(hidden_dim, match_map_channels)
        self.map_encoder = nn.Sequential(
            nn.Conv2d(evidence_input_channels, match_conv_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(match_conv_dim, match_conv_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.evidence_selector = nn.Sequential(
            nn.Conv2d(evidence_input_channels, max(8, match_conv_dim // 2), kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(max(8, match_conv_dim // 2), 1, kernel_size=1),
        )
        self.match_head = nn.Sequential(
            nn.Linear(match_conv_dim * 2 + hidden_dim * 3 + 6, match_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_hidden_dim, 1),
        )
        self.topk_match_head = nn.Sequential(
            nn.Linear(match_conv_dim * 3 + hidden_dim * 3 + 6, match_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_hidden_dim, 1),
        )
        self.reliability_pool_match_head = nn.Sequential(
            nn.Linear(match_conv_dim * 3 + hidden_dim * 3 + 6, match_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_hidden_dim, 1),
        )
        self.axis_microbe_encoder = nn.Sequential(
            nn.Linear(evidence_input_channels, match_conv_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_conv_dim, match_conv_dim),
            nn.ReLU(),
        )
        self.axis_drug_encoder = nn.Sequential(
            nn.Linear(evidence_input_channels, match_conv_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_conv_dim, match_conv_dim),
            nn.ReLU(),
        )
        self.axis_cross_encoder = nn.Sequential(
            nn.Conv2d(evidence_input_channels, match_conv_dim, kernel_size=1),
            nn.ReLU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(match_conv_dim, match_conv_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.dual_axis_match_head = nn.Sequential(
            nn.Linear(match_conv_dim * 6 + hidden_dim * 3 + 6, match_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_hidden_dim, 1),
        )
        self.dual_axis_residual_head = nn.Sequential(
            nn.Linear(match_conv_dim * 6 + hidden_dim * 3 + 6, match_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_hidden_dim, 1),
        )
        self.candidate_attention_query = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 3, match_conv_dim),
            nn.Tanh(),
        )
        self.candidate_row_encoder = nn.Sequential(
            nn.Linear(evidence_input_channels, match_conv_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_conv_dim, match_conv_dim),
            nn.ReLU(),
        )
        self.candidate_drug_encoder = nn.Sequential(
            nn.Linear(evidence_input_channels, match_conv_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_conv_dim, match_conv_dim),
            nn.ReLU(),
        )
        self.candidate_cell_encoder = nn.Sequential(
            nn.Linear(evidence_input_channels, match_conv_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_conv_dim, match_conv_dim),
            nn.ReLU(),
        )
        self.candidate_attention_match_head = nn.Sequential(
            nn.Linear(match_conv_dim * 6 + hidden_dim * 3 + 12, match_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_hidden_dim, 1),
        )
        self.row_column_coattention_match_head = nn.Sequential(
            nn.Linear(match_conv_dim * 5 + hidden_dim * 3 + 14, match_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_hidden_dim, 1),
        )
        token_input_dim = match_map_channels * 5 + evidence_scalar_channels
        self.evidence_token_encoder = nn.Sequential(
            nn.Linear(token_input_dim, match_conv_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_conv_dim, match_conv_dim),
            nn.ReLU(),
        )
        self.evidence_token_query = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 3, match_conv_dim),
            nn.Tanh(),
        )
        self.evidence_token_match_head = nn.Sequential(
            nn.Linear(match_conv_dim * 2 + hidden_dim * 3 + 10, match_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_hidden_dim, 1),
        )
        self.match_gate = nn.Sequential(
            nn.Linear(8, match_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.branch_reliability_gate = nn.Sequential(
            nn.Linear(14, match_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_hidden_dim, 2),
        )
        self.scenario_fusion_gate = nn.Sequential(
            nn.Linear(18, match_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(match_hidden_dim, 3),
        )
        self.low_rank_scale_gate = nn.Sequential(
            nn.Linear(14, max(16, match_hidden_dim // 4)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, match_hidden_dim // 4), 1),
            nn.Sigmoid(),
        )
        self.uncertainty_head = nn.Sequential(
            nn.Linear(10, max(16, match_hidden_dim // 4)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, match_hidden_dim // 4), 1),
            nn.Sigmoid(),
        )
        self.prior_bias_head = nn.Sequential(
            nn.Linear(7, max(16, match_hidden_dim // 4)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, match_hidden_dim // 4), 1),
            nn.Sigmoid(),
        )

        microbe_degree = np.asarray(train_interaction.sum(axis=1), dtype=np.float32)
        drug_degree = np.asarray(train_interaction.sum(axis=0), dtype=np.float32)
        microbe_degree_prior = np.log1p(microbe_degree) / max(float(np.log1p(max(1.0, microbe_degree.max()))), 1e-6)
        drug_degree_prior = np.log1p(drug_degree) / max(float(np.log1p(max(1.0, drug_degree.max()))), 1e-6)

        self.register_buffer('train_interaction', torch.tensor(train_interaction, dtype=torch.float32))
        self.register_buffer('microbe_degree_prior', torch.tensor(microbe_degree_prior, dtype=torch.float32))
        self.register_buffer('drug_degree_prior', torch.tensor(drug_degree_prior, dtype=torch.float32))
        self.register_buffer('microbe_neighbor_idx', torch.tensor(microbe_neighbor_idx, dtype=torch.long))
        self.register_buffer('microbe_neighbor_score', torch.tensor(microbe_neighbor_score, dtype=torch.float32))
        self.register_buffer('drug_neighbor_idx', torch.tensor(drug_neighbor_idx, dtype=torch.long))
        self.register_buffer('drug_neighbor_score', torch.tensor(drug_neighbor_score, dtype=torch.float32))
        self.register_buffer('genus_prior', torch.tensor(genus_prior, dtype=torch.float32))
        if low_rank_prior is None:
            low_rank_prior = np.zeros_like(train_interaction, dtype=np.float32)
        self.register_buffer('low_rank_prior', torch.tensor(low_rank_prior, dtype=torch.float32))

    def _branch_mask(self, x_a: torch.Tensor, x_b: torch.Tensor):
        keep_a = (torch.rand(x_a.shape[0], 1, device=x_a.device) > self.view_dropout).float()
        keep_b = (torch.rand(x_b.shape[0], 1, device=x_b.device) > self.view_dropout).float()
        both_zero = (keep_a + keep_b) == 0
        keep_a = torch.where(both_zero, torch.ones_like(keep_a), keep_a)
        return x_a * keep_a, x_b * keep_b

    def _apply_prior_branch_dropout(self, prior_logits: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.prior_branch_dropout <= 0.0:
            return prior_logits.unsqueeze(-1)
        keep = (torch.rand((prior_logits.shape[0], 1), device=prior_logits.device) > self.prior_branch_dropout).float()
        scale = keep + (1.0 - keep) * 0.25
        return prior_logits.unsqueeze(-1) * scale

    def _normalize_neighbor_weight(self, score: torch.Tensor) -> torch.Tensor:
        if score.shape[1] == 0:
            return torch.zeros_like(score)
        logits = score / max(self.evidence_temperature, 1e-6)
        return torch.softmax(logits, dim=-1)

    def _build_sparse_selector(
        self,
        evidence_tensor: torch.Tensor,
        relevance_map: torch.Tensor,
    ):
        batch_size = evidence_tensor.shape[0]
        height = evidence_tensor.shape[2]
        width = evidence_tensor.shape[3]
        selector_logits = self.evidence_selector(evidence_tensor).squeeze(1)
        selector_prob = torch.sigmoid(selector_logits / max(self.selector_temperature, 1e-6))
        flat_prob = selector_prob.view(batch_size, -1)
        keep_count = max(1, int(np.ceil(flat_prob.shape[1] * self.selector_keep_ratio)))
        if keep_count >= flat_prob.shape[1]:
            topk_mask = torch.ones_like(flat_prob)
        else:
            threshold = torch.topk(flat_prob, keep_count, dim=1).values[:, -1].unsqueeze(-1)
            topk_mask = (flat_prob >= threshold).float()
        topk_mask = topk_mask.view(batch_size, height, width)
        selector_focus = selector_prob * (0.5 + 0.5 * topk_mask)
        selector_weight = self.selector_floor + (1.0 - self.selector_floor) * selector_focus
        selector_weight = selector_weight / torch.clamp(selector_weight.mean(dim=(1, 2), keepdim=True), min=1e-6)
        selector_weight = torch.clamp(selector_weight, min=self.selector_floor, max=1.50)
        selector_density = selector_focus.mean(dim=(1, 2), keepdim=True)
        selector_support_focus = (
            (selector_focus * relevance_map).sum(dim=(1, 2), keepdim=True)
            / torch.clamp(relevance_map.sum(dim=(1, 2), keepdim=True), min=1e-8)
        )
        return selector_weight, selector_density, selector_support_focus

    def _masked_weighted_pool(
        self,
        neighbor_emb: torch.Tensor,
        raw_weight: torch.Tensor,
        support_mask: torch.Tensor,
    ):
        if neighbor_emb.shape[1] == 0:
            batch = neighbor_emb.shape[0]
            hidden = neighbor_emb.shape[-1]
            zero_context = neighbor_emb.new_zeros((batch, hidden))
            zero_scalar = neighbor_emb.new_zeros((batch, 1))
            return zero_context, zero_scalar, zero_scalar
        masked_weight = raw_weight * support_mask
        denom = torch.clamp(masked_weight.sum(dim=-1, keepdim=True), min=1e-8)
        normalized = masked_weight / denom
        context = (normalized.unsqueeze(-1) * neighbor_emb).sum(dim=1)
        strength = masked_weight.sum(dim=-1, keepdim=True)
        availability = (support_mask.sum(dim=-1, keepdim=True) > 0).float()
        return context, strength, availability

    def encode(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        m_sim = self.microbe_similarity_encoder(inputs['microbe_similarity'])
        m_attr = self.microbe_attribute_encoder(inputs['microbe_attribute'])
        d_sim = self.drug_similarity_encoder(inputs['drug_similarity'])
        d_attr = self.drug_attribute_encoder(inputs['drug_attribute'])

        if self.training and self.view_dropout > 0.0:
            m_sim, m_attr = self._branch_mask(m_sim, m_attr)
            d_sim, d_attr = self._branch_mask(d_sim, d_attr)

        microbe_entity = self.microbe_fusion(torch.cat([m_sim, m_attr], dim=-1))
        drug_entity = self.drug_fusion(torch.cat([d_sim, d_attr], dim=-1))
        return {
            'microbe_similarity': m_sim,
            'microbe_attribute': m_attr,
            'drug_similarity': d_sim,
            'drug_attribute': d_attr,
            'microbe_entity': microbe_entity,
            'drug_entity': drug_entity,
        }

    def pair_components(
        self,
        embeddings: Dict[str, torch.Tensor],
        pairs: torch.Tensor,
        evidence_perturb_rate: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        microbe_idx = pairs[:, 0]
        drug_idx = pairs[:, 1]
        microbe_entity = embeddings['microbe_entity'][microbe_idx]
        drug_entity = embeddings['drug_entity'][drug_idx]

        prior_inter = microbe_entity * drug_entity
        prior_logits = self.prior_head(prior_inter).squeeze(-1)
        low_rank_prior = self.low_rank_prior[microbe_idx, drug_idx]

        batch_size = pairs.shape[0]
        zero_microbe = torch.zeros((batch_size, self.hidden_dim), device=pairs.device, dtype=microbe_entity.dtype)
        zero_drug = torch.zeros((batch_size, self.hidden_dim), device=pairs.device, dtype=drug_entity.dtype)
        zero_scalar = torch.zeros((batch_size, 1), device=pairs.device, dtype=microbe_entity.dtype)
        selector_density = zero_scalar
        selector_support_focus = zero_scalar
        drug_confusion_score = zero_scalar

        microbe_degree_prior = self.microbe_degree_prior[microbe_idx].unsqueeze(-1)
        drug_degree_prior = self.drug_degree_prior[drug_idx].unsqueeze(-1)
        pair_degree_prior = microbe_degree_prior * drug_degree_prior

        microbe_neighbor_idx = self.microbe_neighbor_idx[microbe_idx]
        microbe_score_raw = self.microbe_neighbor_score[microbe_idx]
        if self.use_genus_prior:
            genus_bias = 1.0 + 0.25 * self.genus_prior[microbe_idx.unsqueeze(1), microbe_neighbor_idx]
            microbe_score_raw = microbe_score_raw * genus_bias
        drug_neighbor_idx = self.drug_neighbor_idx[drug_idx]
        drug_score_raw = self.drug_neighbor_score[drug_idx]

        if not self.use_microbe_evidence:
            microbe_score_raw = torch.zeros_like(microbe_score_raw)
        if not self.use_drug_evidence:
            drug_score_raw = torch.zeros_like(drug_score_raw)

        microbe_weight = self._normalize_neighbor_weight(torch.clamp(microbe_score_raw, min=0.0))
        drug_weight = self._normalize_neighbor_weight(torch.clamp(drug_score_raw, min=0.0))

        microbe_neighbor_emb = embeddings['microbe_entity'][microbe_neighbor_idx]
        drug_neighbor_emb = embeddings['drug_entity'][drug_neighbor_idx]

        col_direct = self.train_interaction[microbe_neighbor_idx, drug_idx.unsqueeze(1)]
        row_direct = self.train_interaction[microbe_idx.unsqueeze(1), drug_neighbor_idx]
        if not self.use_microbe_evidence:
            col_direct = torch.zeros_like(col_direct)
        if not self.use_drug_evidence:
            row_direct = torch.zeros_like(row_direct)

        cell_support = self.train_interaction[microbe_neighbor_idx.unsqueeze(2), drug_neighbor_idx.unsqueeze(1)]
        if not self.use_microbe_evidence or not self.use_drug_evidence:
            cell_support = torch.zeros_like(cell_support)

        drug_cell_support = cell_support.max(dim=1).values
        if self.use_drug_confusion_suppression and self.use_drug_evidence:
            drug_support_hint = torch.maximum(row_direct, drug_cell_support)
            drug_confusion_score = (drug_weight * (1.0 - drug_support_hint)).sum(dim=-1, keepdim=True)
            refined_drug_weight = drug_weight * (
                self.drug_confusion_floor + (1.0 - self.drug_confusion_floor) * drug_support_hint
            )
            refined_drug_weight = refined_drug_weight / torch.clamp(refined_drug_weight.sum(dim=-1, keepdim=True), min=1e-8)
        else:
            drug_support_hint = row_direct
            refined_drug_weight = drug_weight

        microbe_context, microbe_direct_strength, microbe_availability = self._masked_weighted_pool(
            microbe_neighbor_emb,
            microbe_weight,
            col_direct,
        )
        drug_context, drug_direct_strength, drug_availability = self._masked_weighted_pool(
            drug_neighbor_emb,
            refined_drug_weight,
            row_direct,
        )

        row_score_map = microbe_weight.unsqueeze(2).expand(-1, -1, refined_drug_weight.shape[1])
        col_score_map = refined_drug_weight.unsqueeze(1).expand(-1, microbe_weight.shape[1], -1)
        relevance_map = row_score_map * col_score_map
        support_density = ((cell_support * relevance_map).sum(dim=(1, 2), keepdim=True) / torch.clamp(
            relevance_map.sum(dim=(1, 2), keepdim=True),
            min=1e-8,
        )).view(batch_size, 1)
        cell_availability = (cell_support.sum(dim=(1, 2), keepdim=False) > 0).float().unsqueeze(-1)
        availability_any = torch.maximum(torch.maximum(microbe_availability, drug_availability), cell_availability)
        evidence_balance = 1.0 - torch.abs(microbe_direct_strength - drug_direct_strength)
        direct_strength = 0.5 * (microbe_direct_strength + drug_direct_strength)
        degree_low_score = 1.0 - 0.5 * (microbe_degree_prior + drug_degree_prior)

        if self.use_genus_prior and self.use_microbe_evidence:
            genus_row = self.genus_prior[microbe_idx.unsqueeze(1), microbe_neighbor_idx]
        else:
            genus_row = torch.zeros_like(microbe_weight)
        genus_map = genus_row.unsqueeze(2).expand(-1, -1, drug_weight.shape[1])
        row_direct_map = row_direct.unsqueeze(2).expand(-1, -1, drug_weight.shape[1])
        col_direct_map = col_direct.unsqueeze(1).expand(-1, microbe_weight.shape[1], -1)
        microbe_local_inter = microbe_context * drug_entity
        drug_local_inter = microbe_entity * drug_context
        subgraph_inter = microbe_context * drug_context

        if self.use_bipartite_matching:
            microbe_map = torch.tanh(self.microbe_map_proj(microbe_neighbor_emb))
            drug_map = torch.tanh(self.drug_map_proj(drug_neighbor_emb))
            compat_map = torch.einsum('bic,bjc->bcij', microbe_map, drug_map)
            scalar_channels = [
                compat_map,
                cell_support.unsqueeze(1),
                relevance_map.unsqueeze(1),
                row_direct_map.unsqueeze(1),
                col_direct_map.unsqueeze(1),
                row_score_map.unsqueeze(1),
                col_score_map.unsqueeze(1),
                genus_map.unsqueeze(1),
            ]
            if self.use_support_conflict_channels:
                direct_support_map = torch.maximum(row_direct_map, col_direct_map)
                high_similarity_low_support = relevance_map * (1.0 - torch.maximum(cell_support, direct_support_map))
                direct_evidence_gap = torch.abs(row_direct_map - col_direct_map) * relevance_map
                cross_missing_conflict = direct_support_map * (1.0 - cell_support) * relevance_map
                genus_without_support = genus_map * (1.0 - torch.maximum(cell_support, col_direct_map)) * row_score_map
                scalar_channels.extend([
                    high_similarity_low_support.unsqueeze(1),
                    direct_evidence_gap.unsqueeze(1),
                    cross_missing_conflict.unsqueeze(1),
                    genus_without_support.unsqueeze(1),
                ])
            evidence_tensor = torch.cat(scalar_channels, dim=1)
            if self.use_sparse_selection:
                selector_mask, selector_density, selector_support_focus = self._build_sparse_selector(
                    evidence_tensor,
                    relevance_map,
                )
                evidence_tensor = evidence_tensor * selector_mask.unsqueeze(1)
            else:
                selector_density = torch.ones((batch_size, 1, 1), device=pairs.device, dtype=microbe_entity.dtype)
                selector_support_focus = torch.ones((batch_size, 1, 1), device=pairs.device, dtype=microbe_entity.dtype)
            perturb_rate = min(max(float(evidence_perturb_rate), 0.0), 0.95)
            if self.training and perturb_rate > 0.0:
                keep_mask = (
                    torch.rand(
                        (batch_size, 1, evidence_tensor.shape[2], evidence_tensor.shape[3]),
                        device=pairs.device,
                        dtype=evidence_tensor.dtype,
                    ) > perturb_rate
                ).float()
                evidence_tensor = evidence_tensor * keep_mask
            use_candidate_attention = (
                self.use_candidate_guided_evidence_attention
                or self.use_candidate_attention_residual
                or self.use_row_column_coattention
                or self.use_row_column_coattention_residual
                or self.use_evidence_token_attention
                or self.use_evidence_token_attention_residual
            )
            if use_candidate_attention:
                evidence_hw = evidence_tensor.permute(0, 2, 3, 1)
                row_input = evidence_hw.mean(dim=2)
                drug_axis_input = evidence_hw.mean(dim=1)
                cell_input = evidence_hw.reshape(batch_size, -1, evidence_hw.shape[-1])
                candidate_query_input = torch.cat([
                    microbe_entity,
                    drug_entity,
                    prior_inter,
                    support_density,
                    direct_strength,
                    evidence_balance,
                ], dim=-1)
                candidate_query = self.candidate_attention_query(candidate_query_input)
                row_feature = self.candidate_row_encoder(row_input)
                drug_axis_feature = self.candidate_drug_encoder(drug_axis_input)
                cell_feature = self.candidate_cell_encoder(cell_input)
                row_logits = (row_feature * candidate_query.unsqueeze(1)).sum(dim=-1) / np.sqrt(self.match_conv_dim)
                drug_axis_logits = (
                    drug_axis_feature * candidate_query.unsqueeze(1)
                ).sum(dim=-1) / np.sqrt(self.match_conv_dim)
                cell_logits = (cell_feature * candidate_query.unsqueeze(1)).sum(dim=-1) / np.sqrt(self.match_conv_dim)
                row_prior = torch.clamp(microbe_weight, min=1e-8)
                drug_axis_prior = torch.clamp(refined_drug_weight, min=1e-8)
                cell_prior = torch.clamp(relevance_map.reshape(batch_size, -1), min=1e-8)
                row_attn = torch.softmax(row_logits + torch.log(row_prior), dim=-1)
                drug_axis_attn = torch.softmax(drug_axis_logits + torch.log(drug_axis_prior), dim=-1)
                cell_attn = torch.softmax(cell_logits + torch.log(cell_prior), dim=-1)
                row_attended = (row_attn.unsqueeze(-1) * row_feature).sum(dim=1)
                drug_axis_attended = (drug_axis_attn.unsqueeze(-1) * drug_axis_feature).sum(dim=1)
                cell_attended = (cell_attn.unsqueeze(-1) * cell_feature).sum(dim=1)
                row_max_feature = row_feature.max(dim=1).values
                drug_axis_max_feature = drug_axis_feature.max(dim=1).values
                cell_max_feature = cell_feature.max(dim=1).values
                row_entropy = -(
                    row_attn * torch.log(torch.clamp(row_attn, min=1e-8))
                ).sum(dim=-1, keepdim=True) / max(np.log(max(row_attn.shape[1], 2)), 1e-8)
                drug_axis_entropy = -(
                    drug_axis_attn * torch.log(torch.clamp(drug_axis_attn, min=1e-8))
                ).sum(dim=-1, keepdim=True) / max(np.log(max(drug_axis_attn.shape[1], 2)), 1e-8)
                cell_entropy = -(
                    cell_attn * torch.log(torch.clamp(cell_attn, min=1e-8))
                ).sum(dim=-1, keepdim=True) / max(np.log(max(cell_attn.shape[1], 2)), 1e-8)
                row_peak = row_attn.max(dim=-1, keepdim=True).values
                drug_axis_peak = drug_axis_attn.max(dim=-1, keepdim=True).values
                cell_peak = cell_attn.max(dim=-1, keepdim=True).values
                if self.use_row_column_coattention or self.use_row_column_coattention_residual:
                    row_col_prior = torch.clamp(
                        row_attn.unsqueeze(2) * drug_axis_attn.unsqueeze(1),
                        min=1e-8,
                    ).reshape(batch_size, -1)
                    co_cell_logits = cell_logits + torch.log(row_col_prior)
                    co_cell_attn = torch.softmax(co_cell_logits, dim=-1)
                    co_cell_attended = (co_cell_attn.unsqueeze(-1) * cell_feature).sum(dim=1)
                    co_cell_peak = co_cell_attn.max(dim=-1, keepdim=True).values
                    co_cell_entropy = -(
                        co_cell_attn * torch.log(torch.clamp(co_cell_attn, min=1e-8))
                    ).sum(dim=-1, keepdim=True) / max(np.log(max(co_cell_attn.shape[1], 2)), 1e-8)
                    row_col_alignment = (
                        co_cell_attn * torch.clamp(cell_support.reshape(batch_size, -1), min=0.0)
                    ).sum(dim=-1, keepdim=True)
                    coattention_input = torch.cat([
                        row_attended,
                        drug_axis_attended,
                        cell_attended,
                        co_cell_attended,
                        row_attended * drug_axis_attended,
                        microbe_local_inter,
                        drug_local_inter,
                        subgraph_inter,
                        support_density,
                        direct_strength,
                        evidence_balance,
                        availability_any,
                        cell_availability,
                        drug_confusion_score,
                        row_entropy,
                        drug_axis_entropy,
                        cell_entropy,
                        co_cell_entropy,
                        row_peak,
                        drug_axis_peak,
                        co_cell_peak,
                        row_col_alignment,
                    ], dim=-1)
                if self.use_evidence_token_attention or self.use_evidence_token_attention_residual:
                    microbe_cell_map = microbe_map.unsqueeze(2).expand(-1, -1, drug_map.shape[1], -1)
                    drug_cell_map = drug_map.unsqueeze(1).expand(-1, microbe_map.shape[1], -1, -1)
                    token_tensor = torch.cat([
                        microbe_cell_map,
                        drug_cell_map,
                        torch.abs(microbe_cell_map - drug_cell_map),
                        microbe_cell_map * drug_cell_map,
                        compat_map.permute(0, 2, 3, 1),
                        evidence_tensor[:, self.match_map_channels:, :, :].permute(0, 2, 3, 1),
                    ], dim=-1)
                    token_feature = self.evidence_token_encoder(
                        token_tensor.reshape(batch_size, -1, token_tensor.shape[-1])
                    )
                    token_query = self.evidence_token_query(candidate_query_input)
                    token_logits = (token_feature * token_query.unsqueeze(1)).sum(dim=-1) / np.sqrt(self.match_conv_dim)
                    token_prior = torch.clamp(relevance_map.reshape(batch_size, -1), min=1e-8)
                    token_attn = torch.softmax(token_logits + torch.log(token_prior), dim=-1)
                    token_attended = (token_attn.unsqueeze(-1) * token_feature).sum(dim=1)
                    token_max = token_feature.max(dim=1).values
                    token_entropy = -(
                        token_attn * torch.log(torch.clamp(token_attn, min=1e-8))
                    ).sum(dim=-1, keepdim=True) / max(np.log(max(token_attn.shape[1], 2)), 1e-8)
                    token_peak = token_attn.max(dim=-1, keepdim=True).values
                    token_support_focus = (
                        token_attn * torch.clamp(cell_support.reshape(batch_size, -1), min=0.0)
                    ).sum(dim=-1, keepdim=True)
                    token_input = torch.cat([
                        token_attended,
                        token_max,
                        microbe_local_inter,
                        drug_local_inter,
                        subgraph_inter,
                        support_density,
                        direct_strength,
                        evidence_balance,
                        availability_any,
                        cell_availability,
                        drug_confusion_score,
                        token_entropy,
                        token_peak,
                        token_support_focus,
                        torch.abs(row_peak - drug_axis_peak),
                    ], dim=-1)
            if self.use_dual_axis_evidence_encoder or self.use_dual_axis_residual_encoder:
                evidence_hw = evidence_tensor.permute(0, 2, 3, 1)
                microbe_axis_feature = self.axis_microbe_encoder(evidence_hw.mean(dim=2))
                drug_axis_feature = self.axis_drug_encoder(evidence_hw.mean(dim=1))
                microbe_axis_avg = microbe_axis_feature.mean(dim=1)
                microbe_axis_max = microbe_axis_feature.max(dim=1).values
                drug_axis_avg = drug_axis_feature.mean(dim=1)
                drug_axis_max = drug_axis_feature.max(dim=1).values
                cross_feature = self.axis_cross_encoder(evidence_tensor)
                cross_avg = F.adaptive_avg_pool2d(cross_feature, 1).view(batch_size, -1)
                cross_max = F.adaptive_max_pool2d(cross_feature, 1).view(batch_size, -1)
                if self.use_dual_axis_evidence_encoder:
                    map_feature = cross_feature
                    map_avg = cross_avg
                    map_max = cross_max
                else:
                    map_feature = self.map_encoder(evidence_tensor)
                    map_avg = F.adaptive_avg_pool2d(map_feature, 1).view(batch_size, -1)
                    map_max = F.adaptive_max_pool2d(map_feature, 1).view(batch_size, -1)
            else:
                map_feature = self.map_encoder(evidence_tensor)
                map_avg = F.adaptive_avg_pool2d(map_feature, 1).view(batch_size, -1)
                map_max = F.adaptive_max_pool2d(map_feature, 1).view(batch_size, -1)
            reliability_pool_strength = float(getattr(self, 'reliability_pool_strength', 0.0))
            if reliability_pool_strength > 0.0 and not self.use_dual_axis_evidence_encoder:
                direct_support_map = torch.maximum(row_direct_map, col_direct_map)
                reliability_pool_map = (
                    reliability_pool_strength * (cell_support + direct_support_map)
                    + relevance_map
                )
                reliability_pool_map = torch.clamp(reliability_pool_map, min=0.0)
                reliability_pool_weight = reliability_pool_map / torch.clamp(
                    reliability_pool_map.sum(dim=(1, 2), keepdim=True),
                    min=1e-8,
                )
                map_weighted = (
                    map_feature * reliability_pool_weight.unsqueeze(1)
                ).sum(dim=(2, 3))
            else:
                map_weighted = torch.zeros_like(map_avg)
            topk_pool_k = int(getattr(self, 'topk_evidence_pool_k', 0))
            if topk_pool_k > 0:
                flat_map_feature = map_feature.view(batch_size, map_feature.shape[1], -1)
                keep_count = min(topk_pool_k, flat_map_feature.shape[-1])
                map_topk = torch.topk(flat_map_feature, keep_count, dim=-1).values.mean(dim=-1)
            else:
                map_topk = torch.zeros_like(map_avg)
            base_match_parts = [
                map_avg,
                map_max,
                microbe_local_inter,
                drug_local_inter,
                subgraph_inter,
                support_density,
                direct_strength,
                evidence_balance,
                availability_any,
                cell_availability,
                drug_confusion_score,
            ]
            if self.use_evidence_token_attention:
                match_logits = self.evidence_token_match_head(token_input).squeeze(-1)
            elif self.use_row_column_coattention:
                match_logits = self.row_column_coattention_match_head(coattention_input).squeeze(-1)
            elif self.use_candidate_guided_evidence_attention:
                match_input = torch.cat([
                    row_attended,
                    row_max_feature,
                    drug_axis_attended,
                    drug_axis_max_feature,
                    cell_attended,
                    cell_max_feature,
                    microbe_local_inter,
                    drug_local_inter,
                    subgraph_inter,
                    support_density,
                    direct_strength,
                    evidence_balance,
                    availability_any,
                    cell_availability,
                    drug_confusion_score,
                    row_entropy,
                    drug_axis_entropy,
                    cell_entropy,
                    row_peak,
                    drug_axis_peak,
                    cell_peak,
                ], dim=-1)
                match_logits = self.candidate_attention_match_head(match_input).squeeze(-1)
            elif self.use_dual_axis_evidence_encoder:
                match_input = torch.cat([
                    microbe_axis_avg,
                    microbe_axis_max,
                    drug_axis_avg,
                    drug_axis_max,
                    cross_avg,
                    cross_max,
                    microbe_local_inter,
                    drug_local_inter,
                    subgraph_inter,
                    support_density,
                    direct_strength,
                    evidence_balance,
                    availability_any,
                    cell_availability,
                    drug_confusion_score,
                ], dim=-1)
                match_logits = self.dual_axis_match_head(match_input).squeeze(-1)
            elif reliability_pool_strength > 0.0:
                match_input = torch.cat([
                    map_avg,
                    map_max,
                    map_weighted,
                    microbe_local_inter,
                    drug_local_inter,
                    subgraph_inter,
                    support_density,
                    direct_strength,
                    evidence_balance,
                    availability_any,
                    cell_availability,
                    drug_confusion_score,
                ], dim=-1)
                match_logits = self.reliability_pool_match_head(match_input).squeeze(-1)
            elif topk_pool_k > 0:
                match_input = torch.cat([
                    map_avg,
                    map_max,
                    map_topk,
                    microbe_local_inter,
                    drug_local_inter,
                    subgraph_inter,
                    support_density,
                    direct_strength,
                    evidence_balance,
                    availability_any,
                    cell_availability,
                    drug_confusion_score,
                ], dim=-1)
                match_logits = self.topk_match_head(match_input).squeeze(-1)
            else:
                match_input = torch.cat(base_match_parts, dim=-1)
                match_logits = self.match_head(match_input).squeeze(-1)
            if self.use_dual_axis_residual_encoder:
                dual_axis_input = torch.cat([
                    microbe_axis_avg,
                    microbe_axis_max,
                    drug_axis_avg,
                    drug_axis_max,
                    cross_avg,
                    cross_max,
                    microbe_local_inter,
                    drug_local_inter,
                    subgraph_inter,
                    support_density,
                    direct_strength,
                    evidence_balance,
                    availability_any,
                    cell_availability,
                    drug_confusion_score,
                ], dim=-1)
                residual_scale = float(np.clip(self.dual_axis_residual_scale, 0.0, 1.0))
                dual_axis_residual = self.dual_axis_residual_head(dual_axis_input).squeeze(-1)
                match_logits = match_logits + residual_scale * dual_axis_residual
            if self.use_candidate_attention_residual:
                candidate_attention_input = torch.cat([
                    row_attended,
                    row_max_feature,
                    drug_axis_attended,
                    drug_axis_max_feature,
                    cell_attended,
                    cell_max_feature,
                    microbe_local_inter,
                    drug_local_inter,
                    subgraph_inter,
                    support_density,
                    direct_strength,
                    evidence_balance,
                    availability_any,
                    cell_availability,
                    drug_confusion_score,
                    row_entropy,
                    drug_axis_entropy,
                    cell_entropy,
                    row_peak,
                    drug_axis_peak,
                    cell_peak,
                ], dim=-1)
                attention_residual_scale = float(np.clip(self.candidate_attention_residual_scale, 0.0, 1.0))
                attention_residual = self.candidate_attention_match_head(candidate_attention_input).squeeze(-1)
                match_logits = match_logits + attention_residual_scale * attention_residual
            if self.use_row_column_coattention_residual:
                coattention_scale = float(np.clip(self.row_column_coattention_residual_scale, 0.0, 1.0))
                coattention_residual = self.row_column_coattention_match_head(coattention_input).squeeze(-1)
                match_logits = match_logits + coattention_scale * coattention_residual
            if self.use_evidence_token_attention_residual:
                token_attention_scale = float(np.clip(self.evidence_token_attention_residual_scale, 0.0, 1.0))
                token_attention_residual = self.evidence_token_match_head(token_input).squeeze(-1)
                match_logits = match_logits + token_attention_scale * token_attention_residual
        else:
            match_logits = torch.zeros_like(prior_logits)

        prior_prob = torch.sigmoid(prior_logits).unsqueeze(-1)
        match_prob = torch.sigmoid(match_logits).unsqueeze(-1)
        branch_disagreement = torch.abs(prior_prob - match_prob)
        gate_input = torch.cat([
            support_density,
            direct_strength,
            evidence_balance,
            microbe_availability,
            drug_availability,
            cell_availability,
            availability_any,
            branch_disagreement,
        ], dim=-1)

        if self.use_bipartite_matching:
            match_gate = self.match_gate(gate_input)
            effective_match_gate = availability_any * (
                self.match_gate_floor + (1.0 - self.match_gate_floor) * match_gate
            )
        else:
            match_gate = torch.zeros_like(availability_any)
            effective_match_gate = torch.zeros_like(availability_any)

        prior_mix_logits = self._apply_prior_branch_dropout(prior_logits)
        branch_reliability_input = torch.cat([
            gate_input,
            torch.abs(prior_prob - 0.5),
            torch.abs(match_prob - 0.5),
            torch.sigmoid(low_rank_prior).unsqueeze(-1),
            microbe_degree_prior,
            drug_degree_prior,
            pair_degree_prior,
        ], dim=-1)
        scenario_fusion_logits = torch.zeros((batch_size, 3), device=pairs.device, dtype=microbe_entity.dtype)
        low_rank_logit = low_rank_prior.unsqueeze(-1)
        if self.use_bipartite_matching and self.use_scenario_three_source_fusion and self.low_rank_prior_weight > 0.0:
            evidence_poor = torch.clamp(1.0 - availability_any, min=0.0, max=1.0)
            conflict_score = torch.clamp(branch_disagreement * 2.0, min=0.0, max=1.0)
            low_rank_confidence = torch.abs(torch.sigmoid(low_rank_prior).unsqueeze(-1) - 0.5)
            scenario_input = torch.cat([
                gate_input,
                torch.abs(prior_prob - 0.5),
                torch.abs(match_prob - 0.5),
                low_rank_confidence,
                torch.sigmoid(low_rank_prior).unsqueeze(-1),
                microbe_degree_prior,
                drug_degree_prior,
                pair_degree_prior,
                degree_low_score,
                evidence_poor,
                conflict_score,
            ], dim=-1)
            scenario_fusion_logits = self.scenario_fusion_gate(scenario_input)
            scenario_weight = torch.softmax(scenario_fusion_logits, dim=-1)
            learned_prior_weight = scenario_weight[:, 0:1]
            learned_match_weight = scenario_weight[:, 1:2] * availability_any
            learned_low_rank_weight = scenario_weight[:, 2:3]
            scenario_sum = torch.clamp(
                learned_prior_weight + learned_match_weight + learned_low_rank_weight,
                min=1e-8,
            )
            learned_prior_weight = learned_prior_weight / scenario_sum
            learned_match_weight = learned_match_weight / scenario_sum
            learned_low_rank_weight = learned_low_rank_weight / scenario_sum
            residual = float(np.clip(self.branch_reliability_residual, 0.0, 1.0))
            base_prior_weight = (1.0 - effective_match_gate) * (1.0 - self.low_rank_prior_weight)
            base_match_weight = effective_match_gate * (1.0 - self.low_rank_prior_weight)
            base_low_rank_weight = torch.full_like(effective_match_gate, self.low_rank_prior_weight)
            if residual > 0.0:
                prior_reliability = (1.0 - residual) * base_prior_weight + residual * learned_prior_weight
                match_reliability = (1.0 - residual) * base_match_weight + residual * learned_match_weight
                low_rank_reliability = (1.0 - residual) * base_low_rank_weight + residual * learned_low_rank_weight
            else:
                prior_reliability = learned_prior_weight
                match_reliability = learned_match_weight
                low_rank_reliability = learned_low_rank_weight
            fusion_sum = torch.clamp(prior_reliability + match_reliability + low_rank_reliability, min=1e-8)
            prior_reliability = prior_reliability / fusion_sum
            match_reliability = match_reliability / fusion_sum
            low_rank_reliability = low_rank_reliability / fusion_sum
            effective_match_gate = match_reliability
            reliability_logits = scenario_fusion_logits[:, :2]
            mixed_logits = (
                prior_reliability * prior_mix_logits
                + match_reliability * match_logits.unsqueeze(-1)
                + low_rank_reliability * low_rank_logit
            ).squeeze(-1)
        elif self.use_bipartite_matching and self.use_calibrated_branch_fusion:
            reliability_logits = self.branch_reliability_gate(branch_reliability_input)
            reliability_weight = torch.softmax(reliability_logits, dim=-1)
            prior_reliability = reliability_weight[:, 0:1]
            learned_match_reliability = reliability_weight[:, 1:2] * availability_any
            reliability_sum = torch.clamp(prior_reliability + learned_match_reliability, min=1e-8)
            learned_prior_reliability = prior_reliability / reliability_sum
            learned_match_reliability = learned_match_reliability / reliability_sum
            residual = float(np.clip(self.branch_reliability_residual, 0.0, 1.0))
            if residual > 0.0:
                match_reliability = torch.clamp(
                    (1.0 - residual) * effective_match_gate
                    + residual * learned_match_reliability,
                    min=0.0,
                    max=1.0,
                )
                prior_reliability = 1.0 - match_reliability
            else:
                prior_reliability = learned_prior_reliability
                match_reliability = learned_match_reliability
            effective_match_gate = match_reliability
            mixed_logits = (
                prior_reliability * prior_mix_logits
                + match_reliability * match_logits.unsqueeze(-1)
            ).squeeze(-1)
        else:
            reliability_logits = torch.zeros((batch_size, 2), device=pairs.device, dtype=microbe_entity.dtype)
            prior_reliability = 1.0 - effective_match_gate
            match_reliability = effective_match_gate
            low_rank_reliability = torch.zeros_like(effective_match_gate)
            if self.use_bipartite_matching and self.use_temperature_residual_fusion:
                prior_temp = max(float(getattr(self, 'residual_fusion_temperature_prior', 1.0)), 1e-6)
                match_temp = max(float(getattr(self, 'residual_fusion_temperature_match', 1.0)), 1e-6)
                calibrated_prior = prior_mix_logits / prior_temp
                calibrated_match = match_logits.unsqueeze(-1) / match_temp
                mixed_logits = (
                    calibrated_prior
                    + effective_match_gate * (calibrated_match - calibrated_prior)
                ).squeeze(-1)
            else:
                mixed_logits = (
                    prior_reliability * prior_mix_logits
                    + match_reliability * match_logits.unsqueeze(-1)
                ).squeeze(-1)
        low_rank_scale_score = torch.zeros_like(effective_match_gate)
        if self.low_rank_prior_weight > 0.0 and not self.use_scenario_three_source_fusion:
            if self.adaptive_low_rank_scale > 0.0:
                low_rank_context = torch.cat([
                    gate_input,
                    torch.abs(prior_prob - 0.5),
                    torch.abs(match_prob - 0.5),
                    torch.sigmoid(low_rank_prior).unsqueeze(-1),
                    microbe_degree_prior,
                    drug_degree_prior,
                    pair_degree_prior,
                ], dim=-1)
                low_rank_scale_score = self.low_rank_scale_gate(low_rank_context)
                max_scale = max(float(self.adaptive_low_rank_scale), 0.0)
                low_rank_scale = 1.0 + max_scale * (2.0 * low_rank_scale_score.squeeze(-1) - 1.0)
                low_rank_scale = torch.clamp(low_rank_scale, min=0.0, max=1.0 + max_scale)
                mixed_logits = mixed_logits + self.low_rank_prior_weight * low_rank_scale * low_rank_prior
                low_rank_reliability = (self.low_rank_prior_weight * low_rank_scale).unsqueeze(-1)
            else:
                mixed_logits = mixed_logits + self.low_rank_prior_weight * low_rank_prior
                low_rank_reliability = torch.full_like(effective_match_gate, self.low_rank_prior_weight)

        prior_bias_input = torch.cat([
            microbe_degree_prior,
            drug_degree_prior,
            pair_degree_prior,
            torch.abs(microbe_degree_prior - drug_degree_prior),
            support_density,
            direct_strength,
            availability_any,
        ], dim=-1)
        prior_weak_evidence = torch.clamp(
            1.0 - 0.70 * support_density - 0.30 * availability_any,
            min=0.0,
            max=1.0,
        )
        if self.use_prior_bias_correction:
            prior_bias_score = self.prior_bias_head(prior_bias_input)
            prior_bias_penalty = self.prior_bias_scale * prior_bias_score * prior_weak_evidence
            bias_corrected_logits = mixed_logits - prior_bias_penalty.squeeze(-1)
        else:
            prior_bias_score = torch.zeros_like(availability_any)
            prior_bias_penalty = torch.zeros_like(availability_any)
            bias_corrected_logits = mixed_logits

        selector_density_feature = selector_density.view(batch_size, 1)
        selector_focus_feature = selector_support_focus.view(batch_size, 1)
        uncertainty_input = torch.cat([
            support_density,
            direct_strength,
            evidence_balance,
            availability_any,
            cell_availability,
            branch_disagreement,
            selector_density_feature,
            selector_focus_feature,
            torch.abs(prior_prob - 0.5),
            torch.abs(match_prob - 0.5),
        ], dim=-1)
        if self.use_uncertainty_calibration:
            uncertainty = self.uncertainty_head(uncertainty_input)
            disagreement_scale = torch.clamp(branch_disagreement * 2.0, min=0.0, max=1.0)
            calibration_scale = torch.clamp(
                1.0 - self.uncertainty_scale * uncertainty * disagreement_scale,
                min=0.35,
            )
            uncertainty_gate = effective_match_gate * calibration_scale
            total_logits = bias_corrected_logits * calibration_scale.squeeze(-1)
        else:
            uncertainty = torch.zeros_like(availability_any)
            uncertainty_gate = effective_match_gate
            total_logits = bias_corrected_logits

        return {
            'total_logits': total_logits,
            'mixed_logits': mixed_logits,
            'bias_corrected_logits': bias_corrected_logits,
            'prior_logits': prior_logits,
            'match_logits': match_logits,
            'low_rank_prior': low_rank_prior,
            'prior_mix_logits': prior_mix_logits.squeeze(-1),
            'match_gate': match_gate,
            'effective_match_gate': effective_match_gate,
            'prior_reliability': prior_reliability.squeeze(-1),
            'match_reliability': match_reliability.squeeze(-1),
            'branch_reliability_logits': reliability_logits,
            'scenario_fusion_logits': scenario_fusion_logits,
            'low_rank_reliability': low_rank_reliability.squeeze(-1),
            'low_rank_scale_score': low_rank_scale_score.squeeze(-1),
            'uncertainty_gate': uncertainty_gate,
            'support_density': support_density.squeeze(-1),
            'direct_strength': direct_strength.squeeze(-1),
            'evidence_balance': evidence_balance.squeeze(-1),
            'availability_any': availability_any.squeeze(-1),
            'cell_availability': cell_availability.squeeze(-1),
            'microbe_availability': microbe_availability.squeeze(-1),
            'drug_availability': drug_availability.squeeze(-1),
            'microbe_direct_strength': microbe_direct_strength.squeeze(-1),
            'drug_direct_strength': drug_direct_strength.squeeze(-1),
            'branch_disagreement': branch_disagreement.squeeze(-1),
            'selector_density': selector_density_feature.squeeze(-1),
            'selector_support_focus': selector_focus_feature.squeeze(-1),
            'uncertainty': uncertainty.squeeze(-1),
            'microbe_degree_prior': microbe_degree_prior.squeeze(-1),
            'drug_degree_prior': drug_degree_prior.squeeze(-1),
            'pair_degree_prior': pair_degree_prior.squeeze(-1),
            'prior_weak_evidence': prior_weak_evidence.squeeze(-1),
            'prior_bias_score': prior_bias_score.squeeze(-1),
            'prior_bias_penalty': prior_bias_penalty.squeeze(-1),
            'drug_confusion_score': drug_confusion_score.squeeze(-1),
        }

    def logits_for_pairs(self, embeddings: Dict[str, torch.Tensor], pairs: torch.Tensor) -> torch.Tensor:
        return self.pair_components(embeddings, pairs)['total_logits']

    def profile_consistency_loss(
        self,
        embeddings: Dict[str, torch.Tensor],
        pairs: torch.Tensor,
        base_logits: torch.Tensor,
        topk: int,
        temperature: float,
    ) -> torch.Tensor:
        if topk <= 0:
            return base_logits.new_tensor(0.0)

        batch_size = pairs.shape[0]
        microbe_idx = pairs[:, 0]
        drug_idx = pairs[:, 1]
        keep = min(
            int(topk),
            int(self.microbe_neighbor_idx.shape[1]),
            int(self.drug_neighbor_idx.shape[1]),
        )
        if keep <= 0:
            return base_logits.new_tensor(0.0)

        target_prob = torch.sigmoid(base_logits).detach().unsqueeze(1)
        temp = max(float(temperature), 1e-6)

        microbe_neighbors = self.microbe_neighbor_idx[microbe_idx, :keep]
        microbe_scores = torch.clamp(self.microbe_neighbor_score[microbe_idx, :keep], min=0.0)
        microbe_weights = torch.softmax(microbe_scores / temp, dim=-1)
        microbe_pairs = torch.stack([
            microbe_neighbors.reshape(-1),
            drug_idx.unsqueeze(1).expand(-1, keep).reshape(-1),
        ], dim=-1)
        microbe_logits = self.pair_components(embeddings, microbe_pairs)['total_logits'].view(batch_size, keep)
        microbe_loss = ((torch.sigmoid(microbe_logits) - target_prob) ** 2 * microbe_weights).sum(dim=-1).mean()

        drug_neighbors = self.drug_neighbor_idx[drug_idx, :keep]
        drug_scores = torch.clamp(self.drug_neighbor_score[drug_idx, :keep], min=0.0)
        drug_weights = torch.softmax(drug_scores / temp, dim=-1)
        drug_pairs = torch.stack([
            microbe_idx.unsqueeze(1).expand(-1, keep).reshape(-1),
            drug_neighbors.reshape(-1),
        ], dim=-1)
        drug_logits = self.pair_components(embeddings, drug_pairs)['total_logits'].view(batch_size, keep)
        drug_loss = ((torch.sigmoid(drug_logits) - target_prob) ** 2 * drug_weights).sum(dim=-1).mean()

        return 0.5 * (microbe_loss + drug_loss)

    def predict_pairs(self, microbe_similarity, microbe_attribute, drug_similarity, drug_attribute, pairs, device='cpu'):
        device_t = torch.device(device)
        self.eval()
        with torch.no_grad():
            inputs = {
                'microbe_similarity': torch.tensor(microbe_similarity, dtype=torch.float32, device=device_t),
                'microbe_attribute': torch.tensor(microbe_attribute, dtype=torch.float32, device=device_t),
                'drug_similarity': torch.tensor(drug_similarity, dtype=torch.float32, device=device_t),
                'drug_attribute': torch.tensor(drug_attribute, dtype=torch.float32, device=device_t),
            }
            pairs_t = torch.tensor(pairs, dtype=torch.long, device=device_t)
            embeddings = self.encode(inputs)
            logits = self.logits_for_pairs(embeddings, pairs_t)
            return torch.sigmoid(logits).cpu().numpy()


def weighted_bce_loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    losses = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    return (losses * weights).sum() / torch.clamp(weights.sum(), min=1.0)


def negative_degree_bias_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    components: Dict[str, torch.Tensor],
) -> torch.Tensor:
    negative_mask = labels < 0.5
    if torch.sum(negative_mask) < 4:
        return logits.new_tensor(0.0)
    degree_score = (
        0.35 * components['microbe_degree_prior']
        + 0.35 * components['drug_degree_prior']
        + 0.30 * components['pair_degree_prior']
    )
    negative_prob = torch.sigmoid(logits[negative_mask])
    negative_degree = degree_score[negative_mask]
    prob_centered = negative_prob - negative_prob.mean()
    degree_centered = negative_degree - negative_degree.mean()
    denom = torch.clamp(prob_centered.std(unbiased=False) * degree_centered.std(unbiased=False), min=1e-6)
    corr = (prob_centered * degree_centered).mean() / denom
    return F.relu(corr).pow(2)


def hierarchy_consistency_loss(
    model: LocalBipartiteMatchTower,
    embeddings: Dict[str, torch.Tensor],
    pairs: torch.Tensor,
    train_interaction: np.ndarray,
    genus_prior: np.ndarray,
    low_degree_quantile: float,
) -> torch.Tensor:
    microbe_idx = pairs[:, 0].detach().cpu().numpy()
    drug_idx = pairs[:, 1].detach().cpu().numpy()
    microbe_degree = np.asarray(train_interaction.sum(axis=1), dtype=np.float32)
    active_degree = microbe_degree[microbe_degree > 0]
    if active_degree.size == 0:
        return embeddings['microbe_entity'].new_tensor(0.0)
    threshold = float(np.quantile(active_degree, np.clip(low_degree_quantile, 0.0, 1.0)))

    neighbor_microbes = []
    target_positions = []
    weights = []
    for pos, microbe_id in enumerate(microbe_idx):
        degree = float(microbe_degree[microbe_id])
        if degree <= 0.0 or degree > threshold:
            continue
        candidates = np.flatnonzero(genus_prior[microbe_id] > 0.5)
        candidates = candidates[candidates != microbe_id]
        if candidates.size == 0:
            continue
        candidate_degree = microbe_degree[candidates]
        active_candidates = candidates[candidate_degree > 0]
        if active_candidates.size == 0:
            continue
        best = int(active_candidates[np.argmax(microbe_degree[active_candidates])])
        coldness = 1.0 - degree / max(threshold, 1.0)
        neighbor_microbes.append(best)
        target_positions.append(pos)
        weights.append(max(coldness, 0.05))

    if not neighbor_microbes:
        return embeddings['microbe_entity'].new_tensor(0.0)

    device = pairs.device
    paired_neighbors = pairs.new_tensor(np.stack([neighbor_microbes, drug_idx[target_positions]], axis=1))
    target_pairs = pairs[torch.tensor(target_positions, dtype=torch.long, device=device)]
    target_logits = model.logits_for_pairs(embeddings, target_pairs)
    neighbor_logits = model.logits_for_pairs(embeddings, paired_neighbors)
    consistency_weight = torch.tensor(weights, dtype=target_logits.dtype, device=device)
    loss = F.mse_loss(
        torch.sigmoid(target_logits),
        torch.sigmoid(neighbor_logits).detach(),
        reduction='none',
    )
    return (loss * consistency_weight).sum() / torch.clamp(consistency_weight.sum(), min=1e-6)


def build_attribute_degraded_inputs(inputs: Dict[str, torch.Tensor], mask_rate: float) -> Dict[str, torch.Tensor]:
    if mask_rate <= 0.0:
        return inputs
    rate = min(max(float(mask_rate), 0.0), 0.95)
    degraded = dict(inputs)
    microbe_keep = (torch.rand_like(inputs['microbe_attribute']) > rate).float()
    drug_keep = (torch.rand_like(inputs['drug_attribute']) > rate).float()
    degraded['microbe_attribute'] = inputs['microbe_attribute'] * microbe_keep
    degraded['drug_attribute'] = inputs['drug_attribute'] * drug_keep
    return degraded


def stratified_train_val_split(train_pairs: np.ndarray, train_labels: np.ndarray, train_weights: np.ndarray, val_ratio: float, seed: int):
    if val_ratio <= 0.0 or len(train_pairs) < 20:
        return train_pairs, train_labels, train_weights, train_pairs, train_labels, train_weights
    rng = np.random.default_rng(seed)
    hard_labels = (train_labels >= 0.5).astype(np.int64)
    pos_idx = np.where(hard_labels == 1)[0]
    neg_idx = np.where(hard_labels == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    pos_val = max(1, int(len(pos_idx) * val_ratio))
    neg_val = max(1, int(len(neg_idx) * val_ratio))
    val_idx = np.concatenate([pos_idx[:pos_val], neg_idx[:neg_val]])
    fit_idx = np.concatenate([pos_idx[pos_val:], neg_idx[neg_val:]])
    rng.shuffle(val_idx)
    rng.shuffle(fit_idx)
    if len(fit_idx) == 0:
        fit_idx = val_idx
    return (
        train_pairs[fit_idx], train_labels[fit_idx], train_weights[fit_idx],
        train_pairs[val_idx], train_labels[val_idx], train_weights[val_idx],
    )


def train_local_bipartite_match_tower(
    train_pairs: np.ndarray,
    train_labels: np.ndarray,
    microbe_similarity: np.ndarray,
    microbe_attribute: np.ndarray,
    drug_similarity: np.ndarray,
    drug_attribute: np.ndarray,
    train_interaction: np.ndarray,
    microbe_neighbor_idx: np.ndarray,
    microbe_neighbor_score: np.ndarray,
    drug_neighbor_idx: np.ndarray,
    drug_neighbor_score: np.ndarray,
    genus_prior: np.ndarray,
    config: LocalBipartiteMatchConfig,
    low_rank_prior: Optional[np.ndarray] = None,
    train_weights: Optional[np.ndarray] = None,
) -> LocalBipartiteMatchTower:
    device = torch.device(config.device)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    model = LocalBipartiteMatchTower(
        microbe_similarity_dim=microbe_similarity.shape[1],
        microbe_attribute_dim=microbe_attribute.shape[1],
        drug_similarity_dim=drug_similarity.shape[1],
        drug_attribute_dim=drug_attribute.shape[1],
        hidden_dim=config.hidden_dim,
        prior_hidden_dim=config.prior_hidden_dim,
        match_map_channels=config.match_map_channels,
        match_conv_dim=config.match_conv_dim,
        match_hidden_dim=config.match_hidden_dim,
        dropout=config.dropout,
        use_layernorm=config.use_layernorm,
        view_dropout=config.view_dropout,
        evidence_temperature=config.evidence_temperature,
        prior_branch_dropout=config.prior_branch_dropout,
        match_gate_floor=config.match_gate_floor,
        selector_keep_ratio=config.selector_keep_ratio,
        selector_temperature=config.selector_temperature,
        selector_floor=config.selector_floor,
        uncertainty_scale=config.uncertainty_scale,
        prior_bias_scale=config.prior_bias_scale,
        drug_confusion_floor=config.drug_confusion_floor,
        low_rank_prior_weight=config.low_rank_prior_weight,
        adaptive_low_rank_scale=config.adaptive_low_rank_scale,
        branch_reliability_residual=config.branch_reliability_residual,
        residual_fusion_temperature_prior=config.residual_fusion_temperature_prior,
        residual_fusion_temperature_match=config.residual_fusion_temperature_match,
        topk_evidence_pool_k=config.topk_evidence_pool_k,
        reliability_pool_strength=config.reliability_pool_strength,
        use_dual_axis_evidence_encoder=config.use_dual_axis_evidence_encoder,
        use_dual_axis_residual_encoder=config.use_dual_axis_residual_encoder,
        dual_axis_residual_scale=config.dual_axis_residual_scale,
        use_candidate_guided_evidence_attention=config.use_candidate_guided_evidence_attention,
        use_candidate_attention_residual=config.use_candidate_attention_residual,
        candidate_attention_residual_scale=config.candidate_attention_residual_scale,
        use_row_column_coattention=config.use_row_column_coattention,
        use_row_column_coattention_residual=config.use_row_column_coattention_residual,
        row_column_coattention_residual_scale=config.row_column_coattention_residual_scale,
        use_evidence_token_attention=config.use_evidence_token_attention,
        use_evidence_token_attention_residual=config.use_evidence_token_attention_residual,
        evidence_token_attention_residual_scale=config.evidence_token_attention_residual_scale,
        use_support_conflict_channels=config.use_support_conflict_channels,
        use_microbe_evidence=config.use_microbe_evidence,
        use_drug_evidence=config.use_drug_evidence,
        use_genus_prior=config.use_genus_prior,
        use_bipartite_matching=config.use_bipartite_matching,
        use_sparse_selection=config.use_sparse_selection,
        use_uncertainty_calibration=config.use_uncertainty_calibration,
        use_calibrated_branch_fusion=config.use_calibrated_branch_fusion,
        use_scenario_three_source_fusion=config.use_scenario_three_source_fusion,
        use_temperature_residual_fusion=config.use_temperature_residual_fusion,
        use_prior_bias_correction=config.use_prior_bias_correction,
        use_drug_confusion_suppression=config.use_drug_confusion_suppression,
        train_interaction=train_interaction,
        microbe_neighbor_idx=microbe_neighbor_idx,
        microbe_neighbor_score=microbe_neighbor_score,
        drug_neighbor_idx=drug_neighbor_idx,
        drug_neighbor_score=drug_neighbor_score,
        genus_prior=genus_prior,
        low_rank_prior=low_rank_prior,
    ).to(device)

    train_pairs = np.asarray(train_pairs, dtype=np.int64)
    train_labels = np.asarray(train_labels, dtype=np.float32)
    if train_weights is None:
        train_weights = np.ones_like(train_labels, dtype=np.float32)
    else:
        train_weights = np.asarray(train_weights, dtype=np.float32)

    fit_pairs, fit_labels, fit_weights, val_pairs, val_labels, val_weights = stratified_train_val_split(
        train_pairs, train_labels, train_weights, config.val_ratio, config.seed
    )

    inputs = {
        'microbe_similarity': torch.tensor(microbe_similarity, dtype=torch.float32, device=device),
        'microbe_attribute': torch.tensor(microbe_attribute, dtype=torch.float32, device=device),
        'drug_similarity': torch.tensor(drug_similarity, dtype=torch.float32, device=device),
        'drug_attribute': torch.tensor(drug_attribute, dtype=torch.float32, device=device),
    }
    fit_pairs_t = torch.tensor(fit_pairs, dtype=torch.long, device=device)
    fit_labels_t = torch.tensor(fit_labels, dtype=torch.float32, device=device)
    fit_weights_t = torch.tensor(fit_weights, dtype=torch.float32, device=device)
    val_pairs_t = torch.tensor(val_pairs, dtype=torch.long, device=device)
    val_labels_t = torch.tensor(val_labels, dtype=torch.float32, device=device)
    val_weights_t = torch.tensor(val_weights, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    best_state = deepcopy(model.state_dict())
    best_val_loss = float('inf')
    stale_epochs = 0

    for _ in range(config.epochs):
        model.train()
        perm = torch.randperm(fit_pairs_t.shape[0], device=device)
        for start in range(0, fit_pairs_t.shape[0], config.batch_size):
            batch_idx = perm[start:start + config.batch_size]
            batch_pairs = fit_pairs_t[batch_idx]
            batch_labels = fit_labels_t[batch_idx]
            batch_weights = fit_weights_t[batch_idx]

            optimizer.zero_grad()
            embeddings = model.encode(inputs)
            components = model.pair_components(embeddings, batch_pairs)
            availability_scale = 1.0 + config.evidence_rich_aux_scale * components['availability_any'].detach()
            cls_loss = weighted_bce_loss(components['total_logits'], batch_labels, batch_weights)
            if config.use_bipartite_matching:
                aux_loss = (
                    config.prior_aux_weight * weighted_bce_loss(components['prior_logits'], batch_labels, batch_weights)
                    + config.match_aux_weight * weighted_bce_loss(
                        components['match_logits'],
                        batch_labels,
                        batch_weights * availability_scale,
                    )
                )
            else:
                aux_loss = config.prior_aux_weight * weighted_bce_loss(components['prior_logits'], batch_labels, batch_weights)

            if config.use_sparse_selection and config.use_bipartite_matching:
                selector_target = torch.clamp(
                    0.50 * components['support_density'].detach().unsqueeze(-1)
                    + 0.30 * components['availability_any'].detach().unsqueeze(-1)
                    + 0.20 * batch_labels.unsqueeze(-1),
                    min=0.0,
                    max=1.0,
                )
                sparse_selection_loss = (
                    torch.abs(components['selector_density'].mean() - config.selector_keep_ratio)
                    + 0.25 * F.mse_loss(components['selector_support_focus'].unsqueeze(-1), selector_target)
                )
            else:
                sparse_selection_loss = cls_loss.new_tensor(0.0)

            positive_mask = batch_labels > 0.5
            negative_mask = ~positive_mask
            if torch.any(positive_mask) and torch.any(negative_mask):
                pos_support = components['support_density'][positive_mask].mean()
                neg_support = components['support_density'][negative_mask].mean()
                pos_direct = components['direct_strength'][positive_mask].mean()
                neg_direct = components['direct_strength'][negative_mask].mean()
                support_margin_loss = F.relu(config.support_margin - (pos_support - neg_support)) + 0.5 * F.relu(
                    config.support_margin - (pos_direct - neg_direct)
                )
            else:
                support_margin_loss = cls_loss.new_tensor(0.0)

            if config.use_bipartite_matching:
                match_advantage = torch.sigmoid((components['match_logits'] - components['prior_logits']).detach()).unsqueeze(-1)
                gate_target = torch.clamp(
                    components['effective_match_gate'].detach() * 0.30
                    + components['availability_any'].detach().unsqueeze(-1) * 0.25
                    + components['cell_availability'].detach().unsqueeze(-1) * 0.25
                    + match_advantage * 0.20,
                    min=0.0,
                    max=1.0,
                )
                gate_teacher_loss = F.binary_cross_entropy(components['match_gate'], gate_target)
            else:
                gate_teacher_loss = cls_loss.new_tensor(0.0)

            if config.use_calibrated_branch_fusion and config.branch_reliability_weight > 0.0:
                prior_branch_loss = F.binary_cross_entropy_with_logits(
                    components['prior_logits'].detach(),
                    batch_labels,
                    reduction='none',
                )
                match_branch_loss = F.binary_cross_entropy_with_logits(
                    components['match_logits'].detach(),
                    batch_labels,
                    reduction='none',
                )
                branch_target = (match_branch_loss < prior_branch_loss).long()
                branch_loss_weight = batch_weights * (
                    1.0 + components['branch_disagreement'].detach()
                )
                branch_reliability_loss = F.cross_entropy(
                    components['branch_reliability_logits'],
                    branch_target,
                    reduction='none',
                )
                branch_reliability_loss = (
                    branch_reliability_loss * branch_loss_weight
                ).sum() / torch.clamp(branch_loss_weight.sum(), min=1.0)
            else:
                branch_reliability_loss = cls_loss.new_tensor(0.0)

            if config.use_scenario_three_source_fusion and config.scenario_fusion_weight > 0.0:
                prior_source_loss = F.binary_cross_entropy_with_logits(
                    components['prior_logits'].detach(),
                    batch_labels,
                    reduction='none',
                )
                match_source_loss = F.binary_cross_entropy_with_logits(
                    components['match_logits'].detach(),
                    batch_labels,
                    reduction='none',
                )
                low_rank_source_loss = F.binary_cross_entropy_with_logits(
                    components['low_rank_prior'].detach(),
                    batch_labels,
                    reduction='none',
                )
                source_losses = torch.stack([prior_source_loss, match_source_loss, low_rank_source_loss], dim=-1)
                source_target = torch.argmin(source_losses, dim=-1)
                scenario_loss_weight = batch_weights * (
                    1.0
                    + components['branch_disagreement'].detach()
                    + 0.5 * (1.0 - components['availability_any'].detach())
                )
                scenario_fusion_loss = F.cross_entropy(
                    components['scenario_fusion_logits'],
                    source_target,
                    reduction='none',
                )
                scenario_fusion_loss = (
                    scenario_fusion_loss * scenario_loss_weight
                ).sum() / torch.clamp(scenario_loss_weight.sum(), min=1.0)
            else:
                scenario_fusion_loss = cls_loss.new_tensor(0.0)

            rich_positive_mask = positive_mask & (components['availability_any'] > 0.5)
            if torch.any(rich_positive_mask):
                match_preference_loss = F.relu(
                    config.match_positive_margin - (
                        components['match_logits'][rich_positive_mask].mean() - components['prior_logits'][rich_positive_mask].mean()
                    )
                )
            else:
                match_preference_loss = cls_loss.new_tensor(0.0)

            if config.use_uncertainty_calibration:
                prediction_error = torch.abs(torch.sigmoid(components['bias_corrected_logits']).detach() - batch_labels).unsqueeze(-1)
                uncertainty_target = torch.clamp(
                    0.45 * prediction_error
                    + 0.25 * components['branch_disagreement'].detach().unsqueeze(-1)
                    + 0.15 * (1.0 - components['availability_any'].detach().unsqueeze(-1))
                    + 0.15 * (1.0 - components['support_density'].detach().unsqueeze(-1)),
                    min=0.0,
                    max=1.0,
                )
                uncertainty_loss = F.mse_loss(components['uncertainty'].unsqueeze(-1), uncertainty_target)
            else:
                uncertainty_loss = cls_loss.new_tensor(0.0)

            if config.use_prior_bias_correction:
                bias_target = torch.clamp(
                    0.45 * components['pair_degree_prior'].detach().unsqueeze(-1)
                    + 0.30 * torch.maximum(
                        components['microbe_degree_prior'].detach().unsqueeze(-1),
                        components['drug_degree_prior'].detach().unsqueeze(-1),
                    )
                    + 0.25 * components['prior_weak_evidence'].detach().unsqueeze(-1),
                    min=0.0,
                    max=1.0,
                )
                prior_bias_loss = F.mse_loss(components['prior_bias_score'].unsqueeze(-1), bias_target)
            else:
                prior_bias_loss = cls_loss.new_tensor(0.0)

            if config.use_drug_confusion_suppression and torch.any(positive_mask) and torch.any(negative_mask):
                pos_confusion = components['drug_confusion_score'][positive_mask].mean()
                neg_confusion = components['drug_confusion_score'][negative_mask].mean()
                drug_confusion_loss = F.relu(config.drug_confusion_margin - (neg_confusion - pos_confusion))
            else:
                drug_confusion_loss = cls_loss.new_tensor(0.0)

            if config.profile_consistency_weight > 0.0:
                profile_consistency_loss = model.profile_consistency_loss(
                    embeddings=embeddings,
                    pairs=batch_pairs,
                    base_logits=components['total_logits'],
                    topk=config.profile_consistency_topk,
                    temperature=config.profile_consistency_temperature,
                )
            else:
                profile_consistency_loss = cls_loss.new_tensor(0.0)

            if config.hierarchy_consistency_weight > 0.0 and config.use_genus_prior:
                hierarchy_loss = hierarchy_consistency_loss(
                    model=model,
                    embeddings=embeddings,
                    pairs=batch_pairs,
                    train_interaction=train_interaction,
                    genus_prior=genus_prior,
                    low_degree_quantile=config.hierarchy_low_degree_quantile,
                )
            else:
                hierarchy_loss = cls_loss.new_tensor(0.0)

            if config.degree_bias_weight > 0.0:
                degree_bias_loss = negative_degree_bias_loss(
                    components['total_logits'],
                    batch_labels,
                    components,
                )
            else:
                degree_bias_loss = cls_loss.new_tensor(0.0)

            if config.attribute_consistency_weight > 0.0 and config.attribute_mask_rate > 0.0:
                degraded_inputs = build_attribute_degraded_inputs(inputs, config.attribute_mask_rate)
                degraded_embeddings = model.encode(degraded_inputs)
                degraded_logits = model.logits_for_pairs(degraded_embeddings, batch_pairs)
                attribute_consistency_loss = F.mse_loss(
                    torch.sigmoid(degraded_logits),
                    torch.sigmoid(components['total_logits']).detach(),
                )
            else:
                attribute_consistency_loss = cls_loss.new_tensor(0.0)

            if (
                config.evidence_perturb_consistency_weight > 0.0
                and config.evidence_perturb_rate > 0.0
                and config.use_bipartite_matching
            ):
                perturbed_components = model.pair_components(
                    embeddings,
                    batch_pairs,
                    evidence_perturb_rate=config.evidence_perturb_rate,
                )
                if config.evidence_perturb_target == 'total':
                    perturb_source_logits = perturbed_components['total_logits']
                    base_source_logits = components['total_logits']
                else:
                    perturb_source_logits = perturbed_components['match_logits']
                    base_source_logits = components['match_logits']
                evidence_perturb_consistency_loss = F.mse_loss(
                    torch.sigmoid(perturb_source_logits),
                    torch.sigmoid(base_source_logits).detach(),
                )
            else:
                evidence_perturb_consistency_loss = cls_loss.new_tensor(0.0)

            microbe_sim = F.normalize(embeddings['microbe_similarity'], dim=-1)
            microbe_attr = F.normalize(embeddings['microbe_attribute'], dim=-1)
            drug_sim = F.normalize(embeddings['drug_similarity'], dim=-1)
            drug_attr = F.normalize(embeddings['drug_attribute'], dim=-1)
            decorrelation_loss = (microbe_sim * microbe_attr).sum(dim=-1).abs().mean() + (drug_sim * drug_attr).sum(dim=-1).abs().mean()

            loss = (
                cls_loss
                + aux_loss
                + config.support_margin_weight * support_margin_loss
                + config.gate_teacher_weight * gate_teacher_loss
                + config.match_preference_weight * match_preference_loss
                + config.decorrelation_weight * decorrelation_loss
                + config.sparse_selection_weight * sparse_selection_loss
                + config.uncertainty_weight * uncertainty_loss
                + config.prior_bias_weight * prior_bias_loss
                + config.drug_confusion_weight * drug_confusion_loss
                + config.profile_consistency_weight * profile_consistency_loss
                + config.hierarchy_consistency_weight * hierarchy_loss
                + config.degree_bias_weight * degree_bias_loss
                + config.attribute_consistency_weight * attribute_consistency_loss
                + config.evidence_perturb_consistency_weight * evidence_perturb_consistency_loss
                + config.branch_reliability_weight * branch_reliability_loss
                + config.scenario_fusion_weight * scenario_fusion_loss
            )
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_embeddings = model.encode(inputs)
            val_components = model.pair_components(val_embeddings, val_pairs_t)
            val_loss = weighted_bce_loss(val_components['total_logits'], val_labels_t, val_weights_t).item()

        if config.use_early_stopping:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= config.patience:
                    break
        else:
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model
