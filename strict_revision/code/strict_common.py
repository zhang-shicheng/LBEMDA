"""Shared, audited utilities for revision experiments (2026-10-29).

The production model is not edited. A local subclass supplies explicit fusion
variants; the original trainer receives a precomputed fit/validation split.
"""
import hashlib
import importlib.util
import inspect
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'artifacts'
REPO = ROOT / 'implementation'
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location('revision_main', REPO / 'scripts/helpers.py')
main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main)
import src.train.lbemda as mm
from src.eval.metrics import compute_metrics
from src.train.negative_sampling import sample_conflict_negatives, build_conflict_weights

torch.set_num_threads(4)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')




def features(graph):
    result = []
    with threadpool_limits(limits=4):
        for profiles in (graph, graph.T):
            p = profiles.astype(np.float64)
            norm = (p*p).sum(1)
            gamma = 1 / max(float(norm.mean()), 1e-12)
            k = np.exp(-gamma * np.maximum(norm[:, None]+norm[None, :]-2*p@p.T, 0))
            transition = k / k.sum(1, keepdims=True)
            rwr = .9 * np.linalg.solve(np.eye(len(k))-.1*transition, np.eye(len(k)))
            result.extend([k.astype(np.float32), np.sort(rwr, axis=1)[:, ::-1].copy().astype(np.float32)])
    return result


def gip_prior(graph, ms, ds):
    score = (ms@graph+graph@ds) / (ms.sum(1)[:, None]+ds.sum(0)[None, :]+1e-9)
    score = np.clip(score, 1e-5, 1-1e-5)
    return np.log(score/(1-score)).astype(np.float32)






class FlatEvidenceMLP(torch.nn.Module):
    def __init__(self, channels, width, height, output, dropout):
        super().__init__()
        self.net=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(channels*width*height,32),
            torch.nn.ReLU(),torch.nn.Dropout(dropout),torch.nn.Linear(32,output),torch.nn.ReLU())

    def forward(self, tensor):
        return self.net(tensor)[:,:,None,None]


def model_class(variant='gated', encoder='cnn'):
    src = textwrap.dedent(inspect.getsource(mm.LocalBipartiteMatchTower.pair_components))
    anchor = '    prior_mix_logits = self._apply_prior_branch_dropout(prior_logits)'
    assert src.count(anchor) == 1
    overrides = {'prior': 'torch.zeros_like(availability_any)',
                 'local': 'torch.ones_like(availability_any)',
                 'fixed': '0.5 * availability_any'}
    if variant in overrides:
        src = src.replace(anchor, '    effective_match_gate = '+overrides[variant]+'\n'+anchor)
    ns = dict(vars(mm))
    exec(compile(src, '<revision_fusion_'+variant+'>', 'exec'), ns)
    def initialize(self,*args,**kwargs):
        mm.LocalBipartiteMatchTower.__init__(self,*args,**kwargs)
        channels=self.map_encoder[0].in_channels
        output=self.map_encoder[0].out_channels
        if encoder=='mlp':
            self.map_encoder=FlatEvidenceMLP(channels,self.microbe_neighbor_idx.shape[1],
                self.drug_neighbor_idx.shape[1],output,kwargs['dropout'])
        elif encoder=='deepsets':
            self.map_encoder=torch.nn.Sequential(torch.nn.Conv2d(channels,output,1),torch.nn.ReLU(),
                torch.nn.Dropout2d(kwargs['dropout']),torch.nn.Conv2d(output,output,1),torch.nn.ReLU())
    return type('RevisionTower', (mm.LocalBipartiteMatchTower,), {'pair_components': ns['pair_components'],'__init__':initialize})


def train(data, config, variant='gated', encoder='cnn'):
    cfg = {k:v for k,v in config.items() if k in mm.LocalBipartiteMatchConfig.__dataclass_fields__}
    if variant != 'gated':
        cfg['gate_teacher_weight'] = 0.
    if variant in ('prior', 'local'):
        cfg['match_preference_weight'] = 0.
        cfg['prior_branch_dropout'] = 0.
    if variant == 'prior':
        cfg['use_bipartite_matching'] = False
    if variant == 'local':
        cfg['prior_aux_weight'] = 0.
    source = inspect.getsource(mm.train_local_bipartite_match_tower)
    if not cfg.get('use_early_stopping',True):
        # Final fitting has no validation-based selection. Avoid a redundant
        # unbatched pass over all training pairs, which also wastes GPU memory.
        block = '''        model.eval()
        with torch.no_grad():
            val_embeddings = model.encode(inputs)
            val_components = model.pair_components(val_embeddings, val_pairs_t)
            val_loss = weighted_bce_loss(val_components['total_logits'], val_labels_t, val_weights_t).item()
'''
        assert source.count(block)==1
        source=source.replace(block,"        val_loss = float(cls_loss.detach().item())\n")
    assert source.count('    for _ in range(config.epochs):') == 1
    source = source.replace('    for _ in range(config.epochs):', '    audit_trace=[]\n    for _ in range(config.epochs):')
    source = source.replace('        if config.use_early_stopping:\n', '        audit_trace.append(float(val_loss))\n        if config.use_early_stopping:\n')
    source = source.replace('    return model\n', '    model.audit_trace=audit_trace\n    return model\n')
    ns = dict(vars(mm))
    ns['LocalBipartiteMatchTower'] = model_class(variant,encoder)
    ns['stratified_train_val_split'] = lambda *a, **kw: (data['fit'], data['fit_y'], data['fw'], data['val'], data['val_y'], data['vw'])
    exec(compile(source, '<revision_trainer>', 'exec'), ns)
    model = ns['train_local_bipartite_match_tower'](
        train_pairs=data['fit'], train_labels=data['fit_y'], train_weights=data['fw'],
        microbe_similarity=data['ms'], microbe_attribute=data['mf'], drug_similarity=data['ds'], drug_attribute=data['df'],
        train_interaction=data['graph'], microbe_neighbor_idx=data['mn'], microbe_neighbor_score=data['mw'],
        drug_neighbor_idx=data['dn'], drug_neighbor_score=data['dw'], genus_prior=data['genus'], low_rank_prior=data['low'],
        config=mm.LocalBipartiteMatchConfig(**cfg))
    return model, cfg


def inputs(data, device='cuda'):
    return {name: torch.as_tensor(data[key], dtype=torch.float32, device=device)
            for name,key in [('microbe_similarity','ms'),('microbe_attribute','mf'),('drug_similarity','ds'),('drug_attribute','df')]}


def predict(model, data, pairs, batch=512):
    model.eval()
    outputs = {k:[] for k in ('total_logits','prior_logits','match_logits','effective_match_gate','branch_disagreement')}
    with torch.no_grad():
        emb = model.encode(inputs(data, device=str(next(model.parameters()).device)))
        for start in range(0, len(pairs), batch):
            c = model.pair_components(emb, torch.as_tensor(pairs[start:start+batch], dtype=torch.long, device=next(model.parameters()).device))
            for k in outputs:
                outputs[k].append(c[k].reshape(-1).cpu().numpy())
    return {k:np.concatenate(v).astype(float) for k,v in outputs.items()}


def probabilities(logits):
    return 1/(1+np.exp(-np.clip(logits, -700, 700)))


def restore(data, config, checkpoint, variant='gated'):
    """Build the original architecture without allocating optimizer state."""
    source = inspect.getsource(mm.train_local_bipartite_match_tower)
    source = source[:source.index('    train_pairs = np.asarray')]+'    return model\n'
    ns = dict(vars(mm))
    ns['LocalBipartiteMatchTower'] = model_class(variant)
    exec(compile(source, '<revision_model_restore>', 'exec'), ns)
    cfg={k:v for k,v in config.items() if k in mm.LocalBipartiteMatchConfig.__dataclass_fields__}
    model=ns['train_local_bipartite_match_tower'](
        train_pairs=data['fit'],train_labels=data['fit_y'],microbe_similarity=data['ms'],
        microbe_attribute=data['mf'],drug_similarity=data['ds'],drug_attribute=data['df'],
        train_interaction=data['graph'],microbe_neighbor_idx=data['mn'],microbe_neighbor_score=data['mw'],
        drug_neighbor_idx=data['dn'],drug_neighbor_score=data['dw'],genus_prior=data['genus'],
        low_rank_prior=data['low'],config=mm.LocalBipartiteMatchConfig(**cfg))
    model.load_state_dict(torch.load(checkpoint, map_location=cfg['device'], weights_only=True))
    model.eval()
    return model


def metrics(labels, logits):
    # Float64 sigmoid avoids float32 saturation introducing ranking ties.
    return compute_metrics(labels, probabilities(logits))
