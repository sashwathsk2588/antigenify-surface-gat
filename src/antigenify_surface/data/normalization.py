"""Fit only explicit training members; share target and appended descriptor scales."""
import hashlib
import json
import torch
from antigenify_surface.schema import feature_schema, validate_graph


def _hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _check_schema(schema):
    if schema != feature_schema():
        raise ValueError('normalizer requires the exact supported feature schema')


def _moments(values):
    values = values.double()
    if not len(values):
        raise ValueError('all-missing training target family')
    if not torch.isfinite(values).all():
        raise ValueError('nonfinite observed training values')
    mean, std = values.mean().item(),values.std(unbiased=False).item()
    return dict(mean=mean,scale=std if std>1e-8 else 1.,count=len(values))


def fit_normalizer(graphs, schema):
    _check_schema(schema)
    if any(getattr(g,'split',None) not in {'train','validation','test'} for g in graphs):
        raise ValueError('all graphs need explicit split labels')
    train = sorted((g for g in graphs if g.split=='train'),key=lambda g:g.structure_id)
    if not train:
        raise ValueError('no training graphs')
    ids = [g.structure_id for g in train]
    if len(set(ids)) != len(ids):
        raise ValueError('training membership must be unique')
    for g in train:
        validate_graph(g)
        if getattr(g,'normalizer_hash',None):
            raise ValueError('cannot fit already normalized graphs')
        if not torch.equal(g.x[:,60:65][g.target_valid],g.y[g.target_valid]):
            raise ValueError('unmasked descriptors and targets must match')
        if g.x[:,70:75].any():
            raise ValueError('fit requires uncorrupted graphs')
    upstream = {str(c['index']):_moments(torch.cat([g.x[:,c['index']].cpu() for g in train]))
                for c in schema['upstream'] if c['kind']=='continuous'}
    targets = {str(j):_moments(torch.cat([g.y[:,j][g.target_valid[:,j]].cpu() for g in train])) for j in range(5)}
    membership = [dict(structure_id=g.structure_id,feature_hash=g.feature_hash,
                       values_sha256=hashlib.sha256(g.x.cpu().contiguous().numpy().tobytes()+g.target_valid.cpu().contiguous().numpy().tobytes()).hexdigest()) for g in train]
    stats = dict(version=1,schema_hash=_hash(schema),training_membership=ids,training_records=membership,
                 training_hash=_hash(membership),upstream=upstream,targets=targets,
                 target_x_indices=[c['index'] for c in schema['descriptors']])
    stats['normalizer_hash'] = _hash(stats)
    return stats


def apply_normalizer(g, stats, schema):
    _check_schema(schema)
    validate_graph(g)
    if stats['schema_hash'] != _hash(schema) or stats['normalizer_hash'] != _hash({k:v for k,v in stats.items() if k!='normalizer_hash'}):
        raise ValueError('normalizer schema/hash mismatch')
    if getattr(g,'normalizer_hash',None) or g.x[:,70:75].any():
        raise ValueError('apply normalization once, before corruption')
    out = g.clone()
    for key,m in stats['upstream'].items():
        j=int(key)
        out.x[:,j] = (out.x[:,j]-m['mean'])/m['scale']
    for key,m in stats['targets'].items():
        j=int(key)
        observed=out.target_valid[:,j]
        out.y[:,j] = torch.where(observed,(out.y[:,j]-m['mean'])/m['scale'],0.)
        out.x[:,stats['target_x_indices'][j]] = out.y[:,j]
    out.normalizer_hash = stats['normalizer_hash']
    validate_graph(out)
    return out
