"""Connected canonical-protein/sequence groups and fraction-unit leakage audit."""
import math
import random


def connected_groups(rows):
    ids = [r['structure_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('structure IDs must be unique')
    parent = {i:i for i in ids}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for field in ('canonical_protein_id','sequence_cluster'):
        seen = {}
        for row in rows:
            value = row.get(field)
            if not isinstance(value,str) or not value:
                raise ValueError(f'{field} must be nonempty')
            i = row['structure_id']
            if value in seen:
                a,b = root(i),root(seen[value])
                parent[max(a,b)] = min(a,b)
            seen[value] = i
    groups = {}
    for i in sorted(ids):
        groups.setdefault(root(i),[]).append(i)
    return sorted(groups.values())


def assign_splits(rows, seed=17):
    groups = connected_groups(rows)
    if len(groups) < 10:
        raise ValueError('benchmark requires at least ten connected eligible groups')
    random.Random(seed).shuffle(groups)
    train, val = math.floor(.8*len(groups)), math.floor(.1*len(groups))
    return {i: ('train' if k < train else 'validation' if k < train+val else 'test')
            for k,group in enumerate(groups) for i in group}


def audit_splits(rows, splits, cross_hits):
    ids = {r['structure_id'] for r in rows}
    if set(splits) != ids or set(splits.values()) - {'train','validation','test'}:
        raise ValueError('split membership must exactly match rows with valid labels')
    for group in connected_groups(rows):
        if len({splits[i] for i in group}) != 1:
            raise ValueError('connected group crosses splits')
    for hit in cross_hits:
        q,t = hit['query'],hit['target']
        if q not in ids or t not in ids:
            raise ValueError('alignment membership differs from rows')
        values = [hit[k] for k in ('fident','qcov','tcov')]
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError('alignment identity and coverage must be fractions in [0,1]')
        if values[0] >= .30 and min(values[1:]) >= .80 and splits[q] != splits[t]:
            raise ValueError(f'cross-split alignment: {q} / {t}')


def cluster_alignments(rows, hits):
    """Union qualifying alignments with existing groups, never dropping canonical unions."""
    from copy import deepcopy
    out=deepcopy(rows)
    # Validate the alignment table using one temporary split; this is validation,
    # not an assignment or a benchmark-gate bypass.
    audit_splits(out,{r['structure_id']:'train' for r in out},hits)
    groups=connected_groups(out)
    membership={i:group[0] for group in groups for i in group}
    for hit in hits:
        if hit['fident']>=.30 and hit['qcov']>=.80 and hit['tcov']>=.80:
            a,b=membership[hit['query']],membership[hit['target']]
            for i in membership:
                if membership[i] in {a,b}:
                    membership[i]=min(a,b)
    for r in out:
        r['sequence_cluster']='component:'+membership[r['structure_id']]
    return out
