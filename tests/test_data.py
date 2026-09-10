import copy
import pytest
import torch
from antigenify_surface.data.splits import assign_splits, audit_splits, connected_groups
from antigenify_surface.data.manifest import validate_manifest
from antigenify_surface.data.normalization import fit_normalizer, apply_normalizer
from antigenify_surface.schema import feature_schema
from antigenify_surface.fixtures import toy_graph


def rows(n=20):
    return [dict(structure_id=f's{i}', sequence_cluster=f'c{i//2}', canonical_protein_id=f'p{i//2}') for i in range(n)]


def test_conformers_stay_together():
    data = rows()
    splits = assign_splits(data, 17)
    assert all(splits[f's{i}'] == splits[f's{i+1}'] for i in range(0,20,2))
    assert list(splits.values()).count('train') == 16
    assert assign_splits(list(reversed(data)),17) == splits


def test_transitive_canonical_union_and_gate():
    data = rows(24)
    data[2]['canonical_protein_id'] = 'p0'
    data[4]['canonical_protein_id'] = 'p1'
    assert len(connected_groups(data)) == 10
    splits = assign_splits(data)
    assert len({splits[f's{i}'] for i in range(6)}) == 1
    with pytest.raises(ValueError, match='ten'):
        assign_splits(rows(18))
    with pytest.raises(ValueError, match='unique'):
        assign_splits(rows()+[rows()[0]])


def test_audit_fraction_units_threshold_and_membership():
    data = rows()
    splits = assign_splits(data)
    first = next(k for k,v in splits.items() if v=='train')
    second = next(k for k,v in splits.items() if v=='test')
    hit = dict(query=first,target=second,fident=.30,qcov=.80,tcov=.80)
    with pytest.raises(ValueError, match='cross-split'):
        audit_splits(data,splits,[hit])
    audit_splits(data,splits,[dict(hit,tcov=.79)])
    with pytest.raises(ValueError, match='fraction'):
        audit_splits(data,splits,[dict(hit,fident=30)])
    with pytest.raises(ValueError, match='membership'):
        audit_splits(data,dict(splits,extra='train'),[])


def test_manifest_required_hash_and_sequence():
    with pytest.raises(ValueError, match='missing'):
        validate_manifest(rows())
    row = dict(structure_id='s',accession='1ABC',chain='A',sequence='ACDE',canonical_protein_id='p',sequence_cluster='c',structure_hash='a'*64,graph_path='g.pt',source_url='https://example.org/g',access_date='2026-09-10',license_note='CC0',preparation_hash='b'*64)
    validate_manifest([row])
    with pytest.raises(ValueError, match='sequence'):
        validate_manifest([dict(row,sequence='AC(D)')])


def graph(seed, split):
    g = toy_graph(seed)
    g.split = split
    return g


def test_train_only_and_shared_target_stats_missing_and_constant():
    train, validation = graph(1,'train'), graph(2,'validation')
    train.x[:,32] = 7
    train.target_valid[0,0] = False
    train.x[0,65] = 0
    train.y[0,0] = float('nan')
    train.x[0,60] = 0
    schema = feature_schema()
    stats = fit_normalizer([train,validation],schema)
    validation.x[:,:65] = 1e20
    validation.y[:] = 1e20
    assert fit_normalizer([train,validation],schema) == stats
    assert stats['training_membership'] == [train.structure_id]
    normalized = apply_normalizer(train,stats,schema)
    assert normalized.y[0,0] == normalized.x[0,60] == 0
    assert torch.equal(normalized.y,normalized.x[:,60:65])
    assert torch.equal(normalized.x[:,:32],train.x[:,:32])
    assert torch.all(normalized.x[:,32] == 0)
    assert stats['upstream']['32']['scale'] == 1
    assert stats['upstream']['41'] != stats['targets']['3']
    assert torch.isnan(train.y[0,0])


def test_normalizer_rejects_all_missing_and_unassigned():
    g = graph(3,'train')
    g.target_valid[:,0] = False
    g.x[:,65] = 0
    with pytest.raises(ValueError, match='all-missing'):
        fit_normalizer([g],feature_schema())
    with pytest.raises(ValueError, match='split'):
        fit_normalizer([toy_graph()],feature_schema())


def test_alignment_union_transitive_and_invalid_fraction():
    from antigenify_surface.data.splits import cluster_alignments
    data=rows(20)
    hits=[dict(query='s0',target='s2',fident=.5,qcov=.9,tcov=.9),dict(query='s2',target='s4',fident=.4,qcov=.8,tcov=.8)]
    clustered=cluster_alignments(data,hits)
    assert len(connected_groups(clustered))==8
    assert data[0]['sequence_cluster']=='c0'
    with pytest.raises(ValueError,match='fraction'):
        cluster_alignments(data,[dict(hits[0],fident=50)])
