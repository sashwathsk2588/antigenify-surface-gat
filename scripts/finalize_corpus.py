"""Validate artifacts, union sequence hits, and freeze a release only above the gate."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from antigenify_surface.data.manifest import validate_manifest
from antigenify_surface.data.splits import cluster_alignments, connected_groups, assign_splits, audit_splits
from antigenify_surface.data.normalization import fit_normalizer
from antigenify_surface.schema import feature_schema, validate_graph
from antigenify_surface.preparation.runner import file_record


def save(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,default=Path('reports/corpus-pilot'))
    p.add_argument('--release-id',default='original18-2026-09-10')
    a=p.parse_args(); report=a.report.resolve()
    states=json.loads((report/'eligibility.json').read_text())
    hits=json.loads((report/'alignments.json').read_text())
    rows=[]; graphs=[]
    for r in states:
        if r['status']!='eligible': continue
        if file_record(r['graph_path'])!=r['graph']: raise ValueError('saved graph hash mismatch')
        # Locally generated, hash-verified PyG files only; never load untrusted .pt.
        g=torch.load(r['graph_path'],weights_only=False,map_location='cpu')
        validate_graph(g)
        if g.structure_id!=r['structure_id']: raise ValueError('graph identity mismatch')
        graphs.append(g)
        rows.append({k:v for k,v in dict(r,sequence_cluster=r['structure_id']).items() if k not in {'status','stage','elapsed_seconds'}})
    ids={r['structure_id'] for r in rows}
    selected_hits=[h for h in hits if h['query'] in ids and h['target'] in ids]
    rows=cluster_alignments(rows,selected_hits)
    validate_manifest(rows)
    save(report/'eligible-manifest.json',rows)
    save(report/'exclusions.json',[r for r in states if r['status']!='eligible'])
    groups=connected_groups(rows)
    release=dict(release_id=a.release_id,status='blocked',benchmark_eligible=False,seed=17,eligible_membership=sorted(ids),connected_groups=groups,eligible_count=len(rows),connected_group_count=len(groups),required_groups=10,manifest=file_record(report/'eligible-manifest.json'),alignments=file_record(report/'alignments.json'),exclusions=file_record(report/'exclusions.json'),graph_records=[r['graph'] for r in rows],normalizer=None,splits=None)
    if len(groups)<10:
        release['reason']='fewer than ten connected eligible groups; no benchmark split or normalizer created'
        save(report/'release.json',release)
        print(json.dumps(release),flush=True)
        return 2
    splits=assign_splits(rows,17)
    audit_splits(rows,splits,selected_hits)
    save(report/'splits.json',splits)
    for g in graphs:g.split=splits[g.structure_id]
    normalizer=fit_normalizer(graphs,feature_schema())
    save(report/'normalizer.json',normalizer)
    release.update(status='frozen',benchmark_eligible=True,splits=file_record(report/'splits.json'),normalizer=file_record(report/'normalizer.json'))
    save(report/'release.json',release)
    print(json.dumps(release),flush=True)
    return 0

if __name__=='__main__':
    raise SystemExit(main())
