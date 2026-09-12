"""Replay the strict modest corpus preparation. Run with PYTHONPATH=src .venv/bin/python."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import torch
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from antigenify_surface.data.corpus import entity_metadata, select_chain_model, candidate_selection
from antigenify_surface.preparation.raw import prepare_with_descriptors
from antigenify_surface.preparation.runner import file_record
from antigenify_surface.preparation.legacy_features import legacy_features, _parse_mol2
from antigenify_surface.descriptors.bundle import compute_descriptors, heavy_atom_view
from antigenify_surface.graph import bind_legacy_features, build_graph


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',type=Path,required=True)
    parser.add_argument('--resume',action='store_true',help='Reuse hash-matching recorded candidates; append new acquired pairs')
    parser.add_argument('--storage',type=Path,default=Path('data/corpus-pilot'))
    parser.add_argument('--report',type=Path,default=Path('reports/corpus-pilot'))
    parser.add_argument('--provider',required=True)
    parser.add_argument('--msms',required=True)
    args=parser.parse_args()
    storage=args.storage.resolve(); report=args.report.resolve()
    config=json.loads(Path('configs/preparation.json').read_text())
    config.update(provider_environment=args.provider,msms_executable=args.msms,timeout_seconds=60,msms_timeout_seconds=60,apbs_timeout_seconds=60)
    if args.resume and (report/'config.json').exists() and json.loads((report/'config.json').read_text())!=config:
        raise ValueError('resume requires identical provider config')
    if not args.resume and (report/'eligibility.json').exists():
        raise ValueError('existing eligibility report requires --resume or a new --report directory')
    save(report/'config.json',config)
    acquisition=json.loads((args.sources/'acquisition.json').read_text())
    ledger={e['file']:e for e in acquisition['files']}
    if args.resume and (report/'acquisition.json').exists():
        prior=json.loads((report/'acquisition.json').read_text())
        merged={e['file']:e for e in prior['files']}
        for name,entry in ledger.items():
            if name in merged and merged[name]['sha256']!=entry['sha256']:
                raise ValueError('cannot replace acquired sources within a release')
            merged[name]=entry
        selections=dict(prior.get('selections',{}))
        for accession,selection in acquisition.get('selections',{}).items():
            if accession in selections and selections[accession]!=selection:
                raise ValueError('cannot replace frozen author chain/model selection')
            selections[accession]=selection
        acquisition=dict(acquisition,files=list(merged.values()),selections=selections)
    save(report/'acquisition.json',acquisition)
    candidates=json.loads((report/'eligibility.json').read_text()) if args.resume and (report/'eligibility.json').exists() else []
    previous={r['structure_id']:r for r in candidates}
    for filename in sorted(f for f in ledger if f.endswith('.pdb')):
        accession=filename[:-4]
        chain,model=candidate_selection(acquisition,accession)
        sid=accession+'_'+chain
        if sid in previous:
            prior=previous[sid]
            if prior['source_hash']!=ledger[filename]['sha256']:
                raise ValueError('resume source hash mismatch')
            if prior['status']=='eligible' and file_record(prior['graph_path'])!=prior['graph']:
                raise ValueError('resume graph hash mismatch')
            print(json.dumps(dict(structure_id=sid,status='reused',previous_status=prior['status'])),flush=True)
            continue
        state=dict(structure_id=sid,accession=accession,chain=chain,status='excluded',stage='source',source_hash=ledger[filename]['sha256'])
        started=time.monotonic()
        try:
            for ext in ('.pdb','.cif'):
                src=args.sources/(accession+ext)
                if file_record(src)['sha256']!=ledger[accession+ext]['sha256']:
                    raise ValueError('acquisition hash mismatch')
                dest=storage/'raw'/src.name
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(src,dest)
            cif=MMCIF2Dict(str(storage/'raw'/(accession+'.cif')))
            state.update(entity_metadata(cif,accession,chain))
            state['stage']='cleanup'
            work=storage/'work'/sid
            clean=work/'selected.pdb'
            cleanup=select_chain_model(storage/'raw'/filename,clean,chain,model)
            save(work/'cleanup.json',cleanup)
            state['cleanup']=file_record(work/'cleanup.json')
            state['selected_source']=file_record(clean)
            state['stage']='strict_provider'
            atoms,manifest=prepare_with_descriptors(clean,work,config)
            state['provider_manifest']=file_record(manifest)
            state['stage']='legacy_features'
            legacy,schema=legacy_features(Path(atoms.provenance['mol2']),atoms)
            state['stage']='descriptor_binding'
            values,valid,metadata=compute_descriptors(atoms,manifest.parent.parent,dict(config,descriptor_artifacts=str(manifest)))
            heavy=heavy_atom_view(atoms)
            if metadata['atom_ids']!=heavy.ids:
                raise ValueError('descriptor stable IDs do not match heavy view')
            heavy.provenance['structure_id']=sid
            bound,legacy=bind_legacy_features(heavy,legacy,schema)
            molrows,molbonds=_parse_mol2(Path(atoms.provenance['mol2']))
            bridge={r['mol2_atom_id']:r['prepared_stable_id'] for r in atoms.provenance['mol2_identity_mapping']}
            positions={s:i for i,s in enumerate(bound.ids)}
            bonds={}
            for a,b,kind in molbonds:
                left,right=bridge[molrows[a]['mol2_id']],bridge[molrows[b]['mol2_id']]
                if left in positions and right in positions:
                    bonds[tuple(sorted((positions[left],positions[right]))) ]={'1':0,'2':1,'ar':2,'am':3}.get(kind,4)
            state['stage']='build_graph'
            graph=build_graph(bound,legacy,values,valid,bonds,metadata['cache_key'])
            graph_path=storage/'graphs'/(sid+'.pt')
            graph_path.parent.mkdir(parents=True,exist_ok=True)
            torch.save(graph,graph_path)
            state.update(status='eligible',stage='complete',graph=file_record(graph_path),node_count=graph.num_nodes,
                         valid_counts=graph.target_valid.sum(0).tolist(),structure_hash=ledger[filename]['sha256'],
                         preparation_hash=json.loads(manifest.read_text())['prepared_digest'],graph_path=str(graph_path),
                         source_url=ledger[filename]['url'],access_date=ledger[filename]['local_write_time_utc'][:10],
                         license_note='PDB archive coordinate data: CC0-1.0; attribute depositors; no warranty')
        except Exception as error:
            state.update(error_type=type(error).__name__,reason=str(error))
            statuses=list((storage/'work'/sid).glob('prepare-*/status.json'))
            if statuses:
                state['provider_status']=json.loads(max(statuses,key=lambda p:p.stat().st_mtime).read_text())
        state['elapsed_seconds']=round(time.monotonic()-started,3)
        candidates.append(state)
        save(report/'eligibility.json',candidates)
        print(json.dumps({k:state.get(k) for k in ('structure_id','status','stage','node_count','reason','elapsed_seconds')}),flush=True)
    return 0

if __name__=='__main__':
    sys.exit(main())
