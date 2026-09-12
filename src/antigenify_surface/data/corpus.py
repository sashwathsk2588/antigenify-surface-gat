"""Conservative isolated-chain source selection; no chemical repair or H stripping."""
import hashlib
import math
import re


def entity_metadata(cif, accession, chain):
    entities=cif['_entity_poly.entity_id']
    matches=[i for i,chains in enumerate(cif['_entity_poly.pdbx_strand_id']) if chain in chains.split(',')]
    if len(matches)!=1:
        raise ValueError('author chain must identify exactly one polymer entity')
    i=matches[0]; entity=entities[i]
    if cif['_entity_poly.type'][i]!='polypeptide(L)':
        raise ValueError('selected entity is not an L polypeptide')
    sequence=''.join(cif['_entity_poly.pdbx_seq_one_letter_code_can'][i].split())
    if not re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+',sequence):
        raise ValueError('unsupported entity sequence')
    labels=sorted({label for auth,label,e in zip(cif['_atom_site.auth_asym_id'],cif['_atom_site.label_asym_id'],cif['_atom_site.label_entity_id'],strict=True) if auth==chain and e==entity})
    if not labels:
        raise ValueError('selected author chain has no coordinate namespace mapping')
    refs=sorted({acc for ent,db,acc in zip(cif.get('_struct_ref.entity_id',[]),cif.get('_struct_ref.db_name',[]),cif.get('_struct_ref.pdbx_db_accession',[]),strict=True) if ent==entity and db=='UNP' and acc not in {'.','?'}})
    if len(refs)>1:
        raise ValueError('multiple canonical protein references require explicit entity-level union')
    return dict(entity_id=entity,auth_asym_id=chain,label_asym_ids=labels,sequence=sequence,
                sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest(),
                canonical_protein_id='UniProt:'+refs[0] if refs else f'PDB:{accession}:entity:{entity}',
                canonical_reference_source='acquired mmCIF _struct_ref',
                revision_dates=cif.get('_pdbx_audit_revision_history.revision_date',[]),
                citation_dois=[v for v in cif.get('_citation.pdbx_database_id_DOI',[]) if v not in {'.','?'}],
                citation_pubmed_ids=[v for v in cif.get('_citation.pdbx_database_id_PubMed',[]) if v not in {'.','?'}],
                entry_doi=f'10.2210/pdb{accession.lower()}/pdb')


def select_chain_model(source,destination,chain,model=1):
    selected=[]; dropped=[]; explicit_h=0; current=1
    for lineno,line in enumerate(source.read_text().splitlines(),1):
        record=line[:6].strip()
        if record=='MODEL':
            current=int(line[10:14]); continue
        if record not in {'ATOM','HETATM'}:
            continue
        reason=None
        if current!=model:
            reason='other_model'
        elif record=='HETATM':
            if line[17:20].strip() not in {'HOH','WAT','DOD'}:
                raise ValueError(f'unsupported HETATM in selected model: {line[17:20].strip()} (line {lineno})')
            reason='water'
        elif line[21:22].strip()!=chain:
            reason='other_chain'
        if reason:
            dropped.append(dict(line=lineno,reason=reason,record=line)); continue
        occupancy=float(line[54:60])
        if not math.isfinite(occupancy) or not 0<=occupancy<=1:
            raise ValueError('invalid source occupancy')
        explicit_h+=line[76:78].strip()=='H'
        selected.append(line)
    if not selected:
        raise ValueError('empty selected chain/model')
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text('\n'.join(selected)+'\nTER\nEND\n')
    return dict(policy='isolated author chain, model 1; water removed; nonwater HETATM rejected; explicit H retained; strict adapter resolves altLocs',model=model,chain_namespace='auth_asym_id',chain=chain,selected_atom_records=len(selected),explicit_hydrogens_retained=explicit_h,discarded_records=dropped)


def candidate_selection(acquisition, accession):
    """Resolve a frozen author-chain/model choice without accession exceptions."""
    entry=acquisition.get('selections',{}).get(accession)
    if not isinstance(entry,dict):
        raise ValueError(f'{accession} requires an explicit selection in acquisition.selections')
    chain=entry.get('auth_asym_id')
    if not isinstance(chain,str) or not chain or len(chain)!=1:
        raise ValueError('selection requires a one-character auth_asym_id for legacy PDB')
    model=entry.get('model')
    if isinstance(model,bool) or model!=1:
        raise ValueError('pilot selection requires model 1')
    return chain,model


def parse_alignment(line):
    """Validate MMseqs fraction units and recover exact ratios from integer counts."""
    q,t,identity,qcov,tcov,nident,length,qlen,tlen,evalue,qs,qe,ts,te=line.split('\t')
    hit=dict(query=q,target=t,nident=int(nident),alnlen=int(length),qlen=int(qlen),tlen=int(tlen),evalue=float(evalue),qstart=int(qs),qend=int(qe),tstart=int(ts),tend=int(te))
    if not 1<=hit['qstart']<=hit['qend']<=hit['qlen'] or not 1<=hit['tstart']<=hit['tend']<=hit['tlen'] or not 0<=hit['nident']<=hit['alnlen'] or hit['alnlen']<1:
        raise ValueError('invalid amino-acid alignment counts')
    exact=[hit['nident']/hit['alnlen'],(hit['qend']-hit['qstart']+1)/hit['qlen'],(hit['tend']-hit['tstart']+1)/hit['tlen']]
    for key,printed,value in zip(('fident','qcov','tcov'),(identity,qcov,tcov),exact,strict=True):
        fraction=float(printed)
        if not math.isfinite(fraction) or not 0<=fraction<=1:
            raise ValueError('alignment values must be fractions')
        if abs(fraction-value)>.0011:
            raise ValueError('printed fraction inconsistent with exact alignment counts')
        hit[key]=value
        hit[key+'_printed']=fraction
    return hit
