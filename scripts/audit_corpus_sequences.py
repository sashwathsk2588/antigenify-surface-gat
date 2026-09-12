"""Freeze acquired entity sequences and exhaustive fraction-unit MMseqs alignments."""
import argparse
import json
from pathlib import Path
import subprocess
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from antigenify_surface.data.corpus import entity_metadata, candidate_selection, parse_alignment
from antigenify_surface.preparation.runner import file_record

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--raw',type=Path,default=Path('data/corpus-pilot/raw'))
p.add_argument('--sources',type=Path,required=True,help='Directory containing the merged acquisition.json ledger')
p.add_argument('--report',type=Path,default=Path('reports/corpus-pilot'))
p.add_argument('--mmseqs',required=True)
a=p.parse_args(); a.report.mkdir(parents=True,exist_ok=True)
rows=[]
ledger=json.loads((a.sources/'acquisition.json').read_text())
for f in sorted(e['file'] for e in ledger['files'] if e['file'].endswith('.cif')):
    accession=f[:-4];chain,model=candidate_selection(ledger,accession)
    source=a.raw/f
    if not source.is_file(): source=a.sources/f
    expected=next(e['sha256'] for e in ledger['files'] if e['file']==f)
    if file_record(source)['sha256']!=expected: raise ValueError('source hash mismatch')
    rows.append(dict(structure_id=accession+'_'+chain,source=file_record(source),**entity_metadata(MMCIF2Dict(str(source)),accession,chain)))
fasta=(a.report/'sequences.fasta').resolve()
fasta.write_text(''.join('>'+r['structure_id']+'\n'+r['sequence']+'\n' for r in rows))
(a.report/'sequence-metadata.json').write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n')
output=(a.report/'all-pairs.tsv').resolve()
argv=[a.mmseqs,'easy-search',str(fasta),str(fasta),str(output),str((a.report/'mmseqs-tmp').resolve()),'--search-type','1','--prefilter-mode','2','--alignment-mode','3','-a','1','--min-seq-id','0','-c','0','--cov-mode','0','--seq-id-mode','0','-e','1000000000','--max-seqs',str(len(rows)**2),'--max-accept','2147483647','--max-rejected','2147483647','--mask','0','--threads','1','--format-output','query,target,fident,qcov,tcov,nident,alnlen,qlen,tlen,evalue,qstart,qend,tstart,tend']
version=subprocess.run([a.mmseqs,'version'],capture_output=True,text=True,timeout=60,check=True)
result=subprocess.run(argv,capture_output=True,text=True,timeout=60)
(a.report/'mmseqs.stdout.txt').write_text(result.stdout)
(a.report/'mmseqs.stderr.txt').write_text(result.stderr)
record=dict(argv=argv,version=version.stdout.strip(),executable=file_record(a.mmseqs),returncode=result.returncode,fasta=file_record(fasta),criteria=dict(identity=.30,qcov=.80,tcov=.80,units='fraction',alignment_mode=3,cov_mode=0),timeout_seconds=60)
if result.returncode==0:
    hits=[]
    for line in output.read_text().splitlines():
        hit=parse_alignment(line)
        hits.append(hit)
    if len(hits)!=len(rows)**2 or len({(h['query'],h['target']) for h in hits})!=len(rows)**2:
        raise ValueError('no-filter audit did not return every ordered pair')
    self_hits=[h for h in hits if h['query']==h['target']]
    if len(self_hits)!=len(rows) or any(h['fident']!=1 or h['qcov']!=1 or h['tcov']!=1 for h in self_hits): raise ValueError('self-alignment fraction-unit verification failed')
    (a.report/'alignments.json').write_text(json.dumps(hits,indent=2,sort_keys=True)+'\n')
    record.update(output=file_record(output),hit_count=len(hits),verified_self_alignments=len(self_hits))
(a.report/'sequence-audit-command.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
print(json.dumps(record),flush=True)
if result.returncode: raise SystemExit(result.returncode)
