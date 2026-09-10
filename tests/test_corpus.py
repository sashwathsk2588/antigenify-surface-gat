from pathlib import Path
import pytest
from antigenify_surface.data.corpus import select_chain_model, entity_metadata


def test_select_model_chain_keeps_hydrogen_and_heterogen_accounting(tmp_path):
    source=tmp_path/'source.pdb'; dest=tmp_path/'clean.pdb'
    def atom(record,serial,chain,element,res='ALA'):
        return f'{record:6s}{serial:5d}  {element:2s}  {res:3s} {chain}   1       1.000   2.000   3.000  1.00 10.00          {element:>2s}'
    source.write_text('\n'.join(['MODEL        1',atom('ATOM',1,'A','C'),atom('ATOM',2,'A','H'),atom('ATOM',3,'B','C'),atom('HETATM',4,'A','O','HOH'),'ENDMDL','MODEL        2',atom('ATOM',5,'A','C'),'ENDMDL']))
    audit=select_chain_model(source,dest,'A')
    assert audit['selected_atom_records']==2
    assert audit['explicit_hydrogens_retained']==1
    assert len(audit['discarded_records'])==3
    assert ' H ' in dest.read_text()
    source.write_text(source.read_text().replace('HOH','MSE'))
    with pytest.raises(ValueError,match='HETATM'):
        select_chain_model(source,dest,'A')


def test_cif_entity_chain_namespace_and_exact_sequence():
    d={'_entity_poly.entity_id':['1'],'_entity_poly.pdbx_strand_id':['I'], '_entity_poly.pdbx_seq_one_letter_code_can':['AC\nDE'], '_entity_poly.type':['polypeptide(L)'], '_struct_asym.id':['A'], '_struct_asym.entity_id':['1'], '_atom_site.auth_asym_id':['I'], '_atom_site.label_asym_id':['A'], '_atom_site.label_entity_id':['1'], '_struct_ref.id':['1'], '_struct_ref.entity_id':['1'], '_struct_ref.db_name':['UNP'], '_struct_ref.pdbx_db_accession':['P01053']}
    info=entity_metadata(d,'2CI2','I')
    assert info['sequence']=='ACDE'
    assert info['label_asym_ids']==['A']
    assert info['canonical_protein_id']=='UniProt:P01053'


def test_real_mmcif_loop_multiline_sequence_and_distinct_citations(tmp_path):
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    source=tmp_path/'test.cif'
    source.write_text('''data_test
loop_
_entity_poly.entity_id
_entity_poly.type
_entity_poly.pdbx_strand_id
_entity_poly.pdbx_seq_one_letter_code_can
1 'polypeptide(L)' I
;AC
DE
;
loop_
_atom_site.auth_asym_id
_atom_site.label_asym_id
_atom_site.label_entity_id
I A 1
loop_
_citation.id
_citation.pdbx_database_id_PubMed
_citation.pdbx_database_id_DOI
primary 12345 10.1000/example
other ? ?
''')
    info=entity_metadata(MMCIF2Dict(str(source)),'TEST','I')
    assert info['sequence']=='ACDE'
    assert info['citation_dois']==['10.1000/example']
    assert info['citation_pubmed_ids']==['12345']


def test_candidate_selection_requires_explicit_author_namespace():
    from antigenify_surface.data.corpus import candidate_selection
    ledger={'selections':{'1YU5':{'auth_asym_id':'X','model':1}}}
    assert candidate_selection(ledger,'1YU5')==('X',1)
    with pytest.raises(ValueError,match='explicit'):
        candidate_selection({},'1YU5')
    with pytest.raises(ValueError,match='auth_asym_id'):
        candidate_selection({'selections':{'1YU5':{'label_asym_id':'A','model':1}}},'1YU5')


def test_alignment_threshold_uses_exact_counts_not_rounded_printed_fraction():
    from antigenify_surface.data.corpus import parse_alignment
    # Printed coverage rounds up to .800 but exact coordinate span is below .80.
    line='q\tt\t0.500\t0.800\t0.800\t400\t800\t1001\t1001\t1e-8\t1\t800\t1\t800'
    hit=parse_alignment(line)
    assert hit['qcov']==800/1001 < .8
    assert hit['fident']==.5
    with pytest.raises(ValueError,match='inconsistent'):
        parse_alignment(line.replace('0.500','0.900'))
