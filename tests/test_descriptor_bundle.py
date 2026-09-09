import pytest
import numpy as np
from antigenify_surface.descriptors.bundle import cache_key, _metadata_digest, SCHEMA_VERSION


def test_cache_includes_scientific_settings():
    a = cache_key({'pdb':'a'}, {'probe':1.4}, {'mesh':'v1'})
    b = cache_key({'pdb':'a'}, {'probe':1.5}, {'mesh':'v1'})
    c = cache_key({'pdb':'a'}, {'probe':1.4}, {'mesh':'v2'})
    assert len({a,b,c}) == 3

from antigenify_surface.descriptors.bundle import (heavy_atom_view, hydropathy, save_cache, load_cache, validate_targets, prepared_digest)
from antigenify_surface.descriptors.sasa import compute_sasa
from antigenify_surface.preparation import PreparedAtoms
from pathlib import Path
import json


def atom_fixture():
    records = [dict(stable_id='z', element='C', xyz_angstrom=[0.,0.,0.], source_residue_name='ALA'), dict(stable_id='a', element='O', xyz_angstrom=[20.,0.,0.], source_residue_name='GLY')]
    return PreparedAtoms(['z','a'],np.array([[0.,0.,0.],[20.,0.,0.]]),np.array([1.7,1.52]),np.zeros(2),np.array([0,1]),dict(atom_records=records,provider_python='/Users/sashwathselvakumar/Documents/Biohub/antigenify-providers/bin/python'))


def test_heavy_view_joins_records_by_id_and_sorts():
    atoms=atom_fixture(); atoms.provenance['atom_records'].reverse()
    view=heavy_atom_view(atoms)
    assert view.ids == ['a','z']
    np.testing.assert_equal(view.xyz, atoms.xyz[::-1])
    assert prepared_digest(atoms) == prepared_digest(PreparedAtoms(atoms.ids[::-1],atoms.xyz[::-1],atoms.radii[::-1],atoms.charges[::-1],atoms.residue_index[::-1],atoms.provenance))
    atoms.provenance['atom_records'][0]['xyz_angstrom']=[99,0,0]
    with pytest.raises(ValueError,match='coordinates'): heavy_atom_view(atoms)


def test_hydropathy_exact_and_unknown():
    np.testing.assert_equal(hydropathy(['ILE','ARG','GLY']), [4.5,-4.5,-0.4])
    with pytest.raises(ValueError,match='unsupported'): hydropathy(['HIE'])


def test_missing_family_and_invalid_slots():
    values=np.ones((2,5)); valid=np.ones((2,5),dtype=bool);valid[:,2]=False
    with pytest.raises(ValueError,match='every descriptor family'): validate_targets(values,valid)
    valid[0,2]=True
    with pytest.raises(ValueError,match='zero invalid'): validate_targets(values,valid)


def test_cache_roundtrip_tampering(tmp_path):
    metadata=dict(atom_ids=['a','b'],inputs={'pdb':'hash'},config={'probe':1.4},versions={'mesh':'v1'})
    key=cache_key(metadata['inputs'],metadata['config'],metadata['versions'])
    values=np.ones((2,5)); valid=np.ones((2,5),dtype=bool);values[1,1]=0;valid[1,1]=False
    save_cache(tmp_path,key,values,valid,metadata)
    actual,mask,_=load_cache(tmp_path,key,['a','b'])
    np.testing.assert_equal(actual,values);np.testing.assert_equal(mask,valid)
    with pytest.raises(ValueError,match='atom-ID'):load_cache(tmp_path,key,['b','a'])
    sidecar=tmp_path/key/'metadata.json'; data=json.loads(sidecar.read_text());data['config']['probe']=1.5;data['metadata_sha256']=_metadata_digest(data);sidecar.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='provenance hash'):load_cache(tmp_path,key,['a','b'])
    data['config']['probe']=1.4;data['schema_version']=99;data['metadata_sha256']=_metadata_digest(data);sidecar.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='schema'):load_cache(tmp_path,key,['a','b'])
    data['schema_version']=SCHEMA_VERSION;data['metadata_sha256']=_metadata_digest(data);sidecar.write_text(json.dumps(data));(tmp_path/key/'arrays.npz').write_bytes(b'broken')
    with pytest.raises(ValueError,match='array hash'):load_cache(tmp_path,key,['a','b'])


def test_sasa_unknown_radii():
    settings=json.loads(Path('configs/preparation.json').read_text())['sasa'];settings['radii_nanometer'].pop('O')
    with pytest.raises(ValueError,match='unknown SASA radii'):compute_sasa(atom_fixture(),settings)


def test_real_sasa_single_spheres_and_order():
    atoms=atom_fixture()
    if not Path(atoms.provenance['provider_python']).exists():pytest.skip('local MDTraj provider unavailable')
    settings=json.loads(Path('configs/preparation.json').read_text())['sasa']
    areas,provenance=compute_sasa(atoms,settings)
    # Isolated spheres have no discretization error beyond float32 roundoff.
    assert areas['z'] == pytest.approx(4*np.pi*(1.7+1.4)**2,rel=1e-6)
    assert areas['a'] == pytest.approx(4*np.pi*(1.52+1.4)**2,rel=1e-6)
    atoms.provenance['atom_records'].reverse()
    assert compute_sasa(atoms,settings)[0] == areas
    assert provenance['settings']['sphere_points']==960


def test_heavy_view_rejects_unknown_element():
    atoms=atom_fixture();atoms.provenance['atom_records'][0]['element']=''
    with pytest.raises(ValueError,match='explicit supported element'):heavy_atom_view(atoms)


def test_bundle_rejects_other_conformation_before_providers(tmp_path):
    from antigenify_surface.descriptors.bundle import compute_descriptors
    atoms=atom_fixture(); config=json.loads(Path('configs/preparation.json').read_text())
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps({'prepared_digest':prepared_digest(atoms)}));config['descriptor_artifacts']=str(manifest)
    atoms.xyz[0,0]=1;atoms.provenance['atom_records'][0]['xyz_angstrom'][0]=1
    with pytest.raises(ValueError,match='different prepared structure'):compute_descriptors(atoms,tmp_path,config)


def test_bundle_rejects_settings_and_input_hash_mismatch(tmp_path):
    from antigenify_surface.descriptors.bundle import compute_descriptors
    atoms=atom_fixture();config=json.loads(Path('configs/preparation.json').read_text())
    manifest=tmp_path/'manifest.json';config['descriptor_artifacts']=str(manifest)
    data={'prepared_digest':prepared_digest(atoms),'settings':{}}
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='settings mismatch'):compute_descriptors(atoms,tmp_path,config)
    data['settings']={k:config[k] for k in ('protonation','ses','apbs')}
    file=tmp_path/'input';file.write_text('actual content')
    data['input_files']={k:dict(path=str(file),sha256='wrong') for k in ('pqr','mol2','source_pdb','radii','charges','topology')}
    data['artifacts']={k:dict(path=str(file),sha256='wrong') for k in ('vert','face','dx','spheres')}
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='hash mismatch'):compute_descriptors(atoms,tmp_path,config)


@pytest.mark.parametrize('field,replacement', [
    ('surface_atom_ids', []), ('families', ['wrong']),
    ('prepared_provenance', {'changed': True}),
])
def test_cache_rejects_complete_sidecar_tampering(tmp_path, field, replacement):
    metadata=dict(atom_ids=['a'],surface_atom_ids=['a'],families=['H','K','potential','SASA','hydropathy'],prepared_provenance={'source':'original'},inputs={},config={},versions={})
    key=cache_key({}, {}, {})
    save_cache(tmp_path,key,np.ones((1,5)),np.ones((1,5),dtype=bool),metadata)
    path=tmp_path/key/'metadata.json';data=json.loads(path.read_text());data[field]=replacement;path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='sidecar hash'):load_cache(tmp_path,key,['a'])


def test_worker_runtime_versions_invalidate_cache(monkeypatch):
    import subprocess
    runtime={'mdtraj':'test-mdtraj','numpy':'worker-numpy1','python':'worker-python1'}
    def worker(argv, **kwargs):
        Path(argv[-1]).write_text(json.dumps({'areas_angstrom2':{'z':1.0,'a':2.0},'mdtraj_version':runtime['mdtraj'],'runtime_versions':dict(runtime)}))
        return subprocess.CompletedProcess(argv,0,'','')
    monkeypatch.setattr(subprocess,'run',worker)
    settings=json.loads(Path('configs/preparation.json').read_text())['sasa']
    from antigenify_surface.descriptors.bundle import _descriptor_versions
    keys=[]
    for field,value in [('numpy','worker-numpy1'),('numpy','worker-numpy2'),('python','worker-python2')]:
        runtime[field]=value
        _,provenance=compute_sasa(atom_fixture(),settings)
        assert provenance['worker_runtime']==runtime
        versions=_descriptor_versions({},provenance)
        assert versions['sasa_worker']==runtime
        keys.append(cache_key({},settings,versions))
    assert len(set(keys))==3
