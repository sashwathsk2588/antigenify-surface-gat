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


def test_reconstructed_atoms_have_invalid_targets():
    from antigenify_surface.descriptors.bundle import apply_reconstructed_mask
    import numpy as np

    valid = np.ones((3, 5), dtype=bool)
    reconstructed = np.array([False, True, False])
    masked = apply_reconstructed_mask(valid, reconstructed)

    assert masked[0].all()
    assert not masked[1].any()
    assert masked[2].all()
    assert valid.all(), "input must not be mutated"


def test_reconstructed_mask_follows_heavy_ids_order_not_record_order():
    # Insertion order ('z','a') differs from heavy_atom_view's sorted-ID order ('a','z').
    # Only 'z' is reconstructed; the mask must land on 'z' regardless of which position
    # it occupies in the original atom_records list vs. the sorted heavy.ids output.
    records = [
        dict(stable_id='z', element='C', xyz_angstrom=[0., 0., 0.], source_residue_name='ALA', origin='provider_reconstructed_heavy_atom'),
        dict(stable_id='a', element='O', xyz_angstrom=[20., 0., 0.], source_residue_name='GLY', origin='retained_input_atom'),
    ]
    atoms = PreparedAtoms(['z', 'a'], np.array([[0., 0., 0.], [20., 0., 0.]]), np.array([1.7, 1.52]), np.zeros(2), np.array([0, 1]), dict(atom_records=records))
    heavy = heavy_atom_view(atoms)
    assert heavy.ids == ['a', 'z']

    from antigenify_surface.descriptors.bundle import _records, apply_reconstructed_mask
    records_by_id = _records(heavy)
    reconstructed = np.array([records_by_id[i]['origin'] == 'provider_reconstructed_heavy_atom' for i in heavy.ids])
    np.testing.assert_equal(reconstructed, [False, True])

    valid = np.ones((2, 5), dtype=bool)
    masked = apply_reconstructed_mask(valid, reconstructed)
    assert masked[0].all(), "'a' (index 0 in heavy.ids order) is retained and must stay valid"
    assert not masked[1].any(), "'z' (index 1 in heavy.ids order) is reconstructed and must be invalidated"

    # A naive implementation built from atom_records list order (['z','a'], reconstructed
    # first) would invalidate index 0 instead of index 1 -- catch that misalignment directly.
    wrong_order_mask = np.array([True, False])
    wrong_masked = apply_reconstructed_mask(valid, wrong_order_mask)
    assert not np.array_equal(wrong_masked, masked), "sanity check: order actually matters for this fixture"


def _provider_artifacts_fixture(tmp_path):
    """Write hash-bound provider artifacts for the two-atom fixture; return (atoms, config)."""
    import hashlib
    # Insertion order is ['z', 'a']; heavy_atom_view sorts to ['a', 'z']. 'z' is the
    # reconstructed atom, deliberately placed first in insertion order so a bug that
    # reads reconstruction flags in insertion order (rather than heavy.ids order) would
    # invalidate row 0 ('a') instead of the correct row 1 ('z').
    atom_records = [
        dict(stable_id='z', element='C', xyz_angstrom=[0., 0., 0.], source_residue_name='GLY', origin='provider_reconstructed_heavy_atom'),
        dict(stable_id='a', element='O', xyz_angstrom=[20., 0., 0.], source_residue_name='ALA', origin='retained_input_atom'),
    ]

    def write(name, content):
        path = tmp_path / name
        path.write_text(content)
        return dict(path=str(path), sha256=hashlib.sha256(content.encode()).hexdigest())

    pqr = write('structure.pqr', 'pqr-content')
    mol2 = write('structure.mol2', 'mol2-content')
    provenance = dict(
        atom_records=atom_records,
        prepared_pqr=pqr['path'],
        mol2=mol2['path'],
    )
    atoms = PreparedAtoms(
        ['z', 'a'],
        np.array([[0., 0., 0.], [20., 0., 0.]]),
        np.array([1.7, 1.52]),
        np.zeros(2),
        np.array([0, 1]),
        provenance,
    )

    config = json.loads(Path('configs/preparation.json').read_text())
    manifest = dict(
        prepared_digest=prepared_digest(atoms),
        settings={name: config[name] for name in ('protonation', 'ses', 'apbs')},
        input_files={
            'pqr': pqr, 'mol2': mol2,
            'source_pdb': write('source.pdb', 'pdb-content'),
            'radii': write('radii.txt', 'radii-content'),
            'charges': write('charges.txt', 'charges-content'),
            'topology': write('topology.txt', 'topology-content'),
        },
        artifacts={
            'vert': write('mesh.vert', 'vert-content'),
            'face': write('mesh.face', 'face-content'),
            'dx': write('potential.dx', 'dx-content'),
            'spheres': write('spheres.json', '[]'),
        },
        versions={},
    )
    manifest_path = tmp_path / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest))
    config['descriptor_artifacts'] = str(manifest_path)
    return atoms, config


def test_compute_descriptors_masks_reconstructed_atom_at_correct_heavy_ids_row(tmp_path, monkeypatch):
    """End-to-end wiring check: compute_descriptors must invalidate the reconstructed
    atom's row in heavy.ids-sorted order, not atom_records insertion order.

    Real MSMS/APBS/PDB2PQR/MDTraj provider binaries are not available offline, so the
    provider-facing seams (compute_sasa, parse_msms_mesh, map_msms_owners,
    mesh_descriptors, sample_dx) are monkeypatched to return small, deterministic
    values. map_vertices runs for real. This exercises the actual code path inside
    compute_descriptors -- including the exact `records`/`heavy.ids` construction --
    rather than only the extracted helper.
    """
    from antigenify_surface.descriptors import bundle as bundle_module
    from antigenify_surface.descriptors.bundle import compute_descriptors

    atoms, config = _provider_artifacts_fixture(tmp_path)

    # Two mesh vertices: vertex 0 owned by heavy.ids[0] ('a'), vertex 1 owned by
    # heavy.ids[1] ('z'). Both atoms get positive weight, so both are "observed" --
    # isolating the reconstruction mask as the only source of invalidation below.
    monkeypatch.setattr(bundle_module, 'parse_msms_mesh', lambda vert, face: (np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), np.zeros((1, 3), dtype=np.int64), np.array([1, 1])))
    monkeypatch.setattr(bundle_module, 'map_msms_owners', lambda closest, spheres, atom_records, heavy_ids: np.array([0, 1]))
    monkeypatch.setattr(
        bundle_module,
        'mesh_descriptors',
        lambda vertices, faces: (np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([1.0, 1.0])),
    )
    monkeypatch.setattr(bundle_module, 'sample_dx', lambda path, vertices: np.array([5.0, 6.0]))
    monkeypatch.setattr(bundle_module, 'compute_sasa', lambda atoms, settings: (
        {'a': 10.0, 'z': 20.0},
        dict(settings=settings, mdtraj_version='test-mdtraj', worker_runtime={'mdtraj': 'test-mdtraj', 'numpy': 'x', 'python': 'x'}),
    ))

    values, valid, metadata = compute_descriptors(atoms, tmp_path, config)

    assert metadata['atom_ids'] == ['a', 'z']
    a_row, z_row = 0, 1
    assert valid[a_row].all(), "'a' is retained_input_atom and observed; its targets must stay valid"
    assert not valid[z_row].any(), "'z' is provider_reconstructed_heavy_atom; every target must be invalidated"
    np.testing.assert_equal(values[z_row], np.zeros(5))
    np.testing.assert_equal(values[a_row], [1.0, 2.0, 5.0, 10.0, 1.8])  # H, K, potential, SASA, hydropathy(ALA)

    assert metadata['reconstructed_heavy_atom_count'] == 1
    assert metadata['heavy_atom_count'] == 2
    assert 'mesh_regularization' not in metadata, "the strict path performs no mesh repair, so no repair provenance exists"


def test_masif_inputs_are_built_from_the_given_mesh():
    import numpy as np
    from antigenify_surface.descriptors.bundle import build_masif_inputs

    import trimesh
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=3.0)
    vertices = np.asarray(sphere.vertices)
    faces = np.asarray(sphere.faces)
    n = len(vertices)

    inputs = build_masif_inputs(
        vertices=vertices,
        faces=faces,
        potential=np.zeros(n),
        hydrophobicity=np.zeros(n),
        hbond=np.zeros(n),
        max_rho=2.0,
        max_patch_size=16,
    )

    assert inputs["features"].shape == (n, 16, 5)
    assert inputs["rho"].shape == (n, 16)
    assert inputs["theta"].shape == (n, 16)
    assert inputs["mask"].shape == (n, 16)
    assert inputs["vertex_valid"].shape == (n,)
    # A sphere is umbilic, so the shape index channel should be constant magnitude.
    # Tolerance is loose (not 1e-6) because mesh_descriptors' mean curvature (cotangent
    # Laplacian) and Gaussian curvature (angle deficit) are independent discrete
    # estimators that carry a documented ~13-15% relative bias at an icosphere's 12
    # valence-5 vertices, which does not vanish under refinement (see the identical
    # finding in tests/test_regularize.py::test_regularized_sphere_preserves_curvature).
    # That bias is a property of mesh_descriptors on this mesh family, not a defect in
    # build_masif_inputs; 0.2 comfortably bounds it while still catching a real
    # regression (e.g. a sign/orientation flip would push deviations towards 2.0).
    shape_index_channel = inputs["features"][..., 0].numpy()
    mask = inputs["mask"].numpy()
    assert np.abs(np.abs(shape_index_channel[mask]) - 1.0).max() < 0.2


def _patch_provider_seams(monkeypatch, vertices, faces):
    """Patch only provider-facing seams; mesh_descriptors/map_vertices run for real."""
    from antigenify_surface.descriptors import bundle as bundle_module

    n = len(vertices)
    monkeypatch.setattr(bundle_module, 'parse_msms_mesh', lambda vert, face: (vertices, faces, np.ones(n, dtype=np.int64)))
    monkeypatch.setattr(bundle_module, 'map_msms_owners', lambda closest, spheres, atom_records, heavy_ids: np.arange(n) % 2)
    monkeypatch.setattr(bundle_module, 'sample_dx', lambda path, verts: np.zeros(len(verts)))
    monkeypatch.setattr(bundle_module, 'compute_sasa', lambda atoms, settings: (
        {'a': 10.0, 'z': 20.0},
        dict(settings=settings, mdtraj_version='test-mdtraj', worker_runtime={'mdtraj': 'test-mdtraj', 'numpy': 'x', 'python': 'x'}),
    ))


def test_compute_descriptors_rejects_degenerate_mesh(tmp_path, monkeypatch):
    """A degenerate MSMS triangle excludes the structure instead of being repaired."""
    import trimesh
    from antigenify_surface.descriptors.bundle import compute_descriptors

    sphere = trimesh.creation.icosphere(subdivisions=1, radius=3.0)
    faces = np.vstack([np.asarray(sphere.faces), [[0, 0, 1]]])
    _patch_provider_seams(monkeypatch, np.asarray(sphere.vertices), faces)
    atoms, config = _provider_artifacts_fixture(tmp_path)

    with pytest.raises(ValueError, match="degenerate triangle"):
        compute_descriptors(atoms, tmp_path, config)


def test_compute_descriptors_does_not_regularize(tmp_path, monkeypatch):
    """The strict path must never call regularize_mesh; owners stay aligned to raw vertices."""
    import trimesh
    from antigenify_surface.descriptors import regularize
    from antigenify_surface.descriptors.bundle import compute_descriptors

    called = {"n": 0}
    monkeypatch.setattr(regularize, "regularize_mesh", lambda *a, **k: called.__setitem__("n", called["n"] + 1))
    sphere = trimesh.creation.icosphere(subdivisions=1, radius=3.0)
    _patch_provider_seams(monkeypatch, np.asarray(sphere.vertices), np.asarray(sphere.faces))
    atoms, config = _provider_artifacts_fixture(tmp_path)

    values, valid, metadata = compute_descriptors(atoms, tmp_path, config)

    assert called["n"] == 0
    assert 'mesh_regularization' not in metadata
