"""Strict production adapter boundary regressions."""
import json
import sys
from pathlib import Path
import numpy as np
import pytest
from antigenify_surface.preparation import chemistry


def test_parents_join_shuffled_mol2_ids_for_retained_and_added_h(tmp_path):
    mol2 = tmp_path/'x.mol2'
    mol2.write_text('@<TRIPOS>ATOM\n90 H2 0 0 1 H 1 ALA1\n12 C 0 0 0 C.3 1 ALA1\n7 H1 0 1 0 H 1 ALA1\n@<TRIPOS>BOND\n1 12 7 1\n2 90 12 1\n')
    records = [dict(stable_id='retained', element='H', origin='retained_input_atom'), dict(stable_id='heavy', element='C'), dict(stable_id='added', element='H', origin='provider_added_hydrogen')]
    mapping = [dict(mol2_atom_id=i, prepared_stable_id=s) for i,s in [(7,'retained'),(90,'added'),(12,'heavy')]]
    assert hasattr(chemistry, '_attach_hydrogen_parents'), 'missing topology parent bridge'
    chemistry._attach_hydrogen_parents(mol2, records, mapping)
    for row in (records[0], records[2]):
        assert row['parent_heavy_atom_id'] == 'heavy'
        assert row['parent_mapping_method'] == 'canonical MOL2 topology bond'


@pytest.mark.parametrize('bonds', ['', '1 4 99 1\n', '1 4 2 1\n2 4 3 1\n'])
def test_hydrogen_parent_rejects_absent_unknown_or_multiple(tmp_path, bonds):
    mol2 = tmp_path/'x.mol2'
    mol2.write_text('@<TRIPOS>ATOM\n4 H 0 0 1 H 1 ALA1\n2 C 0 0 0 C.3 1 ALA1\n3 N 0 1 0 N.3 1 ALA1\n@<TRIPOS>BOND\n'+bonds)
    rows=[dict(stable_id=s,element=e) for s,e in [('h','H'),('c','C'),('n','N')]]
    mapping=[dict(mol2_atom_id=i,prepared_stable_id=s) for i,s in [(4,'h'),(2,'c'),(3,'n')]]
    assert hasattr(chemistry, '_attach_hydrogen_parents'), 'missing topology parent bridge'
    with pytest.raises(ValueError):
        chemistry._attach_hydrogen_parents(mol2,rows,mapping)


def test_bounded_runner_rejects_stale_nonzero_timeout_and_missing(tmp_path):
    from antigenify_surface.preparation import runner
    assert hasattr(runner, 'run_recorded'), 'missing provenance runner'
    out=tmp_path/'out'
    out.write_text('stale')
    with pytest.raises(ValueError, match='exists'):
        runner.run_recorded([sys.executable,'-c','pass'],tmp_path,1,[out])
    out.unlink()
    for code, timeout, match in [("from pathlib import Path; Path('out').write_text('partial'); raise SystemExit(3)",1,'exit=3'), ('import time; print("started",flush=True); time.sleep(2)',0.1,'timed out'), ('pass',1,'missing')]:
        out.unlink(missing_ok=True)
        with pytest.raises(RuntimeError,match=match):
            runner.run_recorded([sys.executable,'-c',code],tmp_path,timeout,[out])
    records=json.loads((tmp_path/'commands.json').read_text())
    assert [r['returncode'] for r in records] == [3,None,0]
    assert records[1]['timed_out']
    assert 'started' in Path(records[1]['stdout']['path']).read_text()


def test_area_guard_rejects_exit_zero_incomplete_geometry(tmp_path):
    from antigenify_surface.preparation import raw
    area=tmp_path/'x.area'
    area.write_text('header\n0 100 110\n1 100 110\n')
    with pytest.raises(ValueError,match='analytical'):
        raw.validate_analytical_area(area,2,100)
    area.write_text('header\n0 0 0\n1 0 0\n')
    with pytest.raises(ValueError,match='positive'):
        raw.validate_analytical_area(area,2,100)


def test_apbs_lock_applies_roundtrip_settings_and_records_grid(tmp_path):
    from antigenify_surface.preparation import raw
    generated=tmp_path/'generated.in'
    generated.write_text('read\n mol pqr old.pqr\nend\nelec\n mg-auto\n dime 65 65 65\n cglen 60 60 60\n fglen 40 40 40\n cgcent mol 1\n fgcent mol 1\n mol 1\n lpbe\n bcfl sdh\n pdie 2\n sdie 78\n srfm smol\n chgm spl2\n sdens 10\n srad 1.4\n swin 0.3\n temp 298\n calcenergy total\n calcforce no\n write pot dx old\nend\nquit\n')
    settings=json.loads(Path('configs/preparation.json').read_text())['apbs']
    settings['solute_dielectric']=2.123456789123
    settings['ions'][0]['concentration_molar']=0.123456789
    target=tmp_path/'locked.in'
    grid=raw.lock_apbs_input(generated,target,settings,'potential')
    text=target.read_text()
    assert 'pdie 2.123456789123' in text and 'conc 0.123456789' in text
    assert 'mol pqr prepared.pqr' in text and 'write pot dx potential' in text
    assert grid['dime'] == ['65','65','65'] and grid['bcfl']==['sdh']
    with pytest.raises(ValueError,match='lpbe'):
        raw.lock_apbs_input(generated,target,dict(settings,equation='npbe'),'potential')


def test_xyzr_preserves_values_without_msms_line_buffer_overflow(tmp_path):
    from antigenify_surface.preparation import raw
    assert hasattr(raw, 'write_xyzr'), 'missing MSMS-safe exact XYZR writer'
    values=np.array([[16.967,12.784,4.338,2.275]])
    path=tmp_path/'input.xyzr'
    raw.write_xyzr(path,values)
    assert np.array_equal(np.loadtxt(path,ndmin=2),values)
    assert len(path.read_text().splitlines()[0]) < 80


def test_surface_rejects_prepared_conformation_changed_before_generation(tmp_path):
    from antigenify_surface.preparation.records import PreparedAtoms
    from antigenify_surface.descriptors.bundle import prepared_digest
    from antigenify_surface.preparation.raw import generate_surface_artifacts
    row=dict(stable_id='c',element='C',xyz_angstrom=[0.,0.,0.],source_residue_name='ALA')
    atoms=PreparedAtoms(['c'],np.zeros((1,3)),np.ones(1),np.zeros(1),np.zeros(1,dtype=int),dict(atom_records=[row]))
    atoms.provenance['prepared_digest']=prepared_digest(atoms)
    atoms.xyz[0,0]=1
    row['xyz_angstrom'][0]=1
    config=json.loads(Path('configs/preparation.json').read_text())
    with pytest.raises(ValueError,match='prepared.*changed'):
        generate_surface_artifacts(atoms,tmp_path,config)
    assert not list(tmp_path.rglob('manifest.json'))


def test_public_preparation_adapter():
    import antigenify_surface.preparation as preparation
    assert callable(getattr(preparation,'prepare_with_descriptors',None))


@pytest.fixture
def fake_chemistry(tmp_path, monkeypatch):
    import subprocess
    provider=tmp_path/'providers'
    (provider/'bin').mkdir(parents=True)
    for name in ['python','pdb2pqr','obabel']:
        (provider/'bin'/name).write_text('fake executable')
    source=tmp_path/'source.pdb'
    line='ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N'
    source.write_text(line+'\nEND\n')
    work=tmp_path/'work'
    calls=[]
    def run(argv,cwd,timeout):
        calls.append(argv)
        if Path(argv[0]).name=='pdb2pqr':
            Path(argv[-1]).write_text(line[:54]+' 0.1000 1.8500\n')
            for arg in argv:
                if arg.startswith('--pdb-output='): Path(arg.split('=',1)[1]).write_text(line+'\n')
                if arg.startswith('--apbs-input='): Path(arg.split('=',1)[1]).write_text('read\n mol pqr prepared.pqr\nend\n')
        else:
            (cwd/'protein-forcefield.mol2').write_text('@<TRIPOS>ATOM\n42 N 0 0 0 N.3 1 ALA1\n@<TRIPOS>BOND\n')
        return subprocess.CompletedProcess(argv,0,'','')
    monkeypatch.setattr(chemistry,'_run',run)
    config=json.loads(Path('configs/preparation.json').read_text())
    config.update(provider_environment=str(provider),timeout_seconds=12)
    from antigenify_surface.preparation import raw
    resource=provider/'CHARMM.DAT'
    resource.write_text('parameters A')
    snapshots=[]
    def runtime(provider,work,timeout):
        snapshot=({'pdb2pqr_CHARMM.DAT':raw.file_record(resource)},
                  {'python':'test-version','executables':{name:raw.file_record(provider/'bin'/name) for name in ['python','pdb2pqr','obabel']}})
        snapshots.append(snapshot)
        return snapshot
    monkeypatch.setattr(raw,'_runtime_inputs',runtime)
    return source,work,config,calls,resource,snapshots


def test_preparation_one_same_run_apbs_template_and_applied_argv(fake_chemistry):
    source,work,config,calls,resource,snapshots=fake_chemistry
    atoms=chemistry.prepare_structure(source,work,config)
    pdb_calls=[a for a in calls if Path(a[0]).name=='pdb2pqr']
    assert len(pdb_calls)==1
    assert set(['--ff=CHARMM','--ffout=CHARMM','--titration-state-method=propka','--with-ph=7.4','--drop-water','--keep-chain']) <= set(pdb_calls[0])
    assert sum(a.startswith('--apbs-input=') for a in pdb_calls[0])==1
    assert Path(atoms.provenance['apbs_generated_input']).is_file()
    assert atoms.provenance.get('prepared_digest'), 'immutable chemistry digest missing'


@pytest.mark.parametrize('block,key,value', [('protonation','keep_chain',False),('ses','automatic_radius_restart',True),('apbs','equation','npbe'),('apbs','temperature_kelvin',-1),('apbs','grid_spacing',.5)])
def test_unsupported_settings_fail_before_provider_calls(tmp_path, monkeypatch, block,key,value):
    from antigenify_surface.preparation import raw
    config=json.loads(Path('configs/preparation.json').read_text())
    config[block][key]=value
    with pytest.raises(ValueError):
        raw._validate_settings(config)


def test_standalone_surface_preserves_invalid_settings_failure(tmp_path):
    from antigenify_surface.preparation import raw
    config=json.loads(Path('configs/preparation.json').read_text())
    config['ses']['automatic_radius_restart']=True
    with pytest.raises(ValueError):
        raw.generate_surface_artifacts(None,tmp_path,config)
    statuses=list(tmp_path.rglob('status.json'))
    assert len(statuses)==1
    assert json.loads(statuses[0].read_text())['status']=='failed'


def test_source_change_during_chemistry_is_rejected_before_surface(tmp_path, monkeypatch):
    from antigenify_surface.preparation import raw
    from types import SimpleNamespace
    source=tmp_path/'input.pdb';source.write_text('original')
    def prepare(pdb, work, config):
        source.write_text('changed')
        return SimpleNamespace(provenance={'source_pdb':raw.file_record(source)})
    def surface(*args):
        pytest.fail('surface invoked on source changed during chemistry')
    monkeypatch.setattr(raw,'prepare_structure',prepare)
    monkeypatch.setattr(raw,'generate_surface_artifacts',surface)
    config=json.loads(Path('configs/preparation.json').read_text())
    with pytest.raises(ValueError,match='source.*changed'):
        raw.prepare_with_descriptors(source,tmp_path/'work',config)


def test_descriptor_failure_keeps_no_success_manifest_and_uses_fresh_attempts(tmp_path, monkeypatch):
    from antigenify_surface.preparation import raw
    from antigenify_surface.descriptors import bundle
    from types import SimpleNamespace
    source=tmp_path/'input.pdb';source.write_text('source')
    attempts=[]
    def prepare(pdb,work,config):
        attempts.append(work)
        return SimpleNamespace(provenance={'source_pdb':raw.file_record(source)})
    def surface(atoms,work,config):
        path=work/'manifest.pending.json';path.write_text('{}');return path
    def descriptors(*args):
        raise ValueError('every descriptor family requires a valid target')
    monkeypatch.setattr(raw,'prepare_structure',prepare)
    monkeypatch.setattr(raw,'generate_surface_artifacts',surface)
    monkeypatch.setattr(bundle,'compute_descriptors',descriptors)
    config=json.loads(Path('configs/preparation.json').read_text())
    for _ in range(2):
        with pytest.raises(ValueError,match='every descriptor family'):
            raw.prepare_with_descriptors(source,tmp_path/'work',config)
    assert len(set(attempts))==2
    assert not list(tmp_path.rglob('manifest.json'))
    assert len(list(tmp_path.rglob('manifest.pending.json')))==2
    for path in tmp_path.rglob('status.json'):
        result=json.loads(path.read_text())
        assert result['status']=='failed' and result['graph_eligible'] is False


@pytest.mark.parametrize('changed', ['resource','python','pdb2pqr','obabel'])
def test_staged_surface_rejects_same_path_runtime_change(fake_chemistry,monkeypatch,changed):
    from antigenify_surface.preparation import raw
    source,work,config,calls,resource,snapshots=fake_chemistry
    atoms=chemistry.prepare_structure(source,work,config)
    assert len(snapshots)==2, 'chemistry must snapshot runtime before and after providers'
    snapshot=atoms.provenance['chemistry_runtime']
    assert snapshot['resources']['pdb2pqr_CHARMM.DAT']==raw.file_record(resource)
    target=resource if changed=='resource' else Path(config['provider_environment'])/'bin'/changed
    target.write_text('replacement at identical path')
    def unexpected(*args,**kwargs):
        pytest.fail('MSMS/APBS invoked after applied chemistry runtime changed')
    monkeypatch.setattr(raw,'run_recorded',unexpected)
    with pytest.raises(ValueError,match='chemistry resource/runtime.*changed'):
        raw.generate_surface_artifacts(atoms,work,config)
    assert not list(work.rglob('manifest.json'))


def test_chemistry_rejects_runtime_change_during_provider_execution(fake_chemistry,monkeypatch):
    source,work,config,calls,resource,snapshots=fake_chemistry
    run=chemistry._run
    def changing_run(argv,cwd,timeout):
        resource.write_text('changed during chemistry')
        return run(argv,cwd,timeout)
    monkeypatch.setattr(chemistry,'_run',changing_run)
    with pytest.raises(ValueError,match='chemistry resource/runtime.*changed'):
        chemistry.prepare_structure(source,work,config)
    assert len(snapshots)==2
    assert snapshots[0]!=snapshots[1]


def test_generate_surface_artifacts_rejects_degenerate_mesh(fake_chemistry,monkeypatch):
    # A degenerate MSMS triangle must fail at mesh_validation; the raw mesh is
    # validated as-is and never repaired into something that passes.
    from antigenify_surface.preparation import raw
    from antigenify_surface.descriptors import mesh
    source,work,config,calls,resource,snapshots=fake_chemistry
    topology=resource.with_name('TOPOLOGY.xml');topology.write_text('topology')
    def runtime(provider,work,timeout):
        return ({'pdb2pqr_CHARMM.DAT':raw.file_record(resource),'pdb2pqr_TOPOLOGY.xml':raw.file_record(topology)},
                {'python':'test-version','executables':{name:raw.file_record(provider/'bin'/name) for name in ['python','pdb2pqr','obabel']}})
    monkeypatch.setattr(raw,'_runtime_inputs',runtime)
    atoms=chemistry.prepare_structure(source,work,config)
    msms=Path(config['provider_environment'])/'bin'/'msms'
    msms.write_text('fake executable')
    (msms.parent/'apbs').write_text('fake executable')
    config['msms_executable']=str(msms)
    def run_recorded(argv,cwd,timeout,outputs=(),allowed_exits=(0,)):
        for path in outputs: Path(path).write_text('fake')
        import subprocess
        return subprocess.CompletedProcess(argv,0,'fake version','')
    monkeypatch.setattr(raw,'run_recorded',run_recorded)
    # Tetrahedron with vertex 3 moved onto the line of 0-1-2: faces stay index-valid
    # but every triangle touching vertex 3 and one collinear triangle is degenerate.
    degenerate=(np.array([[0.,0,0],[1,0,0],[2,0,0],[3,0,0]]),
                np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]]),np.zeros(4,dtype=int))
    monkeypatch.setattr(mesh,'parse_msms_mesh',lambda vert,face: degenerate)
    with pytest.raises(ValueError,match='degenerate triangle'):
        raw.generate_surface_artifacts(atoms,work,config)
    statuses=[json.loads(p.read_text()) for p in work.rglob('status.json') if p.parent.name.startswith('surface-')]
    assert len(statuses)==1
    assert statuses[0]['stage']=='mesh_validation' and statuses[0]['status']=='failed'
    assert not list(work.rglob('manifest*.json'))
