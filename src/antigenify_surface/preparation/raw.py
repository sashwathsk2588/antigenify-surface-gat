"""Strict, bounded PDB-to-descriptor-artifact production adapter.

Each call preserves its private attempt, including failures. A returned manifest
certifies descriptor assembly, not downstream graph/corpus eligibility.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from .chemistry import prepare_structure, SUPPORTED_RESIDUES
from .runner import file_record, run_recorded

ADAPTER_SCHEMA = 1


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_xyzr(path, values):
    # Python's shortest round-trip representation avoids needless binary tails
    # that overflow this legacy provider's fixed input-line buffer.
    lines = [' '.join(repr(float(v)) for v in row) for row in values]
    if any(len(line) >= 80 for line in lines):
        raise ValueError('exact XYZR values exceed supported MSMS line width')
    Path(path).write_text('\n'.join(lines)+'\n')
    if not np.array_equal(np.loadtxt(path, ndmin=2),values):
        raise ValueError('XYZR formatting altered preparation')


def validate_analytical_area(path, sphere_count, mesh_area):
    """Independently reject incomplete MSMS meshes, even after exit zero."""
    rows = [line.split() for line in Path(path).read_text().splitlines()[1:] if line.strip()]
    if len(rows) != sphere_count or any(len(row) < 3 for row in rows):
        raise ValueError('MSMS analytical areas must cover every sphere')
    if [int(row[0]) for row in rows] != list(range(sphere_count)):
        raise ValueError('MSMS analytical areas require complete zero-based sphere order')
    areas = np.asarray([[float(v) for v in row[1:3]] for row in rows])
    if not np.isfinite(areas).all() or np.any(areas < 0):
        raise ValueError('MSMS analytical areas must be finite and nonnegative')
    analytical = float(areas[:, 0].sum())
    if analytical <= 0:
        raise ValueError('MSMS analytical SES total must be positive')
    discrepancy = abs(mesh_area - analytical) / analytical
    if not np.isfinite(discrepancy) or discrepancy >= .05:
        raise ValueError(f'MSMS mesh/analytical area discrepancy {discrepancy} must be <0.05')
    return dict(mesh_area_angstrom2=mesh_area, analytical_area_angstrom2=analytical,
                relative_difference=discrepancy, sphere_count=sphere_count)


def lock_apbs_input(generated, locked, settings, output_basename):
    """Apply supported settings exactly and retain the generated grid policy."""
    if settings['equation'] != 'lpbe':
        raise ValueError('primary APBS equation must be lpbe')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', output_basename):
        raise ValueError('APBS output requires a safe local basename')
    text = Path(generated).read_text()
    def replace(pattern, value):
        nonlocal text
        text, count = re.subn(pattern, value, text)
        if count != 1:
            raise ValueError(f'generated APBS input requires exactly one {pattern}')
    for keyword, name in [('pdie','solute_dielectric'), ('sdie','solvent_dielectric'),
                          ('srad','solvent_radius_angstrom'), ('temp','temperature_kelvin')]:
        value = float(settings[name])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'APBS {name} must be finite and positive')
        replace(r'(?m)^[ \t]*'+keyword+r'[ \t]+\S+[ \t]*$', f'    {keyword} {value!r}')
    if re.search(r'(?m)^\s*ion\s', text):
        raise ValueError('generated APBS template must not contain preconfigured ions')
    ions = []
    for ion in settings['ions']:
        if set(ion) != {'charge', 'concentration_molar', 'radius_angstrom'}:
            raise ValueError('unsupported APBS ion settings')
        charge, conc, radius = [float(ion[k]) for k in ('charge','concentration_molar','radius_angstrom')]
        if not np.isfinite([charge,conc,radius]).all() or conc < 0 or radius <= 0:
            raise ValueError('invalid APBS ion settings')
        ions.append(f'    ion charge {charge!r} conc {conc!r} radius {radius!r}')
    replace(r'(?m)^[ \t]*(lpbe|npbe)[ \t]*$', '    lpbe\n'+'\n'.join(ions))
    replace(r'(?m)^[ \t]*mol[ \t]+pqr[ \t]+\S+[ \t]*$', '    mol pqr prepared.pqr')
    replace(r'(?m)^[ \t]*write[ \t]+pot[ \t]+dx[ \t]+\S+[ \t]*$', '    write pot dx '+output_basename)
    # The sizing provider controls these values; all enter hashed provenance.
    grid = {}
    for name in ('dime','cglen','fglen','cgcent','fgcent','bcfl','srfm','chgm','sdens','swin'):
        found = re.findall(r'(?m)^[ \t]*'+name+r'[ \t]+([^\n]+)$', text)
        if len(found) != 1:
            raise ValueError(f'generated APBS input requires one {name}')
        grid[name] = found[0].split()
    if len(re.findall(r'(?m)^[ \t]*mg-auto[ \t]*$',text)) != 1:
        raise ValueError('supported APBS grid method is mg-auto')
    grid['method'] = 'mg-auto'
    Path(locked).write_text(text)
    return grid


def _validate_settings(config):
    """Reject generic requests which these provider invocations cannot honor."""
    protonation, ses, apbs = [config[k] for k in ('protonation','ses','apbs')]
    fixed = {'pdb2pqr_force_field':'CHARMM', 'pdb2pqr_output_names':'CHARMM',
             'titration_state_method':'propka', 'drop_water':True,'keep_chain':True}
    for key,value in fixed.items():
        if protonation.get(key) != value:
            raise ValueError(f'unsupported protonation setting {key}; requires {value!r}')
    descriptive = {'openbabel_role','parameterization_decision'}
    if set(protonation) - (set(fixed)|descriptive|{'ph'}):
        raise ValueError('unsupported protonation settings')
    if not np.isfinite(float(protonation['ph'])) or not 0 <= float(protonation['ph']) <= 14:
        raise ValueError('pH must be finite and between 0 and 14')
    if set(ses) != {'provider','definition','probe_radius_angstrom','density_vertices_per_square_angstrom','automatic_radius_restart'}:
        raise ValueError('unsupported SES settings')
    if ses['provider'] != 'MSMS' or ses['definition'] != 'solvent-excluded surface' or ses['automatic_radius_restart'] is not False:
        raise ValueError('primary surface requires MSMS SES with no_rest')
    for key in ('probe_radius_angstrom','density_vertices_per_square_angstrom'):
        if not np.isfinite(ses[key]) or ses[key] <= 0:
            raise ValueError(f'invalid SES {key}')
    if set(apbs) != {'temperature_kelvin','solute_dielectric','solvent_dielectric','solvent_radius_angstrom','equation','ions'}:
        raise ValueError('unsupported APBS settings')
    if apbs['equation'] != 'lpbe':
        raise ValueError('primary APBS equation must be lpbe')
    for key in ('temperature_kelvin','solute_dielectric','solvent_dielectric','solvent_radius_angstrom'):
        if not np.isfinite(float(apbs[key])) or float(apbs[key]) <= 0:
            raise ValueError('APBS physical settings must be finite and positive: '+key)
    return {k: deepcopy(config[k]) for k in ('protonation','ses','apbs')}


def _runtime_inputs(provider, work, timeout):
    """Discover scientific resource roots in the configured runtime itself."""
    code = r'''
import json, platform
from pathlib import Path
import importlib.metadata as md
import pdb2pqr, propka, openbabel
from openbabel import openbabel as ob
root=Path(pdb2pqr.__file__).parent
resources={}
for path in sorted((root/'dat').glob('*')):
    if path.is_file() and (path.suffix.lower() in {'.xml','.names'} or path.name=='CHARMM.DAT'):
        resources['pdb2pqr_'+path.name]=str(path.resolve())
resources['propka_config']=str((Path(propka.__file__).parent/'propka.cfg').resolve())
prefix=Path(__import__('sys').prefix)
for path in sorted((prefix/'share'/'openbabel').rglob('*')):
    if path.is_file(): resources['openbabel_'+str(path.relative_to(prefix/'share'/'openbabel'))]=str(path.resolve())
print(json.dumps({'resources':resources,'versions':{'python':platform.python_version(),'pdb2pqr':md.version('pdb2pqr'),'propka':md.version('propka'),'openbabel':ob.OBReleaseVersion()}}))
'''
    result = run_recorded([str(provider/'bin'/'python'),'-c',code],work,timeout)
    data = json.loads(result.stdout)
    mandatory = ['pdb2pqr_CHARMM.DAT','pdb2pqr_CHARMM.names','pdb2pqr_TOPOLOGY.xml','pdb2pqr_HYDROGENS.xml','propka_config']
    if not set(mandatory) <= data['resources'].keys() or not any(k.startswith('openbabel_') for k in data['resources']):
        raise ValueError('configured provider runtime lacks scientific parameter resources')
    resources = {key: file_record(value) for key,value in data['resources'].items()}
    data['versions']['executables'] = {
        name: file_record(provider/'bin'/name) for name in ('python','pdb2pqr','obabel')
    }
    _json(work/'runtime.json', data)
    return resources, data['versions']


def generate_surface_artifacts(full_atoms, work, config):
    """Validate preparation binding and generate one isolated raw artifact attempt."""
    from antigenify_surface.descriptors.bundle import prepared_digest, heavy_atom_view
    from antigenify_surface.descriptors.mesh import parse_msms_mesh, mesh_descriptors, map_msms_owners
    from antigenify_surface.descriptors.regularize import regularize_mesh
    from antigenify_surface.descriptors.potential import sample_dx
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix='surface-', dir=work))
    status = dict(stage='settings', status='failed', graph_eligible=False, settings_sha256=_digest(config))
    try:
        settings = _validate_settings(config)
        status.update(stage='identity',settings_sha256=_digest(settings))
        full_atoms.validate()
        digest = prepared_digest(full_atoms)
        heavy = heavy_atom_view(full_atoms)
        status['prepared_digest'] = digest
        provenance = full_atoms.provenance
        if provenance.get('prepared_digest') != digest:
            raise ValueError('prepared structure changed since chemistry binding')
        source = provenance['source_pdb']
        status['source_pdb'] = source
        if file_record(source['path']) != source:
            raise ValueError('source PDB binding changed')
        if provenance['parameterization'] != 'CHARMM' or provenance['ph'] != settings['protonation']['ph']:
            raise ValueError('prepared parameterization/pH mismatch')
        rows = {r['stable_id']: r for r in provenance['atom_records']}
        for i, stable_id in enumerate(full_atoms.ids):
            row = rows[stable_id]
            if row['source_residue_name'] not in SUPPORTED_RESIDUES:
                raise ValueError('unsupported prepared residue')
            if row['radius_angstrom'] != full_atoms.radii[i] or row['charge'] != full_atoms.charges[i]:
                raise ValueError('prepared record physical parameters disagree')
            if row['element'] == 'H' and (row.get('parent_heavy_atom_id') not in heavy.ids or row.get('parent_mapping_method') != 'canonical MOL2 topology bond'):
                raise ValueError('explicit topology hydrogen parent mapping required')
        inputs = {'source_pdb': source}
        for name, record in provenance['preparation_files'].items():
            if file_record(record['path']) != record:
                raise ValueError('prepared input binding changed: '+name)
            inputs[name] = record
        for name, field in [('pqr','prepared_pqr'),('mol2','mol2'),('generated_apbs','apbs_generated_input')]:
            if file_record(provenance[field]) != inputs[name]:
                raise ValueError('prepared input path binding changed: '+name)
        # Recheck the topology bridge before freezing full prepared records.
        from .chemistry import _attach_hydrogen_parents
        checked = deepcopy(provenance['atom_records'])
        _attach_hydrogen_parents(Path(inputs['mol2']['path']), checked, provenance['mol2_identity_mapping'])
        if checked != provenance['atom_records']:
            raise ValueError('prepared hydrogen parent mapping differs from canonical topology')
        _json(attempt/'identity.json', provenance['mol2_identity_mapping'])
        _json(attempt/'prepared.json', dict(ids=full_atoms.ids, xyz=full_atoms.xyz.tolist(), radii=full_atoms.radii.tolist(), charges=full_atoms.charges.tolist(), residue_index=full_atoms.residue_index.tolist(), provenance=provenance))
        spheres = [dict(sphere_index_1based=i+1, stable_id=stable_id) for i,stable_id in enumerate(full_atoms.ids)]
        _json(attempt/'spheres.json', spheres)
        write_xyzr(attempt/'input.xyzr', np.column_stack((full_atoms.xyz,full_atoms.radii)))
        if not np.array_equal(np.loadtxt(attempt/'input.xyzr', ndmin=2), np.column_stack((full_atoms.xyz, full_atoms.radii))):
            raise ValueError('XYZR formatting altered preparation')
        provider = Path(config.get('provider_environment') or os.environ['ANTIGENIFY_PROVIDER_ENV']).resolve()
        if Path(provenance['provider_python']).resolve() != (provider/'bin'/'python').resolve():
            raise ValueError('prepared provider runtime mismatch')
        timeout = config.get('timeout_seconds',60)
        status['stage'] = 'provider_resources'
        resources, versions = _runtime_inputs(provider,attempt,timeout)
        applied_runtime = provenance.get('chemistry_runtime')
        if applied_runtime != {'resources': resources, 'versions': versions}:
            raise ValueError('chemistry resource/runtime changed since preparation')
        if json.loads(Path(inputs['chemistry_runtime']['path']).read_text()) != applied_runtime:
            raise ValueError('chemistry resource/runtime snapshot binding changed')
        inputs.update(resources)
        inputs.update({'chemistry_executable_'+name: record for name, record in versions['executables'].items()})
        inputs.update(radii=resources['pdb2pqr_CHARMM.DAT'],charges=resources['pdb2pqr_CHARMM.DAT'],topology=resources['pdb2pqr_TOPOLOGY.xml'])
        msms = Path(config['msms_executable']).resolve()
        apbs = provider/'bin'/'apbs'
        # Version-query exception is scoped to APBS --version, never calculation.
        for name, argv, exits in [('msms',[str(msms),'-h'],(0,)),('apbs',[str(apbs),'--version'],(0,13))]:
            query = run_recorded(argv,attempt,timeout,allowed_exits=exits)
            observed = (query.stdout+'\n'+query.stderr).strip()
            if not observed:
                raise ValueError('provider version output is empty: '+name)
            versions[name] = dict(observed=observed, executable=file_record(argv[0]))
        versions['adapter'] = dict(schema=ADAPTER_SCHEMA, implementation={p.name:file_record(p)['sha256'] for p in [Path(__file__),Path(__file__).with_name('chemistry.py'),Path(__file__).with_name('runner.py')]})
        status['stage'] = 'msms'
        ses = settings['ses']
        vert,face,area = [attempt/('surface.'+extension) for extension in ('vert','face','area')]
        run_recorded([str(msms),'-if','input.xyzr','-of','surface','-af','surface','-probe_radius',str(ses['probe_radius_angstrom']),'-density',str(ses['density_vertices_per_square_angstrom']),'-no_rest'],attempt,config.get('msms_timeout_seconds',timeout),[vert,face,area])
        status['stage'] = 'mesh_validation'
        vertices,faces,closest = parse_msms_mesh(vert,face)
        reg_vertices,reg_faces,regularization = regularize_mesh(vertices,faces)
        _,areas = mesh_descriptors(reg_vertices,reg_faces)
        map_msms_owners(closest,spheres,provenance['atom_records'],heavy.ids)
        validation = validate_analytical_area(area,len(full_atoms.ids),float(areas.sum()))
        validation.update(vertices=len(vertices), faces=len(faces), regularization=regularization)
        status['stage'] = 'apbs'
        shutil.copyfile(inputs['pqr']['path'],attempt/'prepared.pqr')
        shutil.copyfile(inputs['generated_apbs']['path'],attempt/'generated.in')
        grid = lock_apbs_input(attempt/'generated.in',attempt/'locked.in',settings['apbs'],'potential')
        _json(attempt/'grid.json',dict(grid=grid,sizing_provider=versions['pdb2pqr']))
        dx = attempt/'potential.dx'
        run_recorded([str(apbs),'locked.in'],attempt,config.get('apbs_timeout_seconds',timeout),[dx])
        status['stage'] = 'dx_validation'
        potential = sample_dx(dx,vertices)
        validation['potential_range'] = [float(potential.min()),float(potential.max())]
        _json(attempt/'validation.json',validation)
        for key,name in {'identity_mapping':'identity.json','full_prepared':'prepared.json','xyzr':'input.xyzr','local_pqr':'prepared.pqr','apbs_generated_copy':'generated.in','apbs_locked':'locked.in','apbs_grid':'grid.json','runtime':'runtime.json','commands':'commands.json','validation':'validation.json','msms_area':'surface.area'}.items():
            inputs[key]=file_record(attempt/name)
        # Include the chemistry command record and complete phase logs as hashed evidence.
        chemistry_commands = Path(inputs['pqr']['path']).parent/'commands.json'
        inputs['chemistry_commands'] = file_record(chemistry_commands)
        for prefix, path in [('chemistry',chemistry_commands),('surface',attempt/'commands.json')]:
            for i, command in enumerate(json.loads(path.read_text())):
                for stream in ('stdout','stderr'):
                    inputs[f'{prefix}_{i}_{stream}']=command[stream]
        for name,record in inputs.items():
            if file_record(record['path']) != record:
                raise ValueError('scientific input changed during preparation: '+name)
        if digest != prepared_digest(full_atoms):
            raise ValueError('prepared structure changed during surface generation')
        manifest = dict(prepared_digest=digest,settings=settings,versions=versions,input_files=inputs,
                        artifacts={name:file_record(path) for name,path in [('vert',vert),('face',face),('dx',dx),('spheres',attempt/'spheres.json')]})
        stage = attempt/'manifest.pending.json'
        _json(stage,manifest)
        status.update(stage='raw_validated',status='raw_validated')
        _json(attempt/'status.json',status)
        return stage
    except Exception as error:
        status.update(failure_category=type(error).__name__,message=str(error),artifact_evidence={p.name:file_record(p) for p in attempt.iterdir() if p.is_file()})
        _json(attempt/'status.json',status)
        raise


def prepare_with_descriptors(pdb, work, config):
    """Prepare once and return full atoms plus a validated Task8 manifest path."""
    from antigenify_surface.descriptors.bundle import compute_descriptors
    work = Path(work).resolve()
    work.mkdir(parents=True,exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix='prepare-',dir=work))
    status = dict(status='failed',stage='settings',graph_eligible=False,settings_sha256=_digest(config))
    pending = None
    try:
        status['source_pdb'] = file_record(pdb)
        _validate_settings(config)
        status['stage'] = 'chemistry'
        atoms = prepare_structure(Path(pdb).resolve(),attempt,config)
        if atoms.provenance['source_pdb'] != status['source_pdb']:
            raise ValueError('source PDB changed during chemistry preparation')
        status['stage'] = 'surface'
        pending = generate_surface_artifacts(atoms,attempt,config)
        status['stage'] = 'descriptors'
        # Final durable pathname is in the descriptor cache key. Publication remains
        # private to the attempt until all five families validate successfully.
        manifest = pending.with_name('manifest.json')
        os.replace(pending,manifest)
        try:
            values, valid, metadata = compute_descriptors(atoms,attempt,dict(config,descriptor_artifacts=str(manifest)))
        except Exception:
            os.replace(manifest,pending)
            raise
        status.update(status='descriptor_validated',stage='complete',manifest=file_record(manifest),
                      descriptor_rows=len(values),families=metadata['families'],cache_key=metadata['cache_key'])
        _json(attempt/'status.json',status)
        return atoms, manifest
    except Exception as error:
        status.update(failure_category=type(error).__name__,message=str(error))
        _json(attempt/'status.json',status)
        raise
