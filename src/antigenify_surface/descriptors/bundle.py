"""Heavy-atom surface targets and content-addressed atomic cache publication."""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from scipy.spatial import cKDTree
from antigenify_surface.preparation import PreparedAtoms
from .sasa import compute_sasa
from .mesh import parse_msms_mesh, map_msms_owners, mesh_descriptors, map_vertices
from .potential import sample_dx
from .regularize import regularize_mesh, MERGE_TOLERANCE_ANGSTROM

SCHEMA_VERSION = 2
FAMILIES = ['H', 'K', 'potential', 'SASA', 'hydropathy']
KYTE_DOOLITTLE = dict(ILE=4.5, VAL=4.2, LEU=3.8, PHE=2.8, CYS=2.5, MET=1.9, ALA=1.8, GLY=-0.4, THR=-0.7, SER=-0.8, TRP=-0.9, TYR=-1.3, PRO=-1.6, HIS=-3.2, GLU=-3.5, GLN=-3.5, ASP=-3.5, ASN=-3.5, LYS=-3.9, ARG=-4.5)


def cache_key(inputs: dict[str, str], config: dict, versions: dict) -> str:
    payload = json.dumps(dict(inputs=inputs, config=config, versions=versions), sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _metadata_digest(metadata: dict) -> str:
    payload = {name: value for name, value in metadata.items() if name != 'metadata_sha256'}
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _descriptor_versions(provider_versions: dict, sasa_provenance: dict) -> dict:
    versions = dict(provider_versions, bundle_schema=SCHEMA_VERSION, numpy=np.__version__)
    versions['implementation_sha256'] = {name: _sha(Path(__file__).with_name(name + '.py')) for name in ('bundle', 'sasa', 'mesh', 'potential', 'regularize')}
    versions['mdtraj'] = sasa_provenance['mdtraj_version']
    versions['sasa_worker'] = dict(sasa_provenance['worker_runtime'])
    return versions


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hydropathy(resnames: list[str]) -> np.ndarray:
    if set(resnames) - KYTE_DOOLITTLE.keys():
        raise ValueError('unsupported hydropathy residues: ' + str(set(resnames) - KYTE_DOOLITTLE.keys()))
    return np.asarray([KYTE_DOOLITTLE[name] for name in resnames], dtype=np.float64)


def _records(atoms):
    atoms.validate()
    rows = atoms.provenance.get('atom_records', [])
    records = {r['stable_id']: r for r in rows}
    if len(set(atoms.ids)) != len(atoms.ids) or len(records) != len(rows) or set(records) != set(atoms.ids):
        raise ValueError('prepared atom records require unique matching stable IDs')
    if any(r.get('element', '').upper() not in {'H', 'C', 'N', 'O', 'S'} for r in records.values()):
        raise ValueError('prepared records require an explicit supported element')
    for index, stable_id in enumerate(atoms.ids):
        if not np.allclose(records[stable_id]['xyz_angstrom'], atoms.xyz[index], rtol=0, atol=1e-6):
            raise ValueError('prepared record coordinates disagree with atom IDs')
    return records


def heavy_atom_view(atoms: PreparedAtoms) -> PreparedAtoms:
    """Return stable-ID-sorted heavy rows; retain full provider provenance separately."""
    records = _records(atoms)
    ids = sorted(i for i in atoms.ids if records[i]['element'].upper() != 'H')
    if not ids:
        raise ValueError('empty heavy atom view')
    index = {i: n for n, i in enumerate(atoms.ids)}
    selection = [index[i] for i in ids]
    provenance = deepcopy(atoms.provenance)
    provenance['full_prepared_atom_records'] = deepcopy(atoms.provenance['atom_records'])
    provenance['full_prepared_atom_ids'] = list(atoms.ids)
    provenance['atom_records'] = [deepcopy(records[i]) for i in ids]
    provenance['selected_heavy_atom_ids'] = ids
    result = PreparedAtoms(ids, atoms.xyz[selection].copy(), atoms.radii[selection].copy(), atoms.charges[selection].copy(), atoms.residue_index[selection].copy(), provenance)
    result.validate()
    return result


def prepared_digest(atoms: PreparedAtoms) -> str:
    records = _records(atoms)
    index = {i: n for n, i in enumerate(atoms.ids)}
    payload = [{ 'id': i, 'xyz': atoms.xyz[index[i]].tolist(), 'radius': float(atoms.radii[index[i]]), 'charge': float(atoms.charges[index[i]]), 'record': records[i]} for i in sorted(index)]
    return cache_key({}, {'prepared_atoms': payload}, {})


def apply_reconstructed_mask(valid, reconstructed):
    """Return *valid* with every target of a reconstructed atom set False."""

    valid = np.asarray(valid, dtype=bool)
    reconstructed = np.asarray(reconstructed, dtype=bool)
    if valid.ndim != 2:
        raise ValueError('valid must have shape (atoms, targets)')
    if reconstructed.shape != (valid.shape[0],):
        raise ValueError('reconstructed must have one entry per atom')
    return valid & ~reconstructed[:, None]


def validate_targets(values, valid):
    if values.ndim != 2 or values.shape[1] != 5 or valid.shape != values.shape or valid.dtype != np.bool_:
        raise ValueError('descriptor values/masks must have shape (N,5), boolean mask')
    if not valid.any(axis=0).all():
        raise ValueError('every descriptor family requires at least one valid surface target')
    if not np.isfinite(values).all() or np.any(values[~valid] != 0):
        raise ValueError('descriptor targets require finite values and zero invalid slots')


def save_cache(directory: Path, key: str, values, valid, metadata: dict):
    validate_targets(values, valid)
    if len(metadata['atom_ids']) != len(values) or len(set(metadata['atom_ids'])) != len(values):
        raise ValueError('cache requires one unique atom ID per row')
    if cache_key(metadata['inputs'], metadata['config'], metadata['versions']) != key:
        raise ValueError('cache provenance hash mismatch')
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / key
    if target.exists():
        load_cache(directory, key, metadata['atom_ids'])
        return
    with tempfile.TemporaryDirectory(prefix='.bundle-', dir=directory) as temporary:
        stage = Path(temporary) / 'entry'
        stage.mkdir()
        np.savez_compressed(stage/'arrays.npz', values=values, valid=valid)
        sidecar = dict(metadata, schema_version=SCHEMA_VERSION, cache_key=key, arrays_sha256=_sha(stage/'arrays.npz'))
        sidecar['metadata_sha256'] = _metadata_digest(sidecar)
        (stage/'metadata.json').write_text(json.dumps(sidecar, sort_keys=True, allow_nan=False))
        try:
            os.rename(stage, target)
        except OSError:
            if not target.exists():
                raise
            load_cache(directory, key, metadata['atom_ids'])


def load_cache(directory: Path, key: str, atom_ids: list[str]):
    target = directory/key
    metadata = json.loads((target/'metadata.json').read_text())
    if metadata.get('metadata_sha256') != _metadata_digest(metadata):
        raise ValueError('cache sidecar hash mismatch')
    if metadata.get('schema_version') != SCHEMA_VERSION or metadata.get('cache_key') != key or metadata.get('atom_ids') != atom_ids:
        raise ValueError('cache schema/key/atom-ID mismatch')
    if metadata.get('arrays_sha256') != _sha(target/'arrays.npz'):
        raise ValueError('cache array hash mismatch')
    if cache_key(metadata['inputs'], metadata['config'], metadata['versions']) != key:
        raise ValueError('cache provenance hash mismatch')
    with np.load(target/'arrays.npz', allow_pickle=False) as arrays:
        values, valid = arrays['values'].copy(), arrays['valid'].copy()
    validate_targets(values, valid)
    if len(values) != len(atom_ids):
        raise ValueError('cache row count mismatch')
    return values, valid, metadata


def build_masif_inputs(vertices, faces, potential, hydrophobicity, hbond, max_rho: float, max_patch_size: int) -> dict:
    """Assemble MaSIF branch inputs from an ALREADY-REGULARIZED surface mesh.

    Does not regularize or re-sample: vertices/faces must be the regularized
    mesh, and potential/hydrophobicity/hbond must already be aligned to those
    vertices. Regularization is a single upstream step in compute_descriptors.
    """
    import torch
    from ..masif.curvature import shape_index
    from ..masif.features import patch_features
    from ..masif.geodesic import geodesic_patches, vertex_normals

    curvature, _areas = mesh_descriptors(vertices, faces)
    # mesh_descriptors estimates mean curvature (cotangent Laplacian) and Gaussian
    # curvature (angle deficit) via two independent discretizations that do not
    # exactly agree pointwise on any real mesh -- verified directly: even a smooth
    # sphere has vertices with gaussian > mean**2, which masif.curvature.shape_index
    # rejects as an unrealizable (k1, k2) pair at its 1e-9 tolerance. This is
    # discretization noise, not corrupted data (see tests/test_regularize.py's
    # documented ~13-15% mean-curvature bias at icosphere valence-5 vertices), so
    # floor the discriminant at zero (equivalently cap Gaussian curvature at
    # mean**2) before treating the pair as principal curvatures.
    curvature = curvature.copy()
    curvature[:, 1] = np.minimum(curvature[:, 1], curvature[:, 0] ** 2)
    normals = vertex_normals(vertices, faces)
    patches = geodesic_patches(vertices, faces, normals, max_rho=max_rho, max_patch_size=max_patch_size)
    features = patch_features(patches=patches, vertices=vertices, normals=normals, shape_index=shape_index(curvature), potential=potential, hydrophobicity=hydrophobicity, hbond=hbond)
    return {
        'features': torch.from_numpy(features).float(),
        'rho': torch.from_numpy(patches.rho).float(),
        'theta': torch.from_numpy(patches.theta).float(),
        'mask': torch.from_numpy(patches.mask),
        'vertex_valid': torch.from_numpy(patches.mask.any(axis=1)),
        'max_rho': float(patches.max_rho),
    }


def compute_descriptors(atoms: PreparedAtoms, work: Path, config: dict):
    """Assemble bound provider artifacts. No provider geometry is repaired/generated here.

    descriptor_artifacts points to a JSON manifest containing paths, sha256 hashes,
    input_files (all structure/charge/radii/topology files), prepared_digest,
    versions and settings. Manifest settings must equal preparation config blocks.
    """
    heavy = heavy_atom_view(atoms)
    manifest_path = Path(config['descriptor_artifacts'])
    manifest = json.loads(manifest_path.read_text())
    if manifest['prepared_digest'] != prepared_digest(atoms):
        raise ValueError('provider artifacts are bound to a different prepared structure')
    if config['protonation']['pdb2pqr_force_field'] != 'CHARMM':
        raise ValueError('primary bundle requires CHARMM parameterization')
    scientific = {name: config[name] for name in ('protonation', 'ses', 'apbs')}
    if manifest['settings'] != scientific or config['ses'].get('automatic_radius_restart') is not False:
        raise ValueError('provider settings mismatch or MSMS no_rest policy missing')
    if config['hydropathy']['table'] != KYTE_DOOLITTLE:
        raise ValueError('hydropathy table differs from versioned Kyte-Doolittle scale')
    files = {**manifest['input_files'], **manifest['artifacts']}
    required = {'vert', 'face', 'dx', 'spheres', 'pqr', 'mol2', 'source_pdb', 'radii', 'charges', 'topology'}
    if not required <= files.keys():
        raise ValueError('manifest lacks required structural/radii/charge/topology inputs')
    inputs = {'prepared_atoms': prepared_digest(atoms), 'manifest': _sha(manifest_path)}
    for name, entry in files.items():
        actual = _sha(entry['path'])
        if actual != entry['sha256']:
            raise ValueError('provider artifact/input hash mismatch: ' + name)
        inputs[name] = actual
    # PQR/MOL2 paths must refer to the preparation actually supplied by caller.
    for name, field in [('pqr', 'prepared_pqr'), ('mol2', 'mol2')]:
        if _sha(atoms.provenance[field]) != inputs[name]:
            raise ValueError('prepared ' + name + ' differs from manifest')
    # SASA provider version is obtained before cache lookup, avoiding stale environment hits.
    sasa, sasa_provenance = compute_sasa(atoms, config['sasa'])
    versions = _descriptor_versions(manifest['versions'], sasa_provenance)
    key = cache_key(inputs, config, versions)
    cache = Path(work)/'descriptor-cache'
    if (cache/key).exists():
        return load_cache(cache, key, heavy.ids)
    vertices, faces, closest = parse_msms_mesh(Path(files['vert']['path']), Path(files['face']['path']))
    spheres = json.loads(Path(files['spheres']['path']).read_text())
    owners = map_msms_owners(closest, spheres, atoms.provenance['atom_records'], heavy.ids)
    reg_vertices, reg_faces, mesh_regularization = regularize_mesh(vertices, faces)
    # Regularization merges near-duplicate and drops unreferenced vertices without
    # moving them, so every regularized vertex coincides with an input vertex. Carry
    # per-original-vertex owners across by nearest input vertex; coincident originals
    # that merge share an MSMS closest-sphere, so this is exact for owner assignment.
    displacement, nearest = cKDTree(vertices).query(reg_vertices)
    if displacement.max() > MERGE_TOLERANCE_ANGSTROM:
        raise ValueError('regularized vertex does not coincide with an input MSMS vertex')
    owners = owners[nearest]
    curvature, areas = mesh_descriptors(reg_vertices, reg_faces)
    potential = sample_dx(Path(files['dx']['path']), reg_vertices)
    surface, observed = map_vertices(np.column_stack((curvature, potential)), areas, owners, len(heavy.ids))
    records = _records(heavy)
    values = np.column_stack((surface, [sasa[i] for i in heavy.ids], hydropathy([records[i]['source_residue_name'] for i in heavy.ids])))
    valid = np.column_stack((observed, np.ones((len(heavy.ids), 2), dtype=bool)))
    # Reconstructed side-chain atoms carry PDB2PQR-invented coordinates: they stay in the
    # graph for connectivity but must never serve as regression targets. `reconstructed`
    # is built by looking up each ID in heavy.ids order (not atom_records list order),
    # matching the row order of `values`/`valid` -- misaligning this would silently
    # invalidate the wrong atoms' targets.
    reconstructed = np.array([records[i].get('origin') == 'provider_reconstructed_heavy_atom' for i in heavy.ids], dtype=bool)
    valid = apply_reconstructed_mask(valid, reconstructed)
    values[~valid] = 0
    validate_targets(values, valid)
    metadata = dict(atom_ids=heavy.ids, surface_atom_ids=[i for i, present in zip(heavy.ids, observed[:, 0], strict=True) if present], families=FAMILIES, units=['angstrom^-1', 'angstrom^-2', 'kT/e', 'angstrom^2', 'Kyte-Doolittle'], inputs=inputs, config=config, versions=versions, sasa=sasa_provenance, prepared_provenance=atoms.provenance, reconstructed_heavy_atom_count=int(reconstructed.sum()), heavy_atom_count=len(heavy.ids), mesh_regularization=mesh_regularization)
    save_cache(cache, key, values, valid, metadata)
    return load_cache(cache, key, heavy.ids)
