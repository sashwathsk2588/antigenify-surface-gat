"""Explicit MDTraj Shrake–Rupley atom areas (all atoms occlude; no H aggregation)."""
from __future__ import annotations
import json
import platform
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np


def compute_sasa(atoms, settings: dict) -> tuple[dict[str, float], dict]:
    """Return stable-ID keyed Å² areas using explicitly configured elemental radii."""
    from antigenify_surface.preparation.legacy_features import _provider_python
    atoms.validate()
    records = {r['stable_id']: r for r in atoms.provenance['atom_records']}
    if len(records) != len(atoms.ids) or set(records) != set(atoms.ids):
        raise ValueError('SASA requires unique matching atom IDs')
    radii = settings['radii_nanometer']
    elements = [records[i]['element'].upper() for i in atoms.ids]
    if set(elements) - set(radii):
        raise ValueError('unknown SASA radii for elements: ' + str(set(elements) - set(radii)))
    if any(not np.isfinite(v) or v <= 0 for v in radii.values()):
        raise ValueError('SASA radii must be finite and positive')
    if settings['probe_radius_nanometer'] != 0.14 or settings['sphere_points'] != 960:
        raise ValueError('primary SASA requires 0.14 nm probe and 960 sphere points')
    payload = dict(ids=atoms.ids, xyz=(atoms.xyz / 10).tolist(), elements=elements, settings=settings)
    with tempfile.TemporaryDirectory(prefix='antigenify-sasa-') as scratch:
        source, dest = Path(scratch)/'input.json', Path(scratch)/'output.json'
        source.write_text(json.dumps(payload, allow_nan=False))
        result = subprocess.run([str(_provider_python(atoms)), str(Path(__file__).resolve()), str(source), str(dest)], capture_output=True, text=True, timeout=60)
        if result.returncode:
            raise RuntimeError('MDTraj SASA failed: ' + result.stderr[-4000:])
        data = json.loads(dest.read_text())
    areas = data['areas_angstrom2']
    if set(areas) != set(atoms.ids) or any(not np.isfinite(v) or v < 0 for v in areas.values()):
        raise ValueError('invalid SASA provider atom mapping/areas')
    return areas, dict(settings=settings, mdtraj_version=data['mdtraj_version'], worker_runtime=data['runtime_versions'], target_unit='angstrom^2', definition='strict atom area with all prepared atoms as occluders; hydrogen area is not aggregated')


def _worker(source, dest):
    import mdtraj as md
    data = json.loads(Path(source).read_text())
    top = md.Topology()
    residue = top.add_residue('MOL', top.add_chain())
    for stable_id, element in zip(data['ids'], data['elements'], strict=True):
        top.add_atom(stable_id, md.element.get_by_symbol(element), residue)
    trajectory = md.Trajectory(np.asarray(data['xyz'], dtype=np.float32)[None], top)
    settings = data['settings']
    areas = md.shrake_rupley(trajectory, probe_radius=settings['probe_radius_nanometer'], n_sphere_points=settings['sphere_points'], mode='atom', change_radii=settings['radii_nanometer'])[0] * 100
    Path(dest).write_text(json.dumps(dict(areas_angstrom2=dict(zip(data['ids'], map(float, areas), strict=True)), mdtraj_version=md.__version__, runtime_versions={'mdtraj': md.__version__, 'numpy': np.__version__, 'python': platform.python_version()})))


if __name__ == '__main__':
    _worker(*sys.argv[1:])
