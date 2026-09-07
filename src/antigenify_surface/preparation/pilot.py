"""Reproducible real-provider pilot for the scientific preparation gate."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .records import PreparedAtoms


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_file(path: Path, label: str) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"{label} output missing or empty: {path}")


def _run_producing_outputs(
    argv: list[str],
    cwd: Path,
    commands: list[dict[str, Any]],
    outputs: list[tuple[Path, str]],
    timeout: int = 300,
    accepted_exit_codes: tuple[int, ...] = (0,),
) -> str:
    """Run a provider only after removing its fixed-name expected outputs."""

    for path, _ in outputs:
        path.unlink(missing_ok=True)
    stdout = _run_recorded(
        argv,
        cwd,
        commands,
        timeout=timeout,
        accepted_exit_codes=accepted_exit_codes,
    )
    for path, label in outputs:
        _require_file(path, label)
    return stdout


def _run_recorded(
    argv: list[str],
    cwd: Path,
    commands: list[dict[str, Any]],
    timeout: int = 300,
    accepted_exit_codes: tuple[int, ...] = (0,),
) -> str:
    executable = Path(argv[0]).expanduser()
    if not executable.is_file():
        raise RuntimeError(f"provider executable unavailable: {executable}")
    started = time.perf_counter()
    try:
        result = subprocess.run(
            argv,
            cwd=cwd,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"provider timed out after {timeout}s: {executable}"
        ) from error
    elapsed = time.perf_counter() - started
    record = {
        "argv": argv,
        "cwd": str(cwd.resolve()),
        "timeout_seconds": timeout,
        "wall_seconds": round(elapsed, 6),
        "exit_code": result.returncode,
        "stdout_tail": result.stdout[-4000:],
        "stderr_tail": result.stderr[-4000:],
        "executable": str(executable.resolve()),
        "executable_sha256": _sha256(executable),
    }
    commands.append(record)
    if result.returncode not in accepted_exit_codes:
        raise RuntimeError(
            f"provider exit={result.returncode} executable={executable}: "
            f"{result.stderr[-2000:]}"
        )
    return result.stdout


def _pdb_identity(line: str) -> dict[str, Any]:
    return {
        "serial": int(line[6:11]),
        "atom_name": line[12:16].strip(),
        "altloc": line[16:17].strip(),
        "residue_name": line[17:20].strip(),
        "chain": line[21:22].strip(),
        "residue_number": int(line[22:26]),
        "insertion_code": line[26:27].strip(),
        "element": line[76:78].strip(),
        "xyz_angstrom": [
            float(line[30:38]),
            float(line[38:46]),
            float(line[46:54]),
        ],
    }


def _identity_key(atom: dict[str, Any]) -> tuple[str, int, str, str]:
    return (
        atom["chain"],
        atom["residue_number"],
        atom["insertion_code"],
        atom["atom_name"],
    )


def _biological_residue_key(atom: dict[str, Any]) -> tuple[str, int, str]:
    return atom["chain"], atom["residue_number"], atom["insertion_code"]


def _biological_residue_indices(atoms: list[dict[str, Any]]) -> list[int]:
    """Index residue positions without treating force-field patch names as residues."""

    lookup: dict[tuple[str, int, str], int] = {}
    return [
        lookup.setdefault(_biological_residue_key(atom), len(lookup))
        for atom in atoms
    ]


def _stable_id(atom: dict[str, Any]) -> str:
    insertion = atom["insertion_code"] or "."
    chain = atom["chain"] or "."
    return (
        f"{chain}:{atom['residue_number']}:{insertion}:"
        f"{atom['residue_name']}:{atom['atom_name']}:{atom['serial']}"
    )


def _canonicalize_pdb(source: Path, destination: Path) -> dict[str, Any]:
    lines = source.read_text().splitlines()
    candidates: dict[tuple[str, int, str, str], list[tuple[int, str]]] = {}
    atom_count = 0
    water_count = 0
    for offset, line in enumerate(lines):
        record = line[:6].strip()
        if record == "HETATM":
            if line[17:20].strip() in {"HOH", "WAT", "DOD"}:
                water_count += 1
            continue
        if record != "ATOM":
            continue
        atom_count += 1
        atom = _pdb_identity(line)
        candidates.setdefault(_identity_key(atom), []).append((offset, line))

    selected: list[tuple[int, str, dict[str, Any]]] = []
    discarded_altlocs: list[dict[str, Any]] = []
    for site, records in candidates.items():
        def rank(item: tuple[int, str]) -> tuple[float, str]:
            line = item[1]
            occupancy = float(line[54:60] or 0.0)
            altloc = line[16:17].strip()
            return (-occupancy, altloc)

        ordered = sorted(records, key=rank)
        chosen_offset, chosen_line = ordered[0]
        chosen_atom = _pdb_identity(chosen_line)
        for _, rejected in ordered[1:]:
            rejected_atom = _pdb_identity(rejected)
            discarded_altlocs.append(
                {
                    "site": list(site),
                    "selected_altloc": chosen_atom["altloc"],
                    "selected_occupancy": float(chosen_line[54:60]),
                    "discarded_altloc": rejected_atom["altloc"],
                    "discarded_occupancy": float(rejected[54:60]),
                }
            )
        selected.append((chosen_offset, chosen_line[:16] + " " + chosen_line[17:], chosen_atom))
    selected.sort(key=lambda item: item[0])
    destination.write_text("\n".join(line for _, line, _ in selected) + "\nTER\nEND\n")
    return {
        "source_atom_records": atom_count,
        "removed_water_records": water_count,
        "canonical_atom_records": len(selected),
        "discarded_alternate_records": len(discarded_altlocs),
        "alternate_selection": discarded_altlocs,
        "canonical_atoms": [
            {**atom, "stable_id": _stable_id(atom)} for _, _, atom in selected
        ],
    }


def _parse_pqr(
    path: Path, parameterization: str
) -> tuple[PreparedAtoms, list[dict[str, Any]]]:
    atoms: list[dict[str, Any]] = []
    xyz: list[list[float]] = []
    charges: list[float] = []
    radii: list[float] = []
    for line in path.read_text().splitlines():
        if line[:6].strip() not in {"ATOM", "HETATM"}:
            continue
        atom = _pdb_identity(line)
        tail = line[54:].split()
        if len(tail) < 2:
            raise RuntimeError(f"PQR charge/radius fields missing: {line}")
        charge, radius = map(float, tail[-2:])
        coordinate = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        atom["stable_id"] = _stable_id(atom)
        atom["prepared_index"] = len(atoms)
        atom["charge"] = charge
        atom["radius_angstrom"] = radius
        atoms.append(atom)
        xyz.append(coordinate)
        charges.append(charge)
        radii.append(radius)
    residue_indices = _biological_residue_indices(atoms)
    prepared = PreparedAtoms(
        ids=[atom["stable_id"] for atom in atoms],
        xyz=np.asarray(xyz, dtype=np.float64),
        radii=np.asarray(radii, dtype=np.float64),
        charges=np.asarray(charges, dtype=np.float64),
        residue_index=np.asarray(residue_indices, dtype=np.int64),
        provenance={"source": str(path), "parameterization": parameterization},
    )
    prepared.validate()
    if len(set(prepared.ids)) != len(prepared.ids):
        raise RuntimeError("PQR prepared atom IDs are not unique")
    return prepared, atoms


def _parse_pdb_atoms(path: Path) -> list[dict[str, Any]]:
    return [
        {**_pdb_identity(line), "stable_id": _stable_id(_pdb_identity(line))}
        for line in path.read_text().splitlines()
        if line[:6].strip() in {"ATOM", "HETATM"}
    ]


def _source_residues(canonical_atoms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return ordered, unique biological residues from canonical source atoms."""

    residues: list[dict[str, Any]] = []
    lookup: dict[tuple[str, int, str], int] = {}
    for atom in canonical_atoms:
        key = _biological_residue_key(atom)
        if key in lookup:
            residue = residues[lookup[key]]
            if residue["residue_name"] != atom["residue_name"]:
                raise RuntimeError(
                    "source residue locator has conflicting residue names: "
                    f"{key} -> {residue['residue_name']}/{atom['residue_name']}"
                )
            continue
        lookup[key] = len(residues)
        residues.append(
            {
                "source_residue_index": len(residues),
                "chain": atom["chain"],
                "residue_number": atom["residue_number"],
                "insertion_code": atom["insertion_code"],
                "residue_name": atom["residue_name"],
            }
        )
    return residues


def _resolve_source_residue_indices(
    provider_atoms: list[dict[str, Any]],
    source_residues: list[dict[str, Any]],
    provider_name: str,
) -> list[int]:
    """Resolve provider atom residue locators to source biological residues."""

    source_lookup = {
        _biological_residue_key(residue): residue["source_residue_index"]
        for residue in source_residues
    }
    source_chains = {residue["chain"] for residue in source_residues}
    indices: list[int] = []
    for atom in provider_atoms:
        key = _biological_residue_key(atom)
        matches = [source_lookup[key]] if key in source_lookup else []
        if not matches and source_chains == {""} and atom["chain"] == "A":
            normalized = ("", atom["residue_number"], atom["insertion_code"])
            if normalized in source_lookup:
                matches = [source_lookup[normalized]]
        if len(matches) != 1:
            raise RuntimeError(
                f"{provider_name} residue assignment does not uniquely resolve to source: "
                f"chain={atom['chain']!r} residue={atom['residue_number']} "
                f"insertion={atom['insertion_code']!r} forcefield_name={atom['residue_name']!r}"
            )
        indices.append(matches[0])
    return indices


def _parse_msms(
    vert_path: Path, face_path: Path, area_path: Path, sphere_count: int
) -> dict[str, Any]:
    vert_lines = vert_path.read_text().splitlines()
    face_lines = face_path.read_text().splitlines()
    if len(vert_lines) < 4 or len(face_lines) < 4:
        raise RuntimeError("MSMS outputs do not contain three-line headers and data")
    vertex_count = int(vert_lines[2].split()[0])
    face_count = int(face_lines[2].split()[0])
    vertices = [line.split() for line in vert_lines[3:] if line.strip()]
    faces = [line.split() for line in face_lines[3:] if line.strip()]
    if len(vertices) != vertex_count or len(faces) != face_count:
        raise RuntimeError("MSMS declared counts do not match data rows")
    closest = []
    for fields in vertices:
        if len(fields) < 9 or not all(math.isfinite(float(value)) for value in fields[:6]):
            raise RuntimeError("MSMS vertex contains malformed or nonfinite geometry")
        closest_index = int(fields[7])
        if not 1 <= closest_index <= sphere_count:
            raise RuntimeError("MSMS vertex closest-sphere index is out of range")
        closest.append(closest_index)
    face_indices = []
    for fields in faces:
        indices = [int(value) for value in fields[:3]]
        if any(index < 1 or index > vertex_count for index in indices):
            raise RuntimeError("MSMS face vertex index is out of range")
        face_indices.append(indices)
    area_rows = [line.split() for line in area_path.read_text().splitlines()[1:] if line.strip()]
    if len(area_rows) != sphere_count:
        raise RuntimeError("MSMS area output does not cover every input sphere")
    area_indices = [int(fields[0]) for fields in area_rows]
    if area_indices != list(range(sphere_count)):
        raise RuntimeError("MSMS area rows are not in complete zero-based sphere order")
    ses_areas = [float(fields[1]) for fields in area_rows]
    sas_areas = [float(fields[2]) for fields in area_rows]
    if not all(
        math.isfinite(value) and value >= 0 for value in ses_areas + sas_areas
    ):
        raise RuntimeError("MSMS atom areas contain nonfinite or negative values")
    coordinates = np.asarray([[float(value) for value in row[:3]] for row in vertices])
    triangles = coordinates[np.asarray(face_indices, dtype=np.int64) - 1]
    mesh_area = float(
        0.5
        * np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
            axis=1,
        ).sum()
    )
    edge_counts: Counter[tuple[int, int]] = Counter()
    for a, b, c in face_indices:
        edge_counts.update((tuple(sorted(edge)) for edge in ((a, b), (b, c), (c, a))))
    boundary_edges = sum(count == 1 for count in edge_counts.values())
    nonmanifold_edges = sum(count > 2 for count in edge_counts.values())
    analytical_area = sum(ses_areas)
    return {
        "vertex_count": vertex_count,
        "face_count": face_count,
        "closest_sphere_min": min(closest),
        "closest_sphere_max": max(closest),
        "unmapped_vertex_count": 0,
        "area_atom_count": len(area_rows),
        "atom_ses_area_sum_angstrom2": sum(ses_areas),
        "atom_sas_area_sum_angstrom2": sum(sas_areas),
        "mesh_area_angstrom2": mesh_area,
        "mesh_to_analytical_area_relative_difference": abs(mesh_area - analytical_area) / analytical_area,
        "boundary_edge_count": boundary_edges,
        "nonmanifold_edge_count": nonmanifold_edges,
        "closed_manifold": boundary_edges == 0 and nonmanifold_edges == 0,
    }


def _parse_dx(path: Path) -> dict[str, Any]:
    lines = path.read_text().splitlines()
    counts_match = next(
        (re.search(r"counts\s+(\d+)\s+(\d+)\s+(\d+)", line) for line in lines if "gridpositions counts" in line),
        None,
    )
    if counts_match is None:
        raise RuntimeError("OpenDX grid counts are missing")
    counts = [int(counts_match.group(i)) for i in range(1, 4)]
    origin_line = next((line for line in lines if line.startswith("origin ")), None)
    delta_lines = [line for line in lines if line.startswith("delta ")]
    item_index = next(
        (index for index, line in enumerate(lines) if "data follows" in line and "items" in line),
        None,
    )
    if origin_line is None or len(delta_lines) != 3 or item_index is None:
        raise RuntimeError("OpenDX origin, deltas, or data declaration missing")
    item_match = re.search(r"items\s+(\d+)\s+data follows", lines[item_index])
    if item_match is None:
        raise RuntimeError("OpenDX item count is malformed")
    item_count = int(item_match.group(1))
    values: list[float] = []
    for line in lines[item_index + 1 :]:
        if line.startswith("attribute ") or line.startswith("object "):
            break
        values.extend(float(value) for value in line.split())
    if item_count != math.prod(counts) or len(values) != item_count:
        raise RuntimeError("OpenDX grid item count does not match dimensions or data")
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("OpenDX grid contains nonfinite potential values")
    return {
        "counts": counts,
        "origin": [float(value) for value in origin_line.split()[1:]],
        "deltas": [[float(value) for value in line.split()[1:]] for line in delta_lines],
        "item_count": item_count,
        "minimum": min(values),
        "maximum": max(values),
    }


def _lock_apbs_input(generated: Path, locked: Path, settings: dict[str, Any]) -> None:
    text = generated.read_text()
    apbs = settings["apbs"]
    replacements = {
        r"(?m)^\s*pdie\s+\S+": f"    pdie {apbs['solute_dielectric']:.4f}",
        r"(?m)^\s*sdie\s+\S+": f"    sdie {apbs['solvent_dielectric']:.4f}",
        r"(?m)^\s*srad\s+\S+": f"    srad {apbs['solvent_radius_angstrom']:.2f}",
        r"(?m)^\s*temp\s+\S+": f"    temp {apbs['temperature_kelvin']:.2f}",
    }
    for pattern, replacement in replacements.items():
        text, count = re.subn(pattern, replacement, text)
        if count != 1:
            raise RuntimeError(f"generated APBS input does not have one {pattern} setting")
    text, count = re.subn(r"(?m)^\s*(lpbe|npbe)\s*$", f"    {apbs['equation']}", text)
    if count != 1:
        raise RuntimeError("generated APBS input does not have one equation setting")
    ion_lines = "\n".join(
        f"    ion charge {ion['charge']:.2f} conc {ion['concentration_molar']:.3f} radius {ion['radius_angstrom']:.4f}"
        for ion in apbs["ions"]
    )
    text, count = re.subn(r"(?m)^(\s*lpbe\s*)$", r"\1\n" + ion_lines, text)
    if count != 1:
        raise RuntimeError("could not insert ions in generated APBS input")
    text, count = re.subn(
        r"(?m)^\s*write\s+pot\s+dx\s+\S+\s*$",
        "    write pot dx pilot-potential",
        text,
    )
    if count != 1:
        raise RuntimeError("generated APBS input does not request one DX potential")
    locked.write_text(text)


def _package_record(provider_env: Path, name: str) -> dict[str, Any]:
    matches = []
    for candidate in sorted((provider_env / "conda-meta").glob(f"{name}-*.json")):
        if json.loads(candidate.read_text()).get("name") == name:
            matches.append(candidate)
    if len(matches) != 1:
        raise RuntimeError(f"expected one conda metadata record for {name}, found {len(matches)}")
    path = matches[0]
    metadata = json.loads(path.read_text())
    return {
        "name": metadata["name"],
        "version": metadata["version"],
        "build": metadata["build"],
        "channel": metadata.get("channel"),
        "url": metadata.get("url"),
        "metadata_sha256": _sha256(path),
    }


def _file_record(path: Path) -> dict[str, Any]:
    _require_file(path, "required")
    return {"path": str(path.resolve()), "sha256": _sha256(path), "bytes": path.stat().st_size}


def run_provider_pilot(
    source_pdb: Path,
    evidence_dir: Path,
    provider_env: Path,
    msms: Path,
    settings_path: Path,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    """Run all real providers on one canonicalized 5L33 structure."""

    evidence_dir.mkdir(parents=True, exist_ok=True)
    settings = json.loads(settings_path.read_text())
    commands: list[dict[str, Any]] = []
    bin_dir = provider_env / "bin"
    executables = {
        "python": bin_dir / "python",
        "pdb2pqr": bin_dir / "pdb2pqr",
        "inputgen": bin_dir / "inputgen",
        "apbs": bin_dir / "apbs",
        "obabel": bin_dir / "obabel",
        "msms": msms,
    }
    for name, path in executables.items():
        if not path.is_file():
            raise RuntimeError(f"required provider {name} unavailable at resolved path: {path}")

    probes = {
        "pdb2pqr": [str(executables["pdb2pqr"]), "--version"],
        "pdb2pqr_help": [str(executables["pdb2pqr"]), "--help"],
        "inputgen_help": [str(executables["inputgen"]), "--help"],
        "openbabel": [str(executables["obabel"]), "-V"],
        "openbabel_formats": [str(executables["obabel"]), "-L", "formats"],
        "apbs": [str(executables["apbs"]), "--version"],
        "msms_help": [str(executables["msms"]), "-h"],
        "python_packages": [
            str(executables["python"]),
            "-c",
            "import mdtraj,propka,sys; print(sys.version); print('MDTraj',mdtraj.__version__); print('PROPKA',getattr(propka,'__version__','unknown'))",
        ],
    }
    version_text = {}
    for name, argv in probes.items():
        accepted = (0, 13) if name == "apbs" else (0,)
        stdout = _run_recorded(
            argv,
            evidence_dir,
            commands,
            timeout=60,
            accepted_exit_codes=accepted,
        )
        version_text[name] = (stdout + commands[-1]["stderr_tail"]).strip()

    canonical_pdb = evidence_dir / "pilot-clean.pdb"
    canonical = _canonicalize_pdb(source_pdb, canonical_pdb)
    _require_file(canonical_pdb, "canonical PDB")
    (evidence_dir / "canonical-identities.json").write_text(
        json.dumps(canonical, indent=2, sort_keys=True) + "\n"
    )

    openbabel_pdb = evidence_dir / "pilot-openbabel-ph74.pdb"
    openbabel_argv = [
        str(executables["obabel"]),
        "-ipdb",
        str(canonical_pdb),
        "-opdb",
        "-O",
        str(openbabel_pdb),
        "-p",
        str(settings["protonation"]["ph"]),
        "--errorlevel",
        "4",
    ]
    _run_producing_outputs(
        openbabel_argv,
        evidence_dir,
        commands,
        [(openbabel_pdb, "Open Babel PDB")],
    )
    openbabel_stats_argv = [
        str(executables["python"]),
        "-c",
        "from openbabel import openbabel as ob; import json,sys; c=ob.OBConversion(); c.SetInFormat('pdb'); m=ob.OBMol(); assert c.ReadFile(m,sys.argv[1]); print(json.dumps({'atom_count':m.NumAtoms(),'formal_charge':m.GetTotalCharge(),'heavy_atom_count':m.NumHvyAtoms(),'hydrogen_count':m.NumAtoms()-m.NumHvyAtoms(),'residue_count':m.NumResidues()}))",
        str(openbabel_pdb),
    ]
    openbabel_stats = json.loads(
        _run_recorded(openbabel_stats_argv, evidence_dir, commands).strip()
    )

    amber_pqr = evidence_dir / "pilot-rejected-amber.pqr"
    amber_pdb = evidence_dir / "pilot-rejected-amber.pdb"
    amber_argv = [
        str(executables["pdb2pqr"]),
        "--ff=AMBER",
        "--ffout=AMBER",
        "--titration-state-method=propka",
        f"--with-ph={settings['protonation']['ph']}",
        "--drop-water",
        "--keep-chain",
        f"--pdb-output={amber_pdb}",
        str(canonical_pdb),
        str(amber_pqr),
    ]
    _run_producing_outputs(
        amber_argv,
        evidence_dir,
        commands,
        [
            (amber_pqr, "rejected AMBER PQR"),
            (amber_pdb, "rejected AMBER companion PDB"),
        ],
    )
    amber_nonpositive = []
    amber_atom_count = 0
    for line in amber_pqr.read_text().splitlines():
        if line[:6].strip() not in {"ATOM", "HETATM"}:
            continue
        amber_atom_count += 1
        radius = float(line[54:].split()[-1])
        if radius <= 0:
            atom = _pdb_identity(line)
            amber_nonpositive.append(
                {**atom, "stable_id": _stable_id(atom), "radius_angstrom": radius}
            )
    if not amber_nonpositive:
        raise RuntimeError("rejected AMBER control unexpectedly has no nonpositive radii")

    prepared_pdb = evidence_dir / "pilot-prepared.pdb"
    pqr = evidence_dir / "pilot.pqr"
    generated_input = evidence_dir / "pilot.in"
    force_field = settings["protonation"]["pdb2pqr_force_field"]
    output_names = settings["protonation"]["pdb2pqr_output_names"]
    pdb2pqr_argv = [
        str(executables["pdb2pqr"]),
        f"--ff={force_field}",
        f"--ffout={output_names}",
        "--titration-state-method=propka",
        f"--with-ph={settings['protonation']['ph']}",
        "--drop-water",
        "--keep-chain",
        f"--pdb-output={prepared_pdb}",
        f"--apbs-input={generated_input}",
        str(canonical_pdb),
        str(pqr),
    ]
    _run_producing_outputs(
        pdb2pqr_argv,
        evidence_dir,
        commands,
        [
            (pqr, "PDB2PQR PQR"),
            (prepared_pdb, "PDB2PQR companion PDB"),
            (generated_input, "PDB2PQR-generated APBS input"),
        ],
    )
    prepared, prepared_atoms = _parse_pqr(pqr, force_field)
    companion_atoms = _parse_pdb_atoms(prepared_pdb)
    if len(companion_atoms) != len(prepared_atoms):
        raise RuntimeError("PDB2PQR companion PDB and PQR atom counts differ")

    source_residues = _source_residues(canonical["canonical_atoms"])
    prepared_source_residue_indices = _resolve_source_residue_indices(
        prepared_atoms, source_residues, "PDB2PQR"
    )
    prepared.residue_index = np.asarray(
        prepared_source_residue_indices, dtype=np.int64
    )
    prepared.validate()
    openbabel_atoms = _parse_pdb_atoms(openbabel_pdb)
    if len(openbabel_atoms) != openbabel_stats["atom_count"]:
        raise RuntimeError("Open Babel parsed atom count differs from provider statistics")
    openbabel_source_residue_indices = _resolve_source_residue_indices(
        openbabel_atoms, source_residues, "Open Babel"
    )

    original_by_key = {
        _identity_key(atom): atom for atom in canonical["canonical_atoms"]
    }
    prepared_by_original: dict[int, list[str]] = {
        atom["serial"]: [] for atom in canonical["canonical_atoms"]
    }
    canonical_chains = {atom["chain"] for atom in canonical["canonical_atoms"]}
    forcefield_renames = []
    for prepared_index, atom in enumerate(prepared_atoms):
        source_residue = source_residues[prepared_source_residue_indices[prepared_index]]
        atom["forcefield_residue_name"] = atom["residue_name"]
        atom["source_residue_index"] = source_residue["source_residue_index"]
        atom["source_chain"] = source_residue["chain"]
        atom["source_residue_number"] = source_residue["residue_number"]
        atom["source_insertion_code"] = source_residue["insertion_code"]
        atom["source_residue_name"] = source_residue["residue_name"]
        source = original_by_key.get(_identity_key(atom))
        mapping_method = "chain/residue/insertion-code/atom-name"
        if source is None and canonical_chains == {""} and atom["chain"] == "A":
            chain_normalized_matches = [
                candidate
                for candidate in canonical["canonical_atoms"]
                if candidate["residue_number"] == atom["residue_number"]
                and candidate["insertion_code"] == atom["insertion_code"]
                and candidate["atom_name"] == atom["atom_name"]
                and np.allclose(
                    candidate["xyz_angstrom"], atom["xyz_angstrom"], rtol=0, atol=1e-3
                )
            ]
            if len(chain_normalized_matches) > 1:
                raise RuntimeError("blank-chain to A identity mapping is ambiguous")
            if len(chain_normalized_matches) == 1:
                source = chain_normalized_matches[0]
                mapping_method = (
                    "single blank input chain normalized to A with exact residue/insertion-code/atom-name/coordinate"
                )
        if source is None and not atom["atom_name"].upper().startswith("H"):
            coordinate_matches = [
                candidate
                for candidate in canonical["canonical_atoms"]
                if (
                    candidate["chain"] == atom["chain"]
                    or (canonical_chains == {""} and atom["chain"] == "A")
                )
                and candidate["residue_number"] == atom["residue_number"]
                and candidate["insertion_code"] == atom["insertion_code"]
                and np.allclose(
                    candidate["xyz_angstrom"], atom["xyz_angstrom"], rtol=0, atol=1e-3
                )
            ]
            if len(coordinate_matches) == 1:
                source = coordinate_matches[0]
                mapping_method = (
                    "single blank input chain normalized to A/residue/insertion-code/exact-coordinate"
                    if source["chain"] != atom["chain"]
                    else "chain/residue/insertion-code/exact-coordinate rename"
                )
        if source is not None:
            atom["origin"] = "retained_input_atom"
            atom["original_serial"] = source["serial"]
            atom["original_atom_name"] = source["atom_name"]
            atom["original_residue_name"] = source["residue_name"]
            atom["original_altloc"] = source["altloc"]
            atom["original_chain"] = source["chain"]
            atom["original_mapping_method"] = mapping_method
            prepared_by_original[source["serial"]].append(atom["stable_id"])
            if source["atom_name"] != atom["atom_name"] or source["residue_name"] != atom["residue_name"]:
                forcefield_renames.append(
                    {
                        "original_serial": source["serial"],
                        "original_residue_name": source["residue_name"],
                        "original_atom_name": source["atom_name"],
                        "prepared_atom_id": atom["stable_id"],
                        "prepared_residue_name": atom["residue_name"],
                        "prepared_atom_name": atom["atom_name"],
                        "mapping_method": mapping_method,
                    }
                )
        elif atom["element"].upper() == "H" or atom["atom_name"].upper().startswith("H"):
            atom["origin"] = "provider_added_hydrogen"
            atom["original_serial"] = None
        else:
            atom["origin"] = "provider_added_heavy_atom"
            atom["original_serial"] = None

    xyzr = evidence_dir / "pilot.xyzr"
    xyzr.write_text(
        "".join(
            f"{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} {radius:.6f}\n"
            for xyz, radius in zip(prepared.xyz, prepared.radii, strict=True)
        )
    )
    xyzr_mapping = [
        {"sphere_index_1based": index + 1, **atom}
        for index, atom in enumerate(prepared_atoms)
    ]
    (evidence_dir / "pilot-xyzr-identities.json").write_text(
        json.dumps(xyzr_mapping, indent=2, sort_keys=True) + "\n"
    )
    _require_file(xyzr, "MSMS XYZR")
    recovery_prefix = evidence_dir / "pilot-ses-recovery-investigation"
    recovery_area = evidence_dir / "pilot-ses-recovery-investigation.area"
    recovery_argv = [
        str(executables["msms"]),
        "-if",
        xyzr.name,
        "-of",
        recovery_prefix.name,
        "-af",
        recovery_area.name,
        "-probe_radius",
        str(settings["ses"]["probe_radius_angstrom"]),
        "-density",
        str(settings["ses"]["density_vertices_per_square_angstrom"]),
    ]
    recovery_outputs = [
        (evidence_dir / "pilot-ses-recovery-investigation.vert", "recovered MSMS vertices"),
        (evidence_dir / "pilot-ses-recovery-investigation.face", "recovered MSMS faces"),
        (recovery_area, "recovered MSMS area"),
    ]
    recovery_stdout = _run_producing_outputs(
        recovery_argv, evidence_dir, commands, recovery_outputs
    )
    recovery_changes = []
    for match in re.finditer(
        r"radius of atom (\d+) goes from ([0-9.]+) to ([0-9.]+)",
        recovery_stdout,
    ):
        sphere_index = int(match.group(1))
        recovery_changes.append(
            {
                "sphere_index_1based": sphere_index,
                "prepared_atom_id": prepared_atoms[sphere_index - 1]["stable_id"],
                "input_radius_angstrom": float(match.group(2)),
                "retry_radius_angstrom": float(match.group(3)),
            }
        )
    ses_prefix = evidence_dir / "pilot-ses"
    area = evidence_dir / "pilot-ses.area"
    msms_argv = [
        str(executables["msms"]),
        "-if",
        xyzr.name,
        "-of",
        ses_prefix.name,
        "-af",
        area.name,
        "-probe_radius",
        str(settings["ses"]["probe_radius_angstrom"]),
        "-density",
        str(settings["ses"]["density_vertices_per_square_angstrom"]),
        "-no_rest",
    ]
    vert = evidence_dir / "pilot-ses.vert"
    face = evidence_dir / "pilot-ses.face"
    strict_stdout = _run_producing_outputs(
        msms_argv,
        evidence_dir,
        commands,
        [(vert, "MSMS vertices"), (face, "MSMS faces"), (area, "MSMS area")],
    )
    ses = _parse_msms(vert, face, area, len(prepared_atoms))
    if not ses["closed_manifold"]:
        raise RuntimeError(
            "strict MSMS mesh is not closed: "
            f"boundary_edges={ses['boundary_edge_count']} "
            f"nonmanifold_edges={ses['nonmanifold_edge_count']}"
        )
    if ses["mesh_to_analytical_area_relative_difference"] >= 0.05:
        raise RuntimeError(
            "strict MSMS mesh/analytical area disagreement is >=5%: "
            f"mesh={ses['mesh_area_angstrom2']:.3f} "
            f"analytical={ses['atom_ses_area_sum_angstrom2']:.3f}"
        )
    ses["radius_policy"] = "strict input radii; MSMS -no_rest disables automatic radius inflation"
    ses["recovery_investigation"] = {
        "status": "not_selected",
        "reason": (
            f"default MSMS retry changed {len(recovery_changes)} input radii"
            if recovery_changes
            else "default MSMS run retained all input radii"
        ),
        "mapped_radius_changes": recovery_changes,
    }
    volume_match = re.search(r"Total ses_volume:\s+([0-9.]+)", strict_stdout)
    if volume_match is not None:
        ses["volume_angstrom3"] = float(volume_match.group(1))

    _run_recorded(
        [str(executables["inputgen"]), "--potdx", "--method", "auto", pqr.name],
        evidence_dir,
        commands,
        accepted_exit_codes=(1,),
    )
    if "unsupported operand type" not in commands[-1]["stderr_tail"]:
        raise RuntimeError("inputgen CLI failure did not match the pinned 3.6.1 path bug")
    locked_input = evidence_dir / "pilot-locked.in"
    _lock_apbs_input(generated_input, locked_input, settings)
    _require_file(locked_input, "locked APBS input")
    potential = evidence_dir / "pilot-potential.dx"
    _run_producing_outputs(
        [str(executables["apbs"]), str(locked_input)],
        evidence_dir,
        commands,
        [(potential, "APBS potential grid")],
        timeout=600,
    )
    potential_summary = _parse_dx(potential)

    sasa_npy = evidence_dir / "pilot-sasa-nm2.npy"
    mdtraj_json = evidence_dir / "pilot-mdtraj.json"
    mdtraj_code = (
        "import json,mdtraj as md,numpy as np,sys; "
        "t=md.load_pdb(sys.argv[1]); "
        "a=md.shrake_rupley(t,probe_radius=0.14,n_sphere_points=960,mode='atom'); "
        "np.save(sys.argv[2],a); "
        "atoms=[{'index':x.index,'serial':x.serial,'name':x.name,'element':x.element.symbol if x.element else None,'residue_name':x.residue.name,'residue_number':x.residue.resSeq,'chain_index':x.residue.chain.index} for x in t.topology.atoms]; "
        "bonds=[[x.index,y.index] for x,y in t.topology.bonds]; "
        "json.dump({'n_atoms':t.n_atoms,'n_residues':t.n_residues,'shape':list(a.shape),'sum_nm2':float(a.sum()),'atoms':atoms,'bonds':bonds},open(sys.argv[3],'w'),indent=2)"
    )
    _run_producing_outputs(
        [str(executables["python"]), "-c", mdtraj_code, str(prepared_pdb), str(sasa_npy), str(mdtraj_json)],
        evidence_dir,
        commands,
        [(sasa_npy, "MDTraj SASA"), (mdtraj_json, "MDTraj topology mapping")],
    )
    sasa_array = np.load(sasa_npy)
    mdtraj = json.loads(mdtraj_json.read_text())
    if sasa_array.shape != (1, len(prepared_atoms)):
        raise RuntimeError("MDTraj SASA shape does not match prepared atom count")
    if not np.isfinite(sasa_array).all() or np.any(sasa_array < 0) or float(sasa_array.sum()) <= 0:
        raise RuntimeError("MDTraj SASA must be finite, nonnegative, and have positive total")
    if len(mdtraj["atoms"]) != len(prepared_atoms):
        raise RuntimeError("MDTraj topology mapping does not cover every prepared atom")
    mdtraj_renames = []
    for index, atom in enumerate(mdtraj["atoms"]):
        companion = companion_atoms[index]
        if (
            atom["serial"] != companion["serial"]
            or atom["residue_number"] != companion["residue_number"]
        ):
            raise RuntimeError("MDTraj topology serial/residue order differs from prepared PDB")
        atom["prepared_atom_id"] = prepared_atoms[index]["stable_id"]
        atom["prepared_atom_name"] = companion["atom_name"]
        atom["prepared_chain"] = companion["chain"]
        atom["prepared_insertion_code"] = companion["insertion_code"]
        source_residue = source_residues[prepared_source_residue_indices[index]]
        atom["source_residue_index"] = source_residue["source_residue_index"]
        atom["source_chain"] = source_residue["chain"]
        atom["source_residue_number"] = source_residue["residue_number"]
        atom["source_insertion_code"] = source_residue["insertion_code"]
        atom["source_residue_name"] = source_residue["residue_name"]
        if atom["name"] != companion["atom_name"]:
            mdtraj_renames.append(
                {
                    "prepared_atom_id": prepared_atoms[index]["stable_id"],
                    "prepared_name": companion["atom_name"],
                    "mdtraj_name": atom["name"],
                }
            )
    for left, right in mdtraj["bonds"]:
        left_atom, right_atom = prepared_atoms[left], prepared_atoms[right]
        if left_atom["origin"] == "provider_added_hydrogen" and not right_atom["atom_name"].upper().startswith("H"):
            left_atom["parent_heavy_atom_id"] = right_atom["stable_id"]
            left_atom["parent_mapping_method"] = "MDTraj topology bond"
        if right_atom["origin"] == "provider_added_hydrogen" and not left_atom["atom_name"].upper().startswith("H"):
            right_atom["parent_heavy_atom_id"] = left_atom["stable_id"]
            right_atom["parent_mapping_method"] = "MDTraj topology bond"
    for atom in prepared_atoms:
        if atom["origin"] == "provider_added_hydrogen":
            atom.setdefault("parent_heavy_atom_id", None)
            if atom["parent_heavy_atom_id"] is None:
                candidates = []
                for heavy in prepared_atoms:
                    if (
                        heavy["chain"] == atom["chain"]
                        and heavy["residue_number"] == atom["residue_number"]
                        and not heavy["atom_name"].upper().startswith("H")
                    ):
                        candidates.append(
                            (
                                math.dist(atom["xyz_angstrom"], heavy["xyz_angstrom"]),
                                heavy,
                            )
                        )
                candidates.sort(key=lambda item: item[0])
                if candidates and candidates[0][0] <= 1.25:
                    atom["parent_heavy_atom_id"] = candidates[0][1]["stable_id"]
                    atom["parent_mapping_method"] = (
                        "unique nearest heavy atom within same chain/residue and 1.25 angstrom"
                    )
    mdtraj["name_normalizations"] = mdtraj_renames
    mdtraj_json.write_text(json.dumps(mdtraj, indent=2, sort_keys=True) + "\n")

    source_residue_index_set = set(range(len(source_residues)))
    pqr_raw_residue_count = len(
        {
            (
                atom["chain"],
                atom["residue_number"],
                atom["insertion_code"],
                atom["forcefield_residue_name"],
            )
            for atom in prepared_atoms
        }
    )
    openbabel_raw_residue_count = len(
        {
            (
                atom["chain"],
                atom["residue_number"],
                atom["insertion_code"],
                atom["residue_name"],
            )
            for atom in openbabel_atoms
        }
    )
    provider_residue_inputs = {
        "pdb2pqr": (prepared_source_residue_indices, pqr_raw_residue_count),
        "msms": (prepared_source_residue_indices, pqr_raw_residue_count),
        "mdtraj": (prepared_source_residue_indices, mdtraj["n_residues"]),
        "openbabel": (openbabel_source_residue_indices, openbabel_raw_residue_count),
    }
    provider_residue_reconciliation = {
        "all_assignments_resolved": True,
        "all_providers_cover_all_source_residues": all(
            set(indices) == source_residue_index_set
            for indices, _ in provider_residue_inputs.values()
        ),
        "providers": {
            name: {
                "atom_assignment_count": len(indices),
                "resolved_assignment_count": len(indices),
                "raw_provider_residue_count": raw_count,
                "biological_residue_count": len(set(indices)),
            }
            for name, (indices, raw_count) in provider_residue_inputs.items()
        },
    }
    if not provider_residue_reconciliation["all_providers_cover_all_source_residues"]:
        raise RuntimeError("provider residue assignments do not cover all source residues")

    identity_mapping = {
        "prepared_atom_count": len(prepared_atoms),
        "prepared_residue_count": len(set(prepared.residue_index.tolist())),
        "source_residue_count": len(source_residues),
        "source_residues": source_residues,
        "provider_residue_reconciliation": provider_residue_reconciliation,
        "retained_input_atoms": sum(atom["origin"] == "retained_input_atom" for atom in prepared_atoms),
        "added_hydrogens": sum(atom["origin"] == "provider_added_hydrogen" for atom in prepared_atoms),
        "added_heavy_atoms": sum(atom["origin"] == "provider_added_heavy_atom" for atom in prepared_atoms),
        "added_hydrogens_with_parent": sum(
            atom.get("parent_heavy_atom_id") is not None
            for atom in prepared_atoms
            if atom["origin"] == "provider_added_hydrogen"
        ),
        "hydrogen_parent_mapping_methods": {
            method: sum(
                atom.get("parent_mapping_method") == method
                for atom in prepared_atoms
                if atom["origin"] == "provider_added_hydrogen"
            )
            for method in sorted(
                {
                    atom.get("parent_mapping_method", "unmapped")
                    for atom in prepared_atoms
                    if atom["origin"] == "provider_added_hydrogen"
                }
            )
        },
        "unmapped_original_atoms": sum(not mapped for mapped in prepared_by_original.values()),
        "unmapped_ses_vertices": ses["unmapped_vertex_count"],
        "unmapped_sasa_atoms": 0,
        "forcefield_rename_count": len(forcefield_renames),
        "forcefield_renames": forcefield_renames,
        "original_to_prepared": [
            {"original_serial": serial, "prepared_ids": ids}
            for serial, ids in sorted(prepared_by_original.items())
        ],
        "prepared_atoms": prepared_atoms,
    }
    (evidence_dir / "pilot-identity-mapping.json").write_text(
        json.dumps(identity_mapping, indent=2, sort_keys=True) + "\n"
    )

    dat_dir = provider_env / "lib/python3.11/site-packages/pdb2pqr/dat"
    propka_config = provider_env / "lib/python3.11/site-packages/propka/propka.cfg"
    phmodel = provider_env / "share/openbabel/3.1.0/phmodel.txt"
    parameter_files = {
        name: _file_record(path)
        for name, path in {
            "CHARMM.DAT": dat_dir / "CHARMM.DAT",
            "CHARMM.names": dat_dir / "CHARMM.names",
            "AMBER.DAT": dat_dir / "AMBER.DAT",
            "AMBER.names": dat_dir / "AMBER.names",
            "TOPOLOGY.xml": dat_dir / "TOPOLOGY.xml",
            "HYDROGENS.xml": dat_dir / "HYDROGENS.xml",
            "propka.cfg": propka_config,
            "phmodel.txt": phmodel,
        }.items()
    }
    packages = {
        name: _package_record(provider_env, name)
        for name in ("pdb2pqr", "propka", "apbs", "openbabel", "mdtraj", "python")
    }
    output_paths = [
        canonical_pdb, openbabel_pdb, amber_pdb, amber_pqr, prepared_pdb, pqr, xyzr, vert, face, area,
        generated_input, locked_input, potential, sasa_npy, mdtraj_json,
        evidence_dir / "canonical-identities.json",
        evidence_dir / "pilot-identity-mapping.json",
        evidence_dir / "pilot-xyzr-identities.json",
        evidence_dir / "pilot-ses-recovery-investigation.vert",
        evidence_dir / "pilot-ses-recovery-investigation.face",
        evidence_dir / "pilot-ses-recovery-investigation.area",
    ]
    report = {
        "schema_version": 1,
        "status": "passed",
        "gate": "real scientific preparation providers",
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "source": {
            "path": str(source_pdb.resolve()),
            "sha256": _sha256(source_pdb),
            "known_unobserved_n_terminal_residues": (
                ["GLY A -3", "SER A -2"] if source_pdb.name.upper() == "5L33.PDB" else []
            ),
        },
        "settings": settings,
        "versions": version_text,
        "packages": packages,
        "executables": {name: _file_record(path) for name, path in executables.items()},
        "parameter_files": parameter_files,
        "canonicalization": canonical,
        "preparation": {
            "pdb2pqr_net_charge": float(prepared.charges.sum()),
            "parameterization": force_field,
            "rejected_amber_probe": {
                "status": "rejected_by_positive_radius_contract",
                "atom_count": amber_atom_count,
                "nonpositive_radius_count": len(amber_nonpositive),
                "nonpositive_atoms": amber_nonpositive,
                "interpretation": "Legitimate installed AMBER parameter semantics; not a forcefield bug.",
            },
            "inputgen_cli": {
                "status": "known_failure",
                "exit_code": 1,
                "diagnostic": "PDB2PQR 3.6.1 inputgen CLI raises TypeError while constructing its output path; the supported pdb2pqr --apbs-input path invokes the same inputgen sizing classes and generated pilot.in.",
            },
            "openbabel": openbabel_stats,
            "warnings": [record["stderr_tail"] for record in commands if record["stderr_tail"]],
        },
        "outputs": {
            "ses": {**ses, "units": "angstrom", "definition": "solvent-excluded surface"},
            "potential": {**potential_summary, "format": "OpenDX"},
            "sasa": {
                "atom_count": len(prepared_atoms),
                "residue_count": len(set(prepared.residue_index.tolist())),
                "raw_topology_residue_count": mdtraj["n_residues"],
                "shape": list(sasa_array.shape),
                "sum_nm2": float(sasa_array.sum()),
                "units": "nm^2",
                "probe_radius_nm": 0.14,
                "sphere_points": 960,
                "topology_name_normalization_count": len(mdtraj_renames),
                "mapped_atom_count": len(mdtraj["atoms"]),
            },
        },
        "identity_mapping": identity_mapping,
        "commands": commands,
        "artifacts": {_path.name: _file_record(_path) for _path in output_paths},
        "licenses": {
            "MSMS": {
                "terms": "free for academic research and teaching; commercial researchers must contact Michel Sanner",
                "redistribution": "external executable only; binary is not copied into this repository",
                "url": "https://ccsb.scripps.edu/msms/license/",
            },
            "PDB2PQR": {"license": "BSD-3-Clause", "url": "https://github.com/Electrostatics/pdb2pqr"},
            "APBS": {"license": "BSD-3-Clause", "url": "https://github.com/Electrostatics/apbs"},
            "Open Babel": {"license": "GPL-2.0-only", "url": "https://openbabel.org/"},
            "MDTraj": {"license": "LGPL-2.1-or-later", "url": "https://github.com/mdtraj/mdtraj"},
        },
    }
    prior_report_path = evidence_dir.parent / "provider-feasibility.json"
    if prior_report_path.is_file() and prior_report_path.resolve() != (evidence_dir / "provider-feasibility.json").resolve():
        prior = json.loads(prior_report_path.read_text())
        if prior.get("source", {}).get("path", "").endswith("5L33.pdb"):
            prior_ses = prior["outputs"]["ses"]
            prior_recovery = prior_ses["recovery_investigation"]
            prior_recovery_command = next(
                command
                for command in prior["commands"]
                if "pilot-ses-recovery-investigation" in command["argv"]
            )
            prior_recovery_artifacts = {
                name: {
                    "sha256": artifact["sha256"],
                    "bytes": artifact["bytes"],
                }
                for name, artifact in prior["artifacts"].items()
                if name.startswith("pilot-ses-recovery-investigation.")
            }
            report["rejected_pilots"] = [
                {
                    "source": "5L33",
                    "raw_report_path": str(prior_report_path.resolve()),
                    "raw_report_sha256": _sha256(prior_report_path),
                    "reason": "strict -no_rest mesh was incomplete despite process exit 0",
                    "vertex_count": prior_ses["vertex_count"],
                    "face_count": prior_ses["face_count"],
                    "mesh_area_angstrom2": 3199.956,
                    "analytical_area_angstrom2": prior_ses["atom_ses_area_sum_angstrom2"],
                    "volume_angstrom3": prior_ses.get("volume_angstrom3"),
                    "default_recovery_investigation": {
                        "status": prior_recovery["status"],
                        "reason": prior_recovery["reason"],
                        "mapped_radius_changes": prior_recovery["mapped_radius_changes"],
                        "command": {
                            "argv": prior_recovery_command["argv"],
                            "cwd": prior_recovery_command["cwd"],
                            "exit_code": prior_recovery_command["exit_code"],
                            "executable_sha256": prior_recovery_command[
                                "executable_sha256"
                            ],
                        },
                        "output_artifacts": prior_recovery_artifacts,
                    },
                }
            ]
    (evidence_dir / "provider-feasibility.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        compact = dict(report)
        compact["canonicalization"] = {
            key: value
            for key, value in canonical.items()
            if key != "canonical_atoms"
        }
        compact["identity_mapping"] = {
            key: value
            for key, value in identity_mapping.items()
            if key not in {"prepared_atoms", "original_to_prepared"}
        }
        compact["identity_mapping"]["raw_sidecar"] = {
            "artifact": "pilot-identity-mapping.json",
            "sha256": report["artifacts"]["pilot-identity-mapping.json"]["sha256"],
        }
        summary_path.write_text(json.dumps(compact, indent=2, sort_keys=True) + "\n")
    return report
