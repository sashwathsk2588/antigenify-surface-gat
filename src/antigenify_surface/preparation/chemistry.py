"""Prepared chemistry with stable biological atom identities.

The identity and atom-preservation rules in this module are project code. Provider
chemistry is executed by PDB2PQR/Open Babel and remains subject to their licenses.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .records import PreparedAtoms


SUPPORTED_RESIDUES = frozenset(
    {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
     "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"}
)
SUPPORTED_ELEMENTS = frozenset({"C", "N", "O", "S", "H"})


class CanonicalRecords(list[dict[str, Any]]):
    """Canonical PDB records with explicit alternate-location provenance."""

    def __init__(self, values: Iterable[dict[str, Any]], provenance: dict[str, Any]):
        super().__init__(values)
        self.provenance = provenance


def stable_atom_id(chain: str, residue: int, insertion: str, name: str) -> str:
    """Encode a provider-independent biological atom locator without ambiguity."""

    return json.dumps([chain, int(residue), insertion, name], separators=(",", ":"))


def _element_from_name(name: str) -> str:
    letters = "".join(character for character in name if character.isalpha())
    return letters[:1].upper()


def _pdb_record(line: str) -> dict[str, Any]:
    name = line[12:16].strip()
    declared_element = line[76:78].strip().upper()
    element = declared_element if declared_element.isalpha() else _element_from_name(name)
    return {
        "serial": int(line[6:11]),
        "atom_name": name,
        "altloc": line[16:17].strip(),
        "residue_name": line[17:20].strip().upper(),
        "chain": line[21:22].strip(),
        "residue_number": int(line[22:26]),
        "insertion_code": line[26:27].strip(),
        "element": element,
        "xyz_angstrom": [float(line[30:38]), float(line[38:46]), float(line[46:54])],
        "occupancy": float(line[54:60].strip() or 0.0),
    }


def _site(record: dict[str, Any]) -> tuple[str, int, str, str]:
    return (
        record["chain"],
        record["residue_number"],
        record["insertion_code"],
        record["atom_name"],
    )


def _canonicalize_pdb(source: Path, destination: Path) -> CanonicalRecords:
    """Select one conformer per atom site and document every dropped alternate."""

    candidates: dict[tuple[str, int, str, str], list[tuple[int, str, dict[str, Any]]]] = {}
    unsupported_hetero_residues: set[str] = set()
    for offset, line in enumerate(source.read_text().splitlines()):
        record_type = line[:6].strip()
        if record_type == "HETATM":
            residue_name = line[17:20].strip().upper()
            if residue_name not in {"HOH", "WAT", "DOD"}:
                unsupported_hetero_residues.add(residue_name)
            continue
        if record_type != "ATOM":
            continue
        record = _pdb_record(line)
        candidates.setdefault(_site(record), []).append((offset, line, record))
    if unsupported_hetero_residues:
        raise ValueError(
            f"unsupported HETATM residue records: {sorted(unsupported_hetero_residues)}"
        )
    if not candidates:
        raise ValueError(f"PDB contains no protein ATOM records: {source}")

    selected: list[tuple[int, str, dict[str, Any]]] = []
    dropped: list[dict[str, Any]] = []
    for site, records in candidates.items():
        ordered = sorted(
            records,
            key=lambda item: (
                -item[2]["occupancy"],
                0 if item[2]["altloc"] == "" else 1,
                item[2]["altloc"],
            ),
        )
        chosen = ordered[0]
        chosen_record = chosen[2]
        for rejected in ordered[1:]:
            dropped.append(
                {
                    "site": list(site),
                    "selected_altloc": chosen_record["altloc"],
                    "selected_occupancy": chosen_record["occupancy"],
                    "discarded_altloc": rejected[2]["altloc"],
                    "discarded_occupancy": rejected[2]["occupancy"],
                }
            )
        # Clear altloc without changing the rest of the fixed-width record.
        selected.append((chosen[0], chosen[1][:16] + " " + chosen[1][17:], chosen_record))
    selected.sort(key=lambda item: item[0])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(item[1] for item in selected) + "\nTER\nEND\n")
    values = [item[2] for item in selected]
    return CanonicalRecords(
        values,
        {
            "source": str(source.resolve()),
            "selected_atom_count": len(values),
            "dropped_alternate_count": len(dropped),
            "dropped_alternates": dropped,
        },
    )


def _is_hydrogen(record: dict[str, Any]) -> bool:
    return record["element"].upper() == "H" or record["atom_name"].lstrip("0123456789").upper().startswith("H")


def _same_residue(provider: dict[str, Any], source: dict[str, Any], source_chains: set[str]) -> bool:
    chain_matches = provider["chain"] == source["chain"]
    if source_chains == {""} and provider["chain"] == "A":
        chain_matches = True
    return (
        chain_matches
        and provider["residue_number"] == source["residue_number"]
        and provider["insertion_code"] == source["insertion_code"]
    )


def _map_prepared_records(
    source_records: list[dict[str, Any]], provider_records: list[dict[str, Any]]
) -> tuple[PreparedAtoms, list[dict[str, Any]]]:
    """Map provider atoms by preserved locators, failing ambiguous or heavy-atom changes."""

    unsupported_residues = sorted({record["residue_name"] for record in source_records} - SUPPORTED_RESIDUES)
    unsupported_elements = sorted({record["element"] for record in source_records} - SUPPORTED_ELEMENTS)
    if unsupported_residues:
        raise ValueError(f"unsupported protein residues: {unsupported_residues}")
    if unsupported_elements:
        raise ValueError(f"unsupported protein elements: {unsupported_elements}")

    source_chains = {record["chain"] for record in source_records}
    residues: dict[tuple[str, int, str], int] = {}
    for record in source_records:
        key = (record["chain"], record["residue_number"], record["insertion_code"])
        residues.setdefault(key, len(residues))

    used_source: set[int] = set()
    mapped: list[dict[str, Any]] = []
    ids: list[str] = []
    residue_indices: list[int] = []
    for provider in provider_records:
        residue_candidate_indices = [
            index
            for index, source in enumerate(source_records)
            if _same_residue(provider, source, source_chains)
        ]
        if not residue_candidate_indices:
            raise RuntimeError(
                "provider residue does not resolve to a biological residue: "
                f"{provider['chain']!r}/{provider['residue_number']}/{provider['insertion_code']!r}"
            )
        source_residue_keys = {
            (candidate["chain"], candidate["residue_number"], candidate["insertion_code"], candidate["residue_name"])
            for candidate in (source_records[index] for index in residue_candidate_indices)
        }
        if len(source_residue_keys) != 1:
            raise RuntimeError("provider residue mapping is ambiguous")
        source_residue = source_records[residue_candidate_indices[0]]

        source_atom = None
        source_index = None
        origin = "provider_added_hydrogen"
        mapping_method = "biological residue locator"
        provider_is_hydrogen = _is_hydrogen(provider)
        identity_candidates = [
            index
            for index in residue_candidate_indices
            if _is_hydrogen(source_records[index]) == provider_is_hydrogen
        ]
        exact = [
            index
            for index in identity_candidates
            if source_records[index]["atom_name"] == provider["atom_name"]
        ]
        if len(exact) == 1:
            source_index = exact[0]
            source_atom = source_records[source_index]
            mapping_method = "chain/residue/insertion/name"
        elif len(exact) > 1:
            raise RuntimeError("provider atom name mapping is ambiguous")
        elif not provider_is_hydrogen:
            coordinate = np.asarray(provider["xyz_angstrom"], dtype=np.float64)
            coordinate_matches = [
                index
                for index in identity_candidates
                if np.allclose(
                    source_records[index]["xyz_angstrom"], coordinate, rtol=0, atol=1e-3
                )
            ]
            if len(coordinate_matches) != 1:
                raise RuntimeError(
                    "provider added or ambiguously renamed a heavy atom: "
                    f"{provider['residue_name']} {provider['atom_name']}"
                )
            source_index = coordinate_matches[0]
            source_atom = source_records[source_index]
            mapping_method = "chain/residue/insertion/exact-coordinate rename"
        else:
            coordinate = np.asarray(provider["xyz_angstrom"], dtype=np.float64)
            coordinate_matches = [
                index
                for index in identity_candidates
                if np.allclose(
                    source_records[index]["xyz_angstrom"], coordinate, rtol=0, atol=1e-3
                )
            ]
            if len(coordinate_matches) == 1:
                source_index = coordinate_matches[0]
                source_atom = source_records[source_index]
                mapping_method = "chain/residue/insertion/exact-coordinate hydrogen rename"
            elif len(coordinate_matches) > 1:
                raise RuntimeError("provider hydrogen coordinate mapping is ambiguous")

        if source_atom is not None:
            assert source_index is not None
            if source_index in used_source:
                raise RuntimeError("multiple provider atoms mapped to one input atom")
            used_source.add(source_index)
            origin = "retained_input_atom"

        stable_name = source_atom["atom_name"] if source_atom is not None else provider["atom_name"]
        source_key = (
            source_residue["chain"],
            source_residue["residue_number"],
            source_residue["insertion_code"],
        )
        atom_id = stable_atom_id(*source_key, stable_name)
        record = {
            **provider,
            "stable_id": atom_id,
            "origin": origin,
            "mapping_method": mapping_method,
            "source_chain": source_residue["chain"],
            "source_residue_number": source_residue["residue_number"],
            "source_insertion_code": source_residue["insertion_code"],
            "source_residue_name": source_residue["residue_name"],
            "source_atom_name": stable_name if source_atom is not None else None,
        }
        mapped.append(record)
        ids.append(atom_id)
        residue_indices.append(residues[source_key])

    source_atom_indices = set(range(len(source_records)))
    dropped = sorted(source_atom_indices - used_source)
    if dropped:
        names = [source_records[index]["atom_name"] for index in dropped[:10]]
        raise RuntimeError(f"provider dropped {len(dropped)} input protein atoms: {names}")
    if len(set(ids)) != len(ids):
        raise RuntimeError("prepared stable atom identities are not unique")

    atoms = PreparedAtoms(
        ids=ids,
        xyz=np.asarray([record["xyz_angstrom"] for record in mapped], dtype=np.float64),
        radii=np.asarray([record["radius_angstrom"] for record in mapped], dtype=np.float64),
        charges=np.asarray([record["charge"] for record in mapped], dtype=np.float64),
        residue_index=np.asarray(residue_indices, dtype=np.int64),
        provenance={
            "atom_records": mapped,
            "added_hydrogens": sum(record["origin"] == "provider_added_hydrogen" for record in mapped),
            "retained_input_hydrogens": sum(
                record["origin"] == "retained_input_atom" and _is_hydrogen(record)
                for record in mapped
            ),
            "added_heavy_atoms": 0,
            "dropped_protein_atoms": 0,
        },
    )
    atoms.validate()
    return atoms, mapped


def _parse_pqr(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if line[:6].strip() not in {"ATOM", "HETATM"}:
            continue
        record = _pdb_record(line)
        fields = line[54:].split()
        if len(fields) < 2:
            raise RuntimeError(f"PQR charge/radius fields missing: {line}")
        record["charge"] = float(fields[-2])
        record["radius_angstrom"] = float(fields[-1])
        records.append(record)
    if not records:
        raise RuntimeError(f"PQR contains no atoms: {path}")
    return records


def _run(argv: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
    from .runner import run_recorded
    return run_recorded(argv, cwd, timeout)


def _canonicalize_mol2(
    raw: Path, destination: Path, prepared_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Rewrite only MOL2 substructure labels to biological source residues."""

    output: list[str] = []
    evidence: list[dict[str, Any]] = []
    section = ""
    unused = set(range(len(prepared_records)))
    for line in raw.read_text().splitlines():
        if line.startswith("@<TRIPOS>"):
            section = line.removeprefix("@<TRIPOS>").strip().upper()
            output.append(line)
            continue
        if section != "ATOM" or not line.strip():
            output.append(line)
            continue
        fields = line.split()
        if len(fields) < 8:
            raise RuntimeError(f"malformed Open Babel MOL2 atom row: {line}")
        coordinate = np.asarray([float(value) for value in fields[2:5]])
        residue_number = int(fields[6])
        candidates = [
            index for index in unused
            if prepared_records[index]["residue_number"] == residue_number
            and prepared_records[index]["atom_name"] == fields[1]
            and np.allclose(prepared_records[index]["xyz_angstrom"], coordinate, rtol=0, atol=1e-3)
        ]
        if len(candidates) != 1:
            raise RuntimeError(
                "Open Babel MOL2 atom mapping is ambiguous: "
                f"residue={residue_number} name={fields[1]} matches={len(candidates)}"
            )
        index = candidates[0]
        unused.remove(index)
        biological = prepared_records[index]["source_residue_name"]
        evidence.append(
            {
                "mol2_atom_id": int(fields[0]),
                "prepared_stable_id": prepared_records[index].get("stable_id"),
                "forcefield_residue_name": fields[7],
                "biological_residue_name": biological,
                "residue_number": residue_number,
                "atom_name": fields[1],
                "mapping_method": "residue/name/exact-coordinate",
            }
        )
        fields[7] = f"{biological}{residue_number}"
        charge = fields[8] if len(fields) > 8 else "0.0000"
        output.append(
            f"{int(fields[0]):7d} {fields[1]:<8s} {float(fields[2]):10.4f}"
            f" {float(fields[3]):10.4f} {float(fields[4]):10.4f} {fields[5]:<6s}"
            f" {residue_number:4d} {fields[7]:<8s} {float(charge):10.4f}"
        )
    if unused:
        raise RuntimeError(f"Open Babel MOL2 dropped {len(unused)} prepared atoms")
    destination.write_text("\n".join(output) + "\n")
    return evidence


def _attach_hydrogen_parents(mol2, records, mapping):
    """Resolve canonical bond endpoints by MOL2 IDs, never by prepared row order."""
    from .legacy_features import _parse_mol2
    mol_rows, bonds = _parse_mol2(mol2)
    by_id = {row['stable_id']: row for row in records}
    bridge = {row['mol2_atom_id']: row['prepared_stable_id'] for row in mapping}
    if (len(by_id) != len(records) or len(bridge) != len(mapping)
            or set(bridge) != {row['mol2_id'] for row in mol_rows}
            or len(set(bridge.values())) != len(bridge) or set(bridge.values()) != set(by_id)):
        raise ValueError('MOL2 identity mapping requires complete unique stable IDs')
    neighbors = {stable_id: set() for stable_id in by_id}
    for a, b, _ in bonds:
        left, right = bridge[mol_rows[a]['mol2_id']], bridge[mol_rows[b]['mol2_id']]
        neighbors[left].add(right)
        neighbors[right].add(left)
    for mol_row in mol_rows:
        if mol_row['element'] != by_id[bridge[mol_row['mol2_id']]]['element'].upper():
            raise ValueError('MOL2 identity mapping element mismatch')
    for stable_id, row in by_id.items():
        if row['element'].upper() == 'H':
            heavy = [i for i in neighbors[stable_id] if by_id[i]['element'].upper() != 'H']
            if len(heavy) != 1:
                raise ValueError(f'hydrogen requires exactly one mapped bonded heavy parent: {stable_id}')
            row['parent_heavy_atom_id'] = heavy[0]
            row['parent_mapping_method'] = 'canonical MOL2 topology bond'


def prepare_structure(pdb: Path, work: Path, config: dict) -> PreparedAtoms:
    """Prepare a PDB with CHARMM and write the aligned canonical ``protein.mol2``."""

    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    canonical = _canonicalize_pdb(Path(pdb), work / "canonical.pdb")
    provider_setting = config.get("provider_environment") or os.environ.get("ANTIGENIFY_PROVIDER_ENV")
    if not provider_setting:
        raise RuntimeError("provider_environment or ANTIGENIFY_PROVIDER_ENV is required")
    provider_env = Path(provider_setting).resolve()
    if not provider_env.is_dir():
        raise RuntimeError(f"provider environment is unavailable: {provider_env}")
    timeout = int(config.get("timeout_seconds", 60))
    if timeout < 1 or timeout > 60:
        raise ValueError("timeout_seconds must be between 1 and 60")
    protonation = config.get("protonation", config)
    force_field = protonation.get("pdb2pqr_force_field", "CHARMM")
    if force_field != "CHARMM":
        raise ValueError("the compatibility preparation requires the accepted CHARMM parameterization")
    ph = float(protonation.get("ph", 7.4))
    generated = work / "generated.in"
    pqr = work / "prepared.pqr"
    companion = work / "prepared.pdb"
    pdb2pqr = provider_env / "bin" / "pdb2pqr"
    obabel = provider_env / "bin" / "obabel"
    for executable in (pdb2pqr, obabel):
        if not executable.is_file():
            raise RuntimeError(f"required provider is unavailable: {executable}")
    # Freeze the scientific resources and observed runtime before either chemistry
    # provider consumes them. The raw stage must match this applied snapshot.
    from .raw import _runtime_inputs
    from .runner import file_record
    resources_before, versions_before = _runtime_inputs(provider_env, work, timeout)
    chemistry_runtime = {"resources": resources_before, "versions": versions_before}
    runtime_snapshot = work / "chemistry-runtime.json"
    runtime_snapshot.write_text(json.dumps(chemistry_runtime, indent=2, sort_keys=True) + "\n")
    generated.unlink(missing_ok=True)
    pqr.unlink(missing_ok=True)
    companion.unlink(missing_ok=True)
    _run(
        [
            str(pdb2pqr),
            "--ff=CHARMM",
            "--ffout=CHARMM",
            "--titration-state-method=propka",
            f"--with-ph={ph}",
            "--drop-water",
            "--keep-chain",
            f"--pdb-output={companion}",
            f"--apbs-input={generated}",
            str(work / "canonical.pdb"),
            str(pqr),
        ],
        work,
        timeout,
    )
    if not generated.is_file() or not generated.stat().st_size:
        raise RuntimeError("PDB2PQR did not produce same-run APBS input")
    atoms, mapped = _map_prepared_records(list(canonical), _parse_pqr(pqr))
    atoms.provenance.update(
        {
            "canonicalization": canonical.provenance,
            "parameterization": "CHARMM",
            "ph": ph,
            "provider_python": str(provider_env / "bin" / "python"),
            "prepared_pdb": str(companion.resolve()),
            "prepared_pqr": str(pqr.resolve()),
            "apbs_generated_input": str(generated),
        }
    )
    raw_mol2 = work / "protein-forcefield.mol2"
    raw_mol2.unlink(missing_ok=True)
    _run(
        [str(obabel), "-ipdb", companion.name, "-omol2", "-O", raw_mol2.name, "--errorlevel", "1"],
        work,
        timeout,
    )
    mol2 = work / "protein.mol2"
    mol2_mapping = _canonicalize_mol2(raw_mol2, mol2, mapped)
    if not mol2.is_file() or mol2.stat().st_size == 0:
        raise RuntimeError("Open Babel did not produce protein.mol2")
    atoms.provenance["mol2"] = str(mol2.resolve())
    atoms.provenance["raw_forcefield_mol2"] = str(raw_mol2.resolve())
    atoms.provenance["mol2_identity_mapping"] = mol2_mapping
    _attach_hydrogen_parents(mol2, mapped, mol2_mapping)
    atoms.provenance["atom_records"] = mapped
    resources_after, versions_after = _runtime_inputs(provider_env, work, timeout)
    if (resources_after, versions_after) != (resources_before, versions_before):
        raise ValueError("chemistry resource/runtime changed during preparation")
    atoms.provenance["chemistry_runtime"] = chemistry_runtime
    from .runner import file_record
    atoms.provenance["source_pdb"] = file_record(pdb)
    atoms.provenance["preparation_files"] = {name: file_record(path) for name, path in {
        "pqr": pqr, "mol2": mol2, "canonical_pdb": work / "canonical.pdb",
        "prepared_pdb": companion, "raw_mol2": raw_mol2, "generated_apbs": generated,
        "chemistry_runtime": runtime_snapshot,
    }.items()}
    from antigenify_surface.descriptors.bundle import prepared_digest
    atoms.provenance["prepared_digest"] = prepared_digest(atoms)
    return atoms


__all__ = ["prepare_structure", "stable_atom_id"]
