"""GrASP-compatible 59-channel atom chemistry.

Feature constants and extraction semantics are adapted from GrASP commit
``0a0125147aa8b5e8501155b7be57dcd2e887ae6e`` under the MIT License.
Copyright (c) 2024 Tiwary Research Group. The unusual residue encodings are
retained verbatim. The implementation replaces only the Linux-specific distance
extension with SciPy and converts the legacy SASA channel from nm² to Å².
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .records import PreparedAtoms


_RESIDUES = (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
)

# Exact data from pinned GrASP featurize_protein.py. Do not "correct" entries
# without an explicit compatibility decision and a comparison table.
RESIDUE_FEATURES: dict[str, tuple[int, ...]] = {
    "ALA": (1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,1,0,0,1),
    "ARG": (0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,1,0,1,0,0),
    "ASN": (0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,1),
    "ASP": (0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,1,0),
    "CYS": (0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,0,1),
    "GLN": (0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,1),
    "GLU": (0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0),
    "GLY": (0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,1,0,0,1),
    "HIS": (0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1,0,0,1,0,0,0,1),
    "ILE": (0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1,0,0,1,0,0,1),
    "LEU": (0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,1,0,0,1,0,0,1),
    "LYS": (0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1,0,0,1,0,1,0,0),
    "MET": (0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,1,0,0,1,0,0,1),
    "PHE": (0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,1,0,0,1),
    "PRO": (0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,1,0,0,1),
    "SER": (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,1,0,0,0,1,0,0,1),
    "THR": (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,1,0,0,1),
    "TRP": (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,1,0,0,1),
    "TYR": (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,1,0,0,0,0,1),
    "VAL": (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,1,0,0,1),
}

LEGACY_FEATURE_NAMES = tuple(
    [f"residue_{name.lower()}" for name in _RESIDUES]
    + [
        "residue_polar", "residue_nonpolar", "residue_acidic", "residue_basic",
        "residue_neutral", "residue_charge_positive", "residue_charge_negative",
        "residue_charge_neutral", "element_c", "element_n", "element_o", "element_s",
    ]
    + [f"radial_density_{radius}_angstrom" for radius in range(2, 11)]
    + [
        "sasa", "formal_charge", "heavy_atom_degree", "in_ring", "not_in_ring",
        "aromatic", "not_aromatic", "atomic_mass", "hybridization_sp2",
        "hybridization_sp3", "acceptor", "not_acceptor", "donor", "not_donor",
        "hydrophobe", "not_hydrophobe", "lumped_hydrophobe",
        "not_lumped_hydrophobe",
    ]
)


def _schema() -> dict[str, Any]:
    units = ["1"] * 32 + ["atoms/angstrom^3"] * 9 + [
        "angstrom^2", "elementary_charge", "count", "1", "1", "1", "1",
        "dalton", "1", "1", "1", "1", "1", "1", "1", "1", "1", "1",
    ]
    return {
        "source": {
            "name": "GrASP",
            "commit": "0a0125147aa8b5e8501155b7be57dcd2e887ae6e",
            "license": "MIT",
            "copyright": "Copyright (c) 2024 Tiwary Research Group",
        },
        "channels": [
            {"index": index, "name": name, "unit": units[index]}
            for index, name in enumerate(LEGACY_FEATURE_NAMES)
        ],
        "sasa": {
            "channel": "sasa",
            "index": 41,
            "legacy_definition": "heavy-atom SASA plus SASA of directly bonded hydrogens",
            "legacy_upstream_unit": "nm^2",
            "output_unit": "angstrom^2",
            "conversion_factor": 100.0,
            "strict_descriptor": "strict_heavy_atom_sasa_angstrom2",
        },
        "duplicate_channels": [
            "sasa",
            "hydrophobe",
            "not_hydrophobe",
            "lumped_hydrophobe",
            "not_lumped_hydrophobe",
        ],
    }


def _provider_python(atoms: "PreparedAtoms") -> Path:
    configured = atoms.provenance.get("provider_python")
    candidate = configured or os.environ.get("ANTIGENIFY_PROVIDER_PYTHON")
    if not candidate:
        provider_env = os.environ.get("ANTIGENIFY_PROVIDER_ENV")
        if provider_env:
            candidate = str(Path(provider_env) / "bin" / "python")
    if not candidate:
        raise RuntimeError(
            "legacy chemistry requires atoms.provenance['provider_python'], "
            "ANTIGENIFY_PROVIDER_PYTHON, or ANTIGENIFY_PROVIDER_ENV"
        )
    path = Path(candidate)
    if not path.is_file():
        raise RuntimeError(f"provider Python is unavailable: {path}")
    return path


def legacy_features(mol2: Path, atoms: "PreparedAtoms") -> tuple[np.ndarray, dict[str, Any]]:
    """Return aligned heavy-atom GrASP features and their named 59-channel schema."""

    atoms.validate()
    records = atoms.provenance.get("atom_records")
    if not isinstance(records, list) or len(records) != len(atoms.ids):
        raise ValueError("PreparedAtoms provenance must contain one atom_records entry per atom")
    payload = {"ids": atoms.ids, "atom_records": records}
    with tempfile.TemporaryDirectory(prefix="antigenify-legacy-") as directory:
        scratch = Path(directory)
        payload_path = scratch / "atoms.json"
        output_path = scratch / "features.npz"
        payload_path.write_text(json.dumps(payload))
        argv = [
            str(_provider_python(atoms)),
            str(Path(__file__).resolve()),
            "--worker",
            str(Path(mol2).resolve()),
            str(payload_path),
            str(output_path),
        ]
        try:
            result = subprocess.run(argv, text=True, capture_output=True, timeout=60, check=False)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("legacy chemistry provider timed out after 60s") from error
        if result.returncode != 0:
            raise RuntimeError(
                f"legacy chemistry provider exit={result.returncode}: "
                f"{(result.stderr or result.stdout)[-4000:]}"
            )
        with np.load(output_path, allow_pickle=False) as result_data:
            features = result_data["features"].copy()
            strict_sasa = result_data["strict_sasa_angstrom2"].copy()
            legacy_sasa = result_data["legacy_sasa_angstrom2"].copy()
            atom_ids = result_data["atom_ids"].astype(str).tolist()
    schema = _schema()
    schema["atom_ids"] = atom_ids
    schema["strict_heavy_atom_sasa_angstrom2"] = strict_sasa
    schema["legacy_hydrogen_aggregated_sasa_angstrom2"] = legacy_sasa
    return features, schema


def _parse_mol2(path: Path) -> tuple[list[dict[str, Any]], list[tuple[int, int, str]]]:
    sections: dict[str, list[str]] = {}
    current = ""
    for line in path.read_text().splitlines():
        if line.startswith("@<TRIPOS>"):
            current = line.removeprefix("@<TRIPOS>").strip().upper()
            sections[current] = []
        elif current and line.strip() and not line.startswith("#"):
            sections[current].append(line)
    records = []
    atom_rows_by_id: dict[int, int] = {}
    for line in sections.get("ATOM", []):
        fields = line.split()
        if len(fields) < 8:
            raise ValueError(f"malformed MOL2 atom row: {line}")
        atom_type = fields[5]
        mol2_id = int(fields[0])
        if mol2_id in atom_rows_by_id:
            raise ValueError(f"duplicate MOL2 atom id {mol2_id}")
        atom_rows_by_id[mol2_id] = len(records)
        records.append(
            {
                "mol2_id": mol2_id,
                "atom_name": fields[1],
                "xyz_angstrom": [float(value) for value in fields[2:5]],
                "atom_type": atom_type,
                "element": atom_type.split(".", 1)[0].upper(),
                "residue_number": int(fields[6]),
                "residue_name": fields[7],
            }
        )
    bonds = []
    for line in sections.get("BOND", []):
        fields = line.split()
        if len(fields) < 4:
            raise ValueError(f"malformed MOL2 bond row: {line}")
        endpoints = (int(fields[1]), int(fields[2]))
        for atom_id in endpoints:
            if atom_id not in atom_rows_by_id:
                raise ValueError(f"bond references unknown MOL2 atom id {atom_id}")
        bonds.append(
            (atom_rows_by_id[endpoints[0]], atom_rows_by_id[endpoints[1]], fields[3])
        )
    if not records:
        raise ValueError(f"MOL2 contains no atoms: {path}")
    return records, bonds


def _map_mol2_records(
    mol2_records: list[dict[str, Any]], prepared_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    mapped = []
    remaining = set(range(len(prepared_records)))
    for mol2 in mol2_records:
        coordinate = np.asarray(mol2["xyz_angstrom"])
        candidates = [
            index for index in remaining
            if prepared_records[index]["residue_number"] == mol2["residue_number"]
            and prepared_records[index]["atom_name"] == mol2["atom_name"]
            and np.allclose(prepared_records[index]["xyz_angstrom"], coordinate, rtol=0, atol=1e-3)
        ]
        if len(candidates) != 1:
            raise ValueError(
                "MOL2 atom does not uniquely map by residue/name/coordinate: "
                f"{mol2['residue_number']} {mol2['atom_name']} ({len(candidates)} matches)"
            )
        index = candidates[0]
        remaining.remove(index)
        mapped.append(prepared_records[index])
    if remaining:
        raise ValueError(f"MOL2 dropped {len(remaining)} prepared atoms")
    return mapped


def _coordinate_map(reference: np.ndarray, query: np.ndarray, labels: list[str]) -> list[int]:
    unused = set(range(len(reference)))
    mapping = []
    for position, label in zip(query, labels, strict=True):
        matches = [
            index for index in unused
            if np.allclose(reference[index], position, rtol=0, atol=1e-3)
        ]
        if len(matches) != 1:
            raise ValueError(f"provider atom {label!r} has {len(matches)} coordinate matches")
        mapping.append(matches[0])
        unused.remove(matches[0])
    return mapping


def _extract_worker(mol2: Path, payload_path: Path, output: Path) -> None:
    from mdtraj import load as mdtraj_load
    from mdtraj import shrake_rupley
    from rdkit import Chem, RDConfig
    from rdkit.Chem import ChemicalFeatures
    from scipy.spatial.distance import cdist

    payload = json.loads(payload_path.read_text())
    records, bonds = _parse_mol2(mol2)
    mapped = _map_mol2_records(records, payload["atom_records"])
    unsupported_residues = sorted({entry["source_residue_name"] for entry in mapped} - set(_RESIDUES))
    unsupported_elements = sorted({entry["element"] for entry in records} - {"C", "N", "O", "S", "H"})
    if unsupported_residues:
        raise ValueError(f"unsupported biological residues: {unsupported_residues}")
    if unsupported_elements:
        raise ValueError(f"unsupported MOL2 elements: {unsupported_elements}")

    rdkit_molecule = Chem.MolFromMol2File(
        str(mol2), removeHs=False, sanitize=False, cleanupSubstructures=False
    )
    if rdkit_molecule is None or rdkit_molecule.GetNumAtoms() != len(records):
        raise ValueError("RDKit could not load every MOL2 atom")
    rdkit_molecule.UpdatePropertyCache(strict=False)
    Chem.rdmolops.SetHybridization(rdkit_molecule)
    rdkit_coordinates = np.asarray(rdkit_molecule.GetConformer().GetPositions())
    rdkit_to_mol2 = _coordinate_map(
        np.asarray([record["xyz_angstrom"] for record in records]),
        rdkit_coordinates,
        [atom.GetSymbol() for atom in rdkit_molecule.GetAtoms()],
    )
    mol2_to_rdkit = {mol2_index: rdkit_index for rdkit_index, mol2_index in enumerate(rdkit_to_mol2)}

    trajectory = mdtraj_load(str(mol2))
    if trajectory.n_atoms != len(records):
        raise ValueError("MDTraj did not load every MOL2 atom")
    trajectory_coordinates = np.asarray(trajectory.xyz[0], dtype=np.float64) * 10.0
    trajectory_to_mol2 = _coordinate_map(
        np.asarray([record["xyz_angstrom"] for record in records]),
        trajectory_coordinates,
        [atom.name for atom in trajectory.topology.atoms],
    )
    sasa_nm2_trajectory = shrake_rupley(trajectory, mode="atom")[0]
    sasa_nm2 = np.zeros(len(records), dtype=np.float64)
    for trajectory_index, mol2_index in enumerate(trajectory_to_mol2):
        sasa_nm2[mol2_index] = sasa_nm2_trajectory[trajectory_index]
    legacy_sasa_nm2 = sasa_nm2.copy()
    neighbors: list[list[int]] = [[] for _ in records]
    for first, second, _ in bonds:
        neighbors[first].append(second)
        neighbors[second].append(first)
    for index, record in enumerate(records):
        if record["element"] == "H":
            continue
        legacy_sasa_nm2[index] += sum(
            sasa_nm2[neighbor] for neighbor in neighbors[index]
            if records[neighbor]["element"] == "H"
        )

    factory = ChemicalFeatures.BuildFeatureFactory(str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"))
    feature_sets = {
        family: {feature.GetAtomIds()[0] for feature in factory.GetFeaturesForMol(rdkit_molecule, includeOnly=family)}
        for family in ("Acceptor", "Donor", "Hydrophobe", "LumpedHydrophobe")
    }
    heavy = [index for index, record in enumerate(records) if record["element"] != "H"]
    coordinates = np.asarray([records[index]["xyz_angstrom"] for index in heavy], dtype=np.float32)
    distances = cdist(coordinates, coordinates, metric="euclidean")
    bins = np.arange(0, 11)
    volumes = (4.0 / 3.0) * np.pi * np.arange(1, 11) ** 3
    element_features = {"C": (1,0,0,0), "N": (0,1,0,0), "O": (0,0,1,0), "S": (0,0,0,1)}
    hybridization_features = {"SP2": (1,0), "SP3": (0,1)}
    rows = []
    atom_ids = []
    strict_sasa = []
    legacy_sasa = []
    for heavy_position, mol2_index in enumerate(heavy):
        record = records[mol2_index]
        identity = mapped[mol2_index]
        counts, _ = np.histogram(distances[heavy_position][distances[heavy_position] > 0], bins=bins)
        radial = (counts.cumsum() / volumes)[1:]
        rdkit_index = mol2_to_rdkit[mol2_index]
        atom = rdkit_molecule.GetAtomWithIdx(rdkit_index)
        hybridization = str(atom.GetHybridization())
        if hybridization not in hybridization_features:
            raise ValueError(f"unsupported hybridization {hybridization} for {identity['stable_id']}")
        heavy_degree = atom.GetTotalDegree() - atom.GetTotalNumHs(includeNeighbors=True)
        row = np.concatenate(
            (
                RESIDUE_FEATURES[identity["source_residue_name"]],
                element_features[record["element"]],
                radial,
                [legacy_sasa_nm2[mol2_index] * 100.0],
                [atom.GetFormalCharge()],
                [heavy_degree],
                (1,0) if atom.IsInRing() else (0,1),
                (1,0) if atom.GetIsAromatic() else (0,1),
                [atom.GetMass()],
                hybridization_features[hybridization],
                (1,0) if rdkit_index in feature_sets["Acceptor"] else (0,1),
                (1,0) if rdkit_index in feature_sets["Donor"] else (0,1),
                (1,0) if rdkit_index in feature_sets["Hydrophobe"] else (0,1),
                (1,0) if rdkit_index in feature_sets["LumpedHydrophobe"] else (0,1),
            )
        )
        if row.shape != (59,) or not np.isfinite(row).all():
            raise ValueError(f"invalid legacy feature row for {identity['stable_id']}")
        rows.append(row)
        atom_ids.append(identity["stable_id"])
        strict_sasa.append(sasa_nm2[mol2_index] * 100.0)
        legacy_sasa.append(legacy_sasa_nm2[mol2_index] * 100.0)
    np.savez_compressed(
        output,
        features=np.asarray(rows, dtype=np.float64),
        strict_sasa_angstrom2=np.asarray(strict_sasa, dtype=np.float64),
        legacy_sasa_angstrom2=np.asarray(legacy_sasa, dtype=np.float64),
        atom_ids=np.asarray(atom_ids),
    )


def _main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("mol2", type=Path)
    parser.add_argument("payload", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args(argv)
    if not arguments.worker:
        parser.error("only --worker execution is supported")
    _extract_worker(arguments.mol2, arguments.payload, arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))


__all__ = ["LEGACY_FEATURE_NAMES", "RESIDUE_FEATURES", "legacy_features"]
