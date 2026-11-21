# tests/test_nanoparticle_source.py
from __future__ import annotations

import json

import pytest

from antigenify_surface.nanoparticle.config import NanoparticleConfig
from antigenify_surface.nanoparticle.source import load_scaffold_export

from test_nanoparticle_graft import _scaffold_layout, _scaffold_sequence
from test_nanoparticle_subunit import _pdb


def _design(index: int, *, accepted=True, scrmsd=1.0, backbone="P1/b0.pdb"):
    return {
        "patient_id": "P1",
        "backbone_id": f"b{index}",
        "design_index": index,
        "sequence": _scaffold_sequence(),
        "accepted": accepted,
        "epitopes_preserved": True,
        "scrmsd": scrmsd,
        "plddt": 0.8,
        "backbone_pdb": backbone,
    }


def _summary(**overrides):
    full = _scaffold_layout()
    summary = {
        "length": full["length"],
        "n_epitopes": full["n_epitopes"],
        "flank": full["flank"],
        "segments": full["segments"],
    }
    summary.update(overrides)
    return summary


def _write(tmp_path, designs, layout=None, with_pdbs=True):
    document = {
        "schema_version": "scaffold-v1",
        "patient_id": "P1",
        "design_count": len(designs),
        "accepted_count": sum(1 for d in designs if d["accepted"]),
        "layout": layout if layout is not None else _summary(),
        "designs": designs,
        "provenance": {"pool_sha256": "a" * 64, "created_utc": "2026-10-10T00:00:00Z"},
    }
    export = tmp_path / "designs.json"
    export.write_text(json.dumps(document))
    pdb_root = tmp_path / "pdb"
    if with_pdbs:
        (pdb_root / "P1").mkdir(parents=True, exist_ok=True)
        for design in designs:
            if design["backbone_pdb"]:
                (pdb_root / design["backbone_pdb"]).write_text(_pdb("G" * 20))
    else:
        pdb_root.mkdir(parents=True, exist_ok=True)
    return export, pdb_root


def test_a_valid_export_loads_accepted_designs_with_their_backbone_text(tmp_path):
    export, pdb_root = _write(tmp_path, [_design(0)])
    loaded = load_scaffold_export(export, pdb_root, NanoparticleConfig())
    assert loaded["patient_id"] == "P1"
    assert loaded["pool_sha256"] == "a" * 64
    assert len(loaded["export_sha256"]) == 64
    assert loaded["designs"][0]["backbone_pdb_text"].startswith("ATOM")


def test_the_reconstructed_layout_has_the_keys_graft_needs(tmp_path):
    # The export carries only a layout_summary; graft_construct needs the rest.
    export, pdb_root = _write(tmp_path, [_design(0)])
    layout = load_scaffold_export(export, pdb_root, NanoparticleConfig())["layout"]
    for key in (
        "fixed_sequence", "epitope_positions", "flank_positions",
        "designable_positions",
    ):
        assert key in layout, f"layout is missing {key}"
    # Cassette positions are fixed; the body is designable.
    assert 3 in layout["fixed_sequence"]
    assert 0 in layout["designable_positions"]


def test_rejected_designs_are_filtered_out(tmp_path):
    export, pdb_root = _write(tmp_path, [_design(0, accepted=False), _design(1)])
    loaded = load_scaffold_export(export, pdb_root, NanoparticleConfig())
    assert [d["backbone_id"] for d in loaded["designs"]] == ["b1"]


def test_designs_are_ordered_by_scrmsd_and_capped(tmp_path):
    designs = [
        _design(0, scrmsd=1.9), _design(1, scrmsd=0.4), _design(2, scrmsd=1.1),
    ]
    export, pdb_root = _write(tmp_path, designs)
    loaded = load_scaffold_export(export, pdb_root, NanoparticleConfig(max_designs=2))
    assert [d["scrmsd"] for d in loaded["designs"]] == [0.4, 1.1]


def test_a_null_backbone_pdb_is_refused_naming_the_remedy(tmp_path):
    # Review Focus 1: M3a sets backbone_pdb only when run with pdb_dir.
    export, pdb_root = _write(tmp_path, [_design(0, backbone=None)], with_pdbs=False)
    with pytest.raises(ValueError, match="re-run M3a with pdb_dir"):
        load_scaffold_export(export, pdb_root, NanoparticleConfig())


def test_a_missing_backbone_file_names_the_path(tmp_path):
    export, pdb_root = _write(tmp_path, [_design(0)], with_pdbs=False)
    with pytest.raises(ValueError, match="b0.pdb"):
        load_scaffold_export(export, pdb_root, NanoparticleConfig())


def test_a_layout_length_disagreeing_with_the_sequences_is_refused(tmp_path):
    # Review Focus 4: scaffold.validate._require_length would raise cryptically.
    export, pdb_root = _write(tmp_path, [_design(0)], layout=_summary(length=999))
    with pytest.raises(ValueError, match="layout length 999"):
        load_scaffold_export(export, pdb_root, NanoparticleConfig())


def test_a_wrong_schema_version_is_refused(tmp_path):
    export, pdb_root = _write(tmp_path, [_design(0)])
    document = json.loads(export.read_text())
    document["schema_version"] = "scaffold-v0"
    export.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="schema_version 'scaffold-v0'"):
        load_scaffold_export(export, pdb_root, NanoparticleConfig())


def test_a_torn_export_names_the_file(tmp_path):
    export = tmp_path / "designs.json"
    export.write_text('{"schema_version": "scaff')
    (tmp_path / "pdb").mkdir()
    with pytest.raises(ValueError, match="designs.json"):
        load_scaffold_export(export, tmp_path / "pdb", NanoparticleConfig())


def test_a_backbone_path_escaping_the_root_is_refused(tmp_path):
    export, pdb_root = _write(
        tmp_path, [_design(0, backbone="../../etc/passwd")], with_pdbs=False
    )
    with pytest.raises(ValueError, match="outside the PDB root"):
        load_scaffold_export(export, pdb_root, NanoparticleConfig())


def test_a_missing_export_names_the_path(tmp_path):
    with pytest.raises(ValueError, match="absent.json"):
        load_scaffold_export(
            tmp_path / "absent.json", tmp_path, NanoparticleConfig()
        )


def test_an_export_with_no_accepted_designs_loads_empty(tmp_path):
    # Review Focus 2's loading half: this must not raise. Tasks 9 and 10 own
    # the reporting half.
    export, pdb_root = _write(tmp_path, [_design(0, accepted=False)])
    loaded = load_scaffold_export(export, pdb_root, NanoparticleConfig())
    assert loaded["designs"] == []


def test_pool_sha256_is_read_from_the_real_nested_provenance_shape(tmp_path):
    # M3a's freeze_scaffold_inputs nests the pool hash at epitope_pool.sha256.
    export, pdb_root = _write(tmp_path, [_design(0)])
    document = json.loads(export.read_text())
    document["provenance"] = {"epitope_pool": {"sha256": "b" * 64}}
    export.write_text(json.dumps(document))
    loaded = load_scaffold_export(export, pdb_root, NanoparticleConfig())
    assert loaded["pool_sha256"] == "b" * 64
