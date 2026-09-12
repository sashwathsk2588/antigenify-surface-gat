import json
import pytest

from antigenify_surface.neoantigen.manifest import freeze_inputs, load_manifest


def test_freeze_records_hash_and_metadata(tmp_path):
    maf = tmp_path / "gbm.maf"
    maf.write_text("dummy maf contents")
    hla = tmp_path / "hla.tsv"
    hla.write_text("dummy hla contents")

    manifest = freeze_inputs(
        {"maf": maf, "hla": hla},
        versions={"maf": "MC3-v0.2.8", "hla": "Thorsson-2018"},
    )

    assert manifest["inputs"]["maf"]["version"] == "MC3-v0.2.8"
    assert len(manifest["inputs"]["maf"]["sha256"]) == 64
    assert manifest["inputs"]["hla"]["sha256"] != manifest["inputs"]["maf"]["sha256"]
    assert "created_utc" in manifest


def test_manifest_roundtrips_and_detects_change(tmp_path):
    target = tmp_path / "gbm.maf"
    target.write_text("original")
    manifest = freeze_inputs({"maf": target}, versions={"maf": "v1"})
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))

    load_manifest(path)  # unchanged file: no error

    target.write_text("tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_manifest(path)


def test_missing_version_is_rejected(tmp_path):
    f = tmp_path / "x"
    f.write_text("y")
    with pytest.raises(ValueError, match="version"):
        freeze_inputs({"x": f}, versions={})
