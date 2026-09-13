import pytest

from antigenify_surface.neoantigen.export import SCHEMA_VERSION as NEO_SCHEMA_VERSION
from antigenify_surface.scaffold.config import ScaffoldConfig
from antigenify_surface.scaffold.provenance import freeze_scaffold_inputs


@pytest.fixture
def frozen_paths(tmp_path):
    weights = tmp_path / "best_weights.pth"
    weights.write_bytes(b"framediff weights")
    mpnn = tmp_path / "v_48_020.pt"
    mpnn.write_bytes(b"proteinmpnn weights")
    return {"framediff_weights": weights, "proteinmpnn_weights": mpnn}


def test_records_hashes_versions_config_and_seeds(frozen_paths):
    config = ScaffoldConfig(n_epitopes=3, backbone_seed=11, design_seed=22)

    record = freeze_scaffold_inputs(
        frozen_paths,
        {"framediff_weights": "paper", "proteinmpnn_weights": "v_48_020"},
        config,
        patient_id="P1",
        pool_sha256="b" * 64,
        tool_versions={"esmfold": "esmfold_v1", "proteinmpnn": "vendored-snapshot"},
    )

    assert len(record["inputs"]["framediff_weights"]["sha256"]) == 64
    assert record["inputs"]["proteinmpnn_weights"]["version"] == "v_48_020"
    assert record["config"] == config.as_dict()
    assert record["seeds"] == {"backbone": 11, "design": 22}
    assert record["epitope_pool"] == {
        "patient_id": "P1",
        "schema_version": NEO_SCHEMA_VERSION,
        "sha256": "b" * 64,
    }
    assert record["tool_versions"]["esmfold"] == "esmfold_v1"
    assert record["created_utc"].endswith("+00:00")


def test_missing_required_inputs_fail_loudly(frozen_paths):
    del frozen_paths["framediff_weights"]
    with pytest.raises(ValueError, match="framediff_weights"):
        freeze_scaffold_inputs(
            frozen_paths,
            {"proteinmpnn_weights": "v_48_020"},
            ScaffoldConfig(),
            patient_id="P1",
            pool_sha256="b" * 64,
            tool_versions={},
        )


def test_an_unversioned_input_fails_loudly(frozen_paths):
    with pytest.raises(ValueError, match="version"):
        freeze_scaffold_inputs(
            frozen_paths,
            {"framediff_weights": "paper"},
            ScaffoldConfig(),
            patient_id="P1",
            pool_sha256="b" * 64,
            tool_versions={},
        )


def test_a_short_pool_hash_is_rejected(frozen_paths):
    with pytest.raises(ValueError, match="sha256"):
        freeze_scaffold_inputs(
            frozen_paths,
            {"framediff_weights": "paper", "proteinmpnn_weights": "v_48_020"},
            ScaffoldConfig(),
            patient_id="P1",
            pool_sha256="short",
            tool_versions={},
        )


def test_the_record_is_json_serialisable(frozen_paths):
    import json

    record = freeze_scaffold_inputs(
        frozen_paths,
        {"framediff_weights": "paper", "proteinmpnn_weights": "v_48_020"},
        ScaffoldConfig(),
        patient_id="P1",
        pool_sha256="b" * 64,
        tool_versions={"esmfold": "esmfold_v1"},
    )
    assert json.loads(json.dumps(record, sort_keys=True))["config"]["flank"] == "AAY"


def test_missing_esmfold_tool_version_fails_loudly(frozen_paths):
    # tool_versions is the only provenance for the ESMFold model, so its absence
    # must fail loudly rather than produce a record that cannot reproduce the run.
    with pytest.raises(ValueError, match="esmfold"):
        freeze_scaffold_inputs(
            frozen_paths,
            {"framediff_weights": "paper", "proteinmpnn_weights": "v_48_020"},
            ScaffoldConfig(),
            patient_id="P1",
            pool_sha256="b" * 64,
            tool_versions={"proteinmpnn": "vendored-snapshot"},
        )


def test_a_non_hex_pool_hash_is_rejected(frozen_paths):
    # 64 characters but not hex: the error message claims a hex digest, so enforce it.
    with pytest.raises(ValueError, match="sha256"):
        freeze_scaffold_inputs(
            frozen_paths,
            {"framediff_weights": "paper", "proteinmpnn_weights": "v_48_020"},
            ScaffoldConfig(),
            patient_id="P1",
            pool_sha256="z" * 64,
            tool_versions={"esmfold": "esmfold_v1"},
        )
