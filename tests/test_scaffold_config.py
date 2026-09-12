import json

import pytest

from antigenify_surface.scaffold.config import (
    FRAMEDIFF_MAX_LENGTH,
    FRAMEDIFF_MIN_LENGTH,
    ScaffoldConfig,
    load_config,
)


def test_defaults_are_inside_the_framediff_trained_range():
    config = ScaffoldConfig()
    assert config.min_length == FRAMEDIFF_MIN_LENGTH
    assert config.max_length == FRAMEDIFF_MAX_LENGTH
    assert config.flank == "AAY"
    assert config.n_epitopes >= 1


def test_round_trips_through_a_dict():
    config = ScaffoldConfig(n_epitopes=3, flank="AA", scrmsd_threshold=1.5)
    assert ScaffoldConfig.from_dict(config.as_dict()) == config


def test_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown config keys"):
        ScaffoldConfig.from_dict({"n_epitopes": 3, "nonsense": 1})


def test_rejects_length_clamp_outside_the_trained_range():
    with pytest.raises(ValueError, match="length clamp"):
        ScaffoldConfig(max_length=900)


def test_rejects_inverted_length_clamp():
    with pytest.raises(ValueError, match="length clamp"):
        ScaffoldConfig(min_length=400, max_length=200)


def test_rejects_non_residue_flank():
    with pytest.raises(ValueError, match="flank"):
        ScaffoldConfig(flank="AXZ")


def test_allows_an_empty_flank():
    assert ScaffoldConfig(flank="").flank == ""


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_epitopes": 0},
        {"body_per_epitope": -1},
        {"samples_per_length": 0},
        {"seq_per_sample": 0},
        {"scrmsd_threshold": 0.0},
    ],
)
def test_rejects_out_of_range_numbers(overrides):
    with pytest.raises(ValueError):
        ScaffoldConfig(**overrides)


def test_loads_the_shipped_config_file(tmp_path):
    path = tmp_path / "scaffold.json"
    path.write_text(json.dumps({"n_epitopes": 4, "flank": "AAY"}))
    assert load_config(path).n_epitopes == 4


def test_repo_config_file_loads():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "scaffold.json")
    assert config.flank == "AAY"
