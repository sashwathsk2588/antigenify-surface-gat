import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "ablations.json"


def _load():
    with open(CONFIG_PATH) as handle:
        return json.load(handle)


def test_ablation_config_parses_and_has_seeds():
    config = _load()

    assert isinstance(config["seeds"], list)
    assert len(config["seeds"]) > 0


def test_ablation_run_names_are_unique():
    config = _load()
    names = [run["name"] for run in config["runs"]]

    assert len(names) == len(set(names))


def test_ablation_config_includes_required_runs():
    config = _load()
    names = {run["name"] for run in config["runs"]}

    required = {"training_mean", "node_mlp", "grasp_only", "masif_only", "fused"}
    assert required.issubset(names)


def test_fused_random_masking_is_flagged_as_leakage_measurement_only():
    config = _load()
    runs_by_name = {run["name"]: run for run in config["runs"]}

    masking_run = runs_by_name["fused_random_masking"]
    assert "note" in masking_run
    assert "leakage measurement only" in masking_run["note"]
