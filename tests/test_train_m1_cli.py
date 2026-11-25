"""End-to-end tests for the M1 training CLI, on a tiny synthetic frozen report.

GPU-free. These exercise the wiring from a frozen corpus release to a reloadable
checkpoint; the training loss is a representation-learning quantity only.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from antigenify_surface.data.normalization import fit_normalizer
from antigenify_surface.fixtures import toy_graph
from antigenify_surface.schema import feature_schema
from antigenify_surface.training import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_m1.py"
GAT_JSON = ROOT / "configs" / "gat.json"


def _load():
    spec = importlib.util.spec_from_file_location("train_m1", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_report(report: Path, *, status: str = "frozen") -> None:
    report.mkdir()
    raw = [toy_graph(seed) for seed in range(5)]
    labels = ["train", "train", "train", "validation", "test"]
    splits = {}
    for graph, label in zip(raw, labels):
        graph.split = label
        splits[graph.structure_id] = label
    train = [g for g in raw if g.split == "train"]
    stats = fit_normalizer(train, feature_schema())
    records = []
    for graph in raw:
        path = report / f"{graph.structure_id}.pt"
        torch.save(graph, path)
        records.append({"path": str(path), "sha256": _digest(path)})
    (report / "splits.json").write_text(json.dumps(splits))
    (report / "normalizer.json").write_text(json.dumps(stats))
    (report / "release.json").write_text(
        json.dumps(
            {
                "status": status,
                "graph_records": records,
                "splits": {"sha256": _digest(report / "splits.json")},
                "normalizer": {"sha256": _digest(report / "normalizer.json")},
            }
        )
    )


def _write_recipe(path: Path) -> None:
    recipe = json.loads(GAT_JSON.read_text())
    recipe["model"].update(hidden_width=16, attention_heads=2, dropout=0.0, gat_blocks=2)
    recipe["training"].update(max_epochs=1, learning_rate=1e-2, masked_atom_rate=1.0)
    path.write_text(json.dumps(recipe))


def test_cli_trains_from_a_frozen_report_and_writes_a_reloadable_checkpoint(tmp_path):
    mod = _load()
    report, recipe, output = tmp_path / "report", tmp_path / "recipe.json", tmp_path / "m1.pt"
    _write_report(report)
    _write_recipe(recipe)

    mod.main(["--report", str(report), "--recipe", str(recipe), "--output", str(output), "--seed", "17"])

    assert output.is_file()
    model, provenance = load_checkpoint(output)
    assert isinstance(model, torch.nn.Module)
    stats = json.loads((report / "normalizer.json").read_text())
    assert provenance["normalizer_hash"] == stats["normalizer_hash"]
    assert provenance["training_membership"] == stats["training_membership"]
    assert provenance["seed"] == 17
    for key in ("normalizer_hash", "training_hash", "config_hash", "schema_hash"):
        assert provenance[key]


def test_cli_refuses_a_blocked_release_and_writes_no_checkpoint(tmp_path):
    mod = _load()
    report, recipe, output = tmp_path / "report", tmp_path / "recipe.json", tmp_path / "m1.pt"
    _write_report(report, status="blocked")
    _write_recipe(recipe)

    with pytest.raises((ValueError, SystemExit)):
        mod.main(["--report", str(report), "--recipe", str(recipe), "--output", str(output)])
    assert not output.exists()


def test_cli_refuses_a_report_directory_missing_its_release_files(tmp_path):
    mod = _load()
    recipe, output = tmp_path / "recipe.json", tmp_path / "m1.pt"
    (tmp_path / "empty").mkdir()
    _write_recipe(recipe)

    with pytest.raises((FileNotFoundError, SystemExit)):
        mod.main(["--report", str(tmp_path / "empty"), "--recipe", str(recipe), "--output", str(output)])
    assert not output.exists()
