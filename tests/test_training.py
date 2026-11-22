"""GPU-free tests for the surface-encoder training loop.

Everything here runs on synthetic toy graphs. The metrics exercised are
representation-learning metrics only. None of these quantities are evidence
of expression, MHC presentation or immunogenicity.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from antigenify_surface.data.normalization import apply_normalizer, fit_normalizer
from antigenify_surface.fixtures import toy_graph
from antigenify_surface.schema import feature_schema
from antigenify_surface.training import (
    TrainingConfig,
    load_checkpoint,
    load_corpus_report,
    remap_model_config,
    save_checkpoint,
    train_encoder,
)

GAT_JSON = Path(__file__).resolve().parents[1] / "configs" / "gat.json"


def _small_config(**overrides) -> TrainingConfig:
    base = TrainingConfig(
        model={"hidden_dim": 16, "group_layers": 2, "GAT_heads": 2, "drop_prob": 0.0},
        learning_rate=1e-2,
        max_epochs=6,
        early_stopping_patience=50,
        masked_atom_rate=1.0,  # mask every eligible atom: removes sampling noise
        seed=3,
    )
    return replace(base, **overrides)


def _data():
    schema = feature_schema()
    raw = [toy_graph(seed) for seed in range(5)]
    for index, graph in enumerate(raw):
        graph.split = "train" if index < 3 else "validation"
    stats = fit_normalizer(raw, schema)
    graphs = [apply_normalizer(g, stats, schema) for g in raw]
    return (
        [g for g in graphs if g.split == "train"],
        [g for g in graphs if g.split == "validation"],
        stats,
    )


def _run(config: TrainingConfig):
    train, val, stats = _data()
    return train_encoder(train, val, config, stats=stats)


def test_overfit_toy_batch_loss_strictly_decreases_with_finite_grads():
    result = _run(_small_config())
    losses = [row["train_loss"] for row in result.history]
    assert all(b < a for a, b in zip(losses, losses[1:])), losses
    assert result.grads_finite


def test_remap_gat_json_model_block_builds_an_encoder_config():
    from antigenify_surface.encoder import SurfaceEncoder

    recipe = json.loads(GAT_JSON.read_text())["model"]
    mapped = remap_model_config(recipe)
    assert mapped == {
        "hidden_dim": 64,
        "GAT_heads": 4,
        "drop_prob": 0.1,
        "group_layers": 12,
        "GAT_aggr": "mean",
        "weight_groups": 1,
    }
    SurfaceEncoder(mapped)  # accepted by the encoder's own validation


def test_remap_rejects_unknown_keys_and_wrong_fixed_dims():
    with pytest.raises(ValueError, match="unknown"):
        remap_model_config({"input_dim": 75, "output_dim": 5, "bogus": 1})
    with pytest.raises(ValueError, match="input_dim"):
        remap_model_config({"input_dim": 74, "output_dim": 5})
    with pytest.raises(ValueError, match="output_dim"):
        remap_model_config({"input_dim": 75, "output_dim": 4})


def test_config_from_recipe_reads_training_block():
    config = TrainingConfig.from_recipe(json.loads(GAT_JSON.read_text()), seed=17)
    assert config.learning_rate == 0.001
    assert config.max_epochs == 100
    assert config.early_stopping_patience == 15
    assert config.masked_atom_rate == 0.15
    assert config.seed == 17


def test_early_stopping_fires_before_max_epochs_when_validation_stalls():
    # lr=0 keeps weights fixed, so validation loss never decreases after epoch 1.
    config = _small_config(learning_rate=0.0, max_epochs=30, early_stopping_patience=2)
    result = _run(config)
    assert result.stopped_early
    assert len(result.history) == 3  # best at epoch 1, then 2 non-improving
    assert len(result.history) < config.max_epochs


def test_validation_records_metrics_and_effective_rank():
    result = _run(_small_config(max_epochs=2))
    row = result.history[-1]
    assert len(row["val_metrics"]) == 5
    assert {"mae", "rmse", "pearson", "n"} <= set(row["val_metrics"][0])
    assert row["val_effective_rank"] > 0


def test_checkpoint_round_trip_reproduces_predictions(tmp_path):
    train, val, stats = _data()
    config = _small_config(max_epochs=2)
    result = train_encoder(train, val, config, stats=stats)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, result, config, stats)

    reloaded, provenance = load_checkpoint(path)
    result.model.eval()
    reloaded.eval()
    with torch.no_grad():
        before = result.model([val[0]])[0]["descriptor_predictions"]
        after = reloaded([val[0]])[0]["descriptor_predictions"]
    assert torch.equal(before, after)
    assert provenance["normalizer_hash"] == stats["normalizer_hash"]
    assert provenance["training_hash"] == stats["training_hash"]
    assert provenance["training_membership"] == stats["training_membership"]
    assert provenance["seed"] == config.seed
    assert provenance["schema_hash"] == stats["schema_hash"]
    assert provenance["config_hash"]


@pytest.mark.parametrize(
    "missing",
    ["normalizer_hash", "training_hash", "training_membership", "config_hash", "schema_hash"],
)
def test_checkpoint_missing_provenance_is_refused(tmp_path, missing):
    train, val, stats = _data()
    config = _small_config(max_epochs=1)
    result = train_encoder(train, val, config, stats=stats)
    bad_stats = {k: v for k, v in stats.items() if k != missing}
    path = tmp_path / "ckpt.pt"
    if missing == "config_hash":
        with pytest.raises(ValueError, match="config_hash"):
            save_checkpoint(path, result, config, stats, config_hash="")
    else:
        with pytest.raises(ValueError, match=missing):
            save_checkpoint(path, result, config, bad_stats)
    assert not path.exists()


def test_loading_a_checkpoint_stripped_of_provenance_is_refused(tmp_path):
    train, val, stats = _data()
    config = _small_config(max_epochs=1)
    result = train_encoder(train, val, config, stats=stats)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, result, config, stats)
    payload = torch.load(path, weights_only=True)
    del payload["provenance"]["normalizer_hash"]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="normalizer_hash"):
        load_checkpoint(path)


def test_same_seed_gives_identical_trajectory_and_different_seed_differs():
    a = [r["train_loss"] for r in _run(_small_config(masked_atom_rate=0.5)).history]
    b = [r["train_loss"] for r in _run(_small_config(masked_atom_rate=0.5)).history]
    c = [r["train_loss"] for r in _run(_small_config(masked_atom_rate=0.5, seed=4)).history]
    assert a == b
    assert a != c


def test_load_corpus_report_fails_loud_without_splits_or_normalizer(tmp_path):
    (tmp_path / "graphs").mkdir()
    with pytest.raises(FileNotFoundError, match="splits.json"):
        load_corpus_report(tmp_path)
    (tmp_path / "splits.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="normalizer.json"):
        load_corpus_report(tmp_path)


def test_load_corpus_report_rejects_a_blocked_release(tmp_path):
    (tmp_path / "release.json").write_text(json.dumps({"status": "blocked"}))
    (tmp_path / "splits.json").write_text("{}")
    (tmp_path / "normalizer.json").write_text("{}")
    with pytest.raises(ValueError, match="blocked"):
        load_corpus_report(tmp_path)


def test_load_corpus_report_composes_a_synthetic_frozen_report(tmp_path):
    import hashlib

    schema = feature_schema()
    raw = [toy_graph(seed) for seed in range(3)]
    labels = ["train", "train", "validation"]
    splits = {}
    for graph, label in zip(raw, labels):
        graph.split = label
        splits[graph.structure_id] = label
    stats = fit_normalizer(raw, schema)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    records = []
    for graph in raw:
        path = tmp_path / f"{graph.structure_id}.pt"
        torch.save(graph, path)
        records.append({"path": str(path), "sha256": digest(path)})
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    (tmp_path / "normalizer.json").write_text(json.dumps(stats))
    (tmp_path / "release.json").write_text(
        json.dumps(
            {
                "status": "frozen",
                "graph_records": records,
                "splits": {"sha256": digest(tmp_path / "splits.json")},
                "normalizer": {"sha256": digest(tmp_path / "normalizer.json")},
            }
        )
    )

    inputs = load_corpus_report(tmp_path)
    assert len(inputs.train_graphs) == 2 and len(inputs.val_graphs) == 1
    assert all(g.normalizer_hash == stats["normalizer_hash"] for g in inputs.train_graphs)


def test_masif_config_is_refused_loudly():
    train, val, stats = _data()
    with pytest.raises(NotImplementedError, match="MaSIF-branch training is not supported"):
        train_encoder(train, val, _small_config(), stats=stats, masif_config={"any": 1})
