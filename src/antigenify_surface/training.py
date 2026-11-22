"""Training loop for the M1 surface encoder (masked descriptor reconstruction).

Boundary: this module composes the existing encoder, loss, masking,
normalization and metric primitives into an optimizer loop with checkpoint
provenance. It takes already-normalized, split-labelled graphs as input and
never fits a normalizer or assigns splits itself.

Its outputs are representation-learning quantities only: masked-descriptor
loss, held-out descriptor MAE/RMSE/Pearson, and embedding effective rank. None
of them are, or should be described as, evidence of expression, proteasomal
cleavage, MHC presentation, immunogenicity, or efficacy. A checkpoint records
which weights, graphs and transformations produced a number, nothing more.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data

from .data.normalization import apply_normalizer
from .encoder import DEFAULT_CONFIG, SurfaceEncoder
from .evaluation import effective_rank, per_target_metrics
from .losses import surface_loss
from .masking import mask_graph
from .schema import feature_schema, validate_graph

# Recipe `model` key -> SurfaceEncoder DEFAULT_CONFIG key.
_MODEL_KEY_MAP = {
    "hidden_width": "hidden_dim",
    "attention_heads": "GAT_heads",
    "dropout": "drop_prob",
    "gat_blocks": "group_layers",
    "aggregation": "GAT_aggr",
    "weight_groups": "weight_groups",
}
# The encoder hard-codes these widths, so the recipe may only restate them.
_FIXED_DIMS = {"input_dim": 75, "output_dim": 5}

_REQUIRED_PROVENANCE = (
    "normalizer_hash",
    "training_hash",
    "training_membership",
    "config_hash",
    "schema_hash",
)


def remap_model_config(model: dict[str, Any]) -> dict[str, Any]:
    """Translate a recipe ``model`` block into SurfaceEncoder config keys."""
    out: dict[str, Any] = {}
    for key, value in model.items():
        if key in _FIXED_DIMS:
            # Validated rather than forwarded: the encoder does not accept them.
            if value != _FIXED_DIMS[key]:
                raise ValueError(f"{key} must be {_FIXED_DIMS[key]}, got {value!r}")
        elif key in _MODEL_KEY_MAP:
            out[_MODEL_KEY_MAP[key]] = value
        else:
            raise ValueError(f"unknown recipe model field: {key}")
    return out


def _hash(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for one run; ``model`` uses SurfaceEncoder keys."""

    model: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_CONFIG))
    learning_rate: float = 1e-3
    max_epochs: int = 100
    early_stopping_patience: int = 15
    masked_atom_rate: float = 0.15
    seed: int = 17

    @classmethod
    def from_recipe(cls, recipe: dict[str, Any], seed: int) -> TrainingConfig:
        training = recipe["training"]
        if training.get("optimizer") != "Adam":
            raise ValueError("only the Adam optimizer is supported")
        if training.get("initialization") != "scratch":
            raise ValueError("only scratch initialization is supported")
        return cls(
            model=remap_model_config(recipe["model"]),
            learning_rate=float(training["learning_rate"]),
            max_epochs=int(training["max_epochs"]),
            early_stopping_patience=int(training["early_stopping_patience"]),
            masked_atom_rate=float(training["masked_atom_rate"]),
            seed=int(seed),
        )

    def config_hash(self) -> str:
        return _hash(asdict(self))


@dataclass
class TrainingResult:
    """Best-validation model plus the per-epoch history that selected it."""

    model: SurfaceEncoder
    history: list[dict[str, Any]]
    best_epoch: int
    stopped_early: bool
    grads_finite: bool
    seed: int


def _validate(
    model: SurfaceEncoder,
    graphs: list[Data],
    schema: dict[str, Any],
    rate: float,
    seed: int,
) -> dict[str, Any]:
    # A freshly seeded generator each epoch gives identical masks every time,
    # so epoch-to-epoch validation changes reflect the weights only.
    gen = torch.Generator().manual_seed(seed + 1)
    model.eval()
    losses, preds, targets, valids, embeddings = [], [], [], [], []
    with torch.no_grad():
        for clean in graphs:
            corrupt, target_mask, recon_mask = mask_graph(clean, schema, gen, rate)
            out = model([corrupt])[0]
            losses.append(
                surface_loss(
                    out["descriptor_predictions"], out["reconstruction"],
                    clean, target_mask, recon_mask, schema,
                )["total"].item()
            )
            preds.append(out["descriptor_predictions"].numpy())
            targets.append(clean.y.numpy())
            valids.append((target_mask & clean.target_valid).numpy())
            embeddings.append(out["atom_embeddings"].numpy())
    return {
        "val_loss": float(np.mean(losses)),
        "val_metrics": per_target_metrics(
            np.concatenate(preds), np.concatenate(targets), np.concatenate(valids)
        ),
        "val_effective_rank": effective_rank(np.concatenate(embeddings)),
    }


def train_encoder(
    train_graphs: list[Data],
    val_graphs: list[Data],
    config: TrainingConfig,
    *,
    stats: dict[str, Any],
    generator: torch.Generator | None = None,
    masif_config: dict[str, Any] | None = None,
) -> TrainingResult:
    """Train on normalized graphs; keep the best-validation weights.

    ``stats`` is the normalizer the graphs were already transformed with; it is
    checked against the graphs so a mismatch cannot reach a checkpoint.
    """
    if masif_config is not None:
        # The loop never feeds MaSIF inputs, so masif.* weights would stay at
        # init, and checkpoints do not record masif_config so they could not
        # be reloaded. Refuse rather than emit such a checkpoint.
        raise NotImplementedError(
            "MaSIF-branch training is not supported by this loop; "
            "it is deferred to its own milestone"
        )
    if not train_graphs or not val_graphs:
        raise ValueError("need at least one training and one validation graph")
    for graph in [*train_graphs, *val_graphs]:
        validate_graph(graph)
        if getattr(graph, "normalizer_hash", None) != stats["normalizer_hash"]:
            raise ValueError("graph was not normalized with the supplied stats")
    for graph, label in [(g, "train") for g in train_graphs] + [(g, "validation") for g in val_graphs]:
        if getattr(graph, "split", None) != label:
            raise ValueError(f"graph {graph.structure_id} is not labelled {label!r}")

    schema = feature_schema()
    torch.manual_seed(config.seed)  # weight init + dropout
    gen = generator if generator is not None else torch.Generator().manual_seed(config.seed)
    model = SurfaceEncoder(config.model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    history: list[dict[str, Any]] = []
    best_val, best_epoch, best_state = float("inf"), 0, copy.deepcopy(model.state_dict())
    grads_finite, stopped_early = True, False

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        step_losses = []
        for clean in train_graphs:
            corrupt, target_mask, recon_mask = mask_graph(
                clean, schema, gen, config.masked_atom_rate
            )
            out = model([corrupt])[0]
            total = surface_loss(
                out["descriptor_predictions"], out["reconstruction"],
                clean, target_mask, recon_mask, schema,
            )["total"]
            optimizer.zero_grad()
            total.backward()
            grads_finite &= all(
                torch.isfinite(p.grad).all().item()
                for p in model.parameters()
                if p.grad is not None
            )
            optimizer.step()
            step_losses.append(total.item())

        row = {"epoch": epoch, "train_loss": float(np.mean(step_losses))}
        row.update(_validate(model, val_graphs, schema, config.masked_atom_rate, config.seed))
        history.append(row)

        if row["val_loss"] < best_val:
            best_val, best_epoch = row["val_loss"], epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.early_stopping_patience:
            stopped_early = True
            break

    model.load_state_dict(best_state)
    return TrainingResult(model, history, best_epoch, stopped_early, grads_finite, config.seed)


def save_checkpoint(
    path: str | Path,
    result: TrainingResult,
    config: TrainingConfig,
    stats: dict[str, Any],
    *,
    config_hash: str | None = None,
) -> None:
    """Write weights plus the hashes naming what produced them.

    Refuses (and writes nothing) if any provenance field is missing or empty.
    """
    provenance = {
        "normalizer_hash": stats.get("normalizer_hash"),
        "training_hash": stats.get("training_hash"),
        "training_membership": stats.get("training_membership"),
        "config_hash": config.config_hash() if config_hash is None else config_hash,
        "schema_hash": stats.get("schema_hash"),
        "seed": config.seed,
        "best_epoch": result.best_epoch,
    }
    _require_provenance(provenance)
    torch.save(
        {
            "state_dict": result.model.state_dict(),
            "model_config": dict(result.model.config),
            "provenance": provenance,
        },
        Path(path),
    )


def _require_provenance(provenance: dict[str, Any]) -> None:
    for key in _REQUIRED_PROVENANCE:
        if not provenance.get(key):
            raise ValueError(f"checkpoint provenance missing: {key}")


def load_checkpoint(path: str | Path) -> tuple[SurfaceEncoder, dict[str, Any]]:
    """Rebuild the encoder and return it with its provenance record."""
    payload = torch.load(Path(path), weights_only=True, map_location="cpu")
    provenance = payload.get("provenance") or {}
    _require_provenance(provenance)
    model = SurfaceEncoder(payload["model_config"])
    model.load_state_dict(payload["state_dict"])
    return model, provenance


@dataclass
class CorpusInputs:
    """Normalized, split-labelled graphs composed from a frozen report."""

    train_graphs: list[Data]
    val_graphs: list[Data]
    test_graphs: list[Data]
    stats: dict[str, Any]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_corpus_report(report_dir: str | Path) -> CorpusInputs:
    """Compose training inputs from a ``finalize_corpus.py`` report.

    Fails loudly if the release is not frozen (no ``splits.json`` /
    ``normalizer.json``) rather than training on a partial corpus.
    """
    report = Path(report_dir)
    for name in ("splits.json", "normalizer.json", "release.json"):
        if not (report / name).is_file():
            raise FileNotFoundError(
                f"{report / name} not found: the corpus release is not frozen, "
                "so there is no benchmark split to train on"
            )
    release = json.loads((report / "release.json").read_text())
    if release.get("status") != "frozen":
        raise ValueError(f"release status is {release.get('status')!r}, expected 'frozen' (blocked)")
    for name, key in (("splits.json", "splits"), ("normalizer.json", "normalizer")):
        if _sha256(report / name) != release[key]["sha256"]:
            raise ValueError(f"{name} does not match the hash recorded in release.json")

    splits = json.loads((report / "splits.json").read_text())
    stats = json.loads((report / "normalizer.json").read_text())
    schema = feature_schema()

    buckets: dict[str, list[Data]] = {"train": [], "validation": [], "test": []}
    for record in release["graph_records"]:
        graph_path = Path(record["path"])
        if _sha256(graph_path) != record["sha256"]:
            raise ValueError(f"graph hash mismatch: {graph_path}")
        # Hash-verified, locally generated PyG file (same trust as finalize_corpus.py).
        graph = torch.load(graph_path, weights_only=False, map_location="cpu")
        validate_graph(graph)
        graph.split = splits[graph.structure_id]
        buckets[graph.split].append(graph)

    train_ids = sorted(g.structure_id for g in buckets["train"])
    if train_ids != sorted(stats["training_membership"]):
        raise ValueError("normalizer training membership does not match the train split")
    normalized = {
        label: [apply_normalizer(g, stats, schema) for g in graphs]
        for label, graphs in buckets.items()
    }
    return CorpusInputs(normalized["train"], normalized["validation"], normalized["test"], stats)


__all__ = [
    "CorpusInputs",
    "TrainingConfig",
    "TrainingResult",
    "load_checkpoint",
    "load_corpus_report",
    "remap_model_config",
    "save_checkpoint",
    "train_encoder",
]
