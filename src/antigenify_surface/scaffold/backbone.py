"""Unconditional FrameDiff backbone generation behind an injected callable.

The backbone carries no knowledge of the epitopes; they enter only at the design
step as fixed sequence positions. That is the deliberate M3a limitation, not an
oversight: nothing here constrains epitope geometry.

The real FrameDiff adapter is added in a later task and is exercised only by the
gated integration test.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable

from .esm_compat import ensure_esmfold_importable
from ..geometry import ca_coordinates
from .vendored import DEFAULT_WEIGHTS, PROTEINMPNN_ROOT, ensure_importable, require

BackboneGenerator = Callable[[int, int, int], Iterable[dict[str, Any]]]


def generate_backbones(
    length: int,
    samples: int,
    seed: int,
    generator: BackboneGenerator,
) -> list[dict[str, Any]]:
    """Generate `samples` backbones of `length` residues, validating every row."""

    rows = list(generator(length, samples, seed))
    if len(rows) != samples:
        raise ValueError(f"generator returned {len(rows)} backbones, expected {samples}")
    backbones: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        # The generator is an out-of-process GPU adapter, so name the offending
        # backbone rather than surfacing a bare KeyError from inside a batch.
        if "pdb_text" not in row:
            raise ValueError(f"backbone {index} is missing the 'pdb_text' key")
        pdb_text = row["pdb_text"]
        # Prefer the generator's own id in errors: that is what a log grep uses,
        # whereas the ordinal is only a position within this batch.
        identifier = row.get("backbone_id") or f"backbone_{index}"
        residues = int(ca_coordinates(pdb_text).shape[0])
        if residues != length:
            raise ValueError(
                f"backbone {identifier} has {residues} residues, expected {length}"
            )
        backbones.append({"backbone_id": identifier, "pdb_text": pdb_text})
    return backbones


def framediff_generator(
    weights_path: Path | None = None,
    gpu_id: int | None = None,
    num_t: int = 500,
    noise_scale: float = 0.1,
) -> BackboneGenerator:
    """Build a backbone generator backed by the vendored FrameDiff sampler (gated).

    Calls the vendored `Sampler.sample` / `save_traj` directly and skips the
    snapshot's own ProteinMPNN+ESMFold self-consistency loop: M3a runs that itself,
    with the epitope cassettes fixed.

    Known limitation (GPU-only, not reproducible on the laptop): the vendored
    `Sampler.__init__` unconditionally loads its own ESMFold model
    (`inference_se3_diffusion.py:125`) even though M3a never calls the
    self-consistency loop that uses it. On a single-GPU node that dead model sits
    in memory alongside the one `esmfold_folder` loads for real refolding, and its
    first-run hub download needs network. Run backbone generation and refolding as
    separate steps/processes on a tight card, or stub `esm.pretrained.esmfold_v1`
    around the `Sampler(...)` construction (validate that on the GPU node).
    """

    # Cheap path checks first, before sys.path is touched, so an absent tool is a
    # plain error rather than a half-initialised import state.
    weights = require(Path(weights_path) if weights_path else DEFAULT_WEIGHTS)
    root = ensure_importable()

    try:
        import numpy as np
        import torch
        from omegaconf import OmegaConf

        from experiments.inference_se3_diffusion import Sampler
    except ImportError as error:
        # ensure_importable prepended the vendored root; a failed import must not
        # leave it on sys.path shadowing top-level package names (data, model,
        # config, analysis, experiments) for the rest of the process.
        if sys.path and sys.path[0] == str(root):
            sys.path.pop(0)
        raise RuntimeError(
            "the vendored FrameDiff stack is required for backbone generation; it "
            "needs the environment from environment.yml (GPUtil, biotite, dm-tree, "
            "mdtraj and others; see docs/scaffold-hpc-runbook.md), not just the "
            "'scaffold' pip extra"
        ) from error

    # The vendored Sampler.__init__ calls esm.pretrained.esmfold_v1() itself and vendor/
    # is pinned, so the ESMFold import repair has to happen here, before it is built.
    ensure_esmfold_importable()

    # inference.yaml declares `defaults: [base]`, which only hydra resolves, so
    # merge the two files by hand and drop the key.
    conf = OmegaConf.merge(
        OmegaConf.load(root / "config" / "base.yaml"),
        OmegaConf.load(root / "config" / "inference.yaml"),
    )
    OmegaConf.set_struct(conf, False)
    conf.pop("defaults", None)
    conf.inference.weights_path = str(weights)
    conf.inference.pmpnn_dir = str(PROTEINMPNN_ROOT)
    conf.inference.gpu_id = gpu_id
    conf.inference.diffusion.num_t = num_t
    conf.inference.diffusion.noise_scale = noise_scale

    def generate(length: int, samples: int, seed: int) -> list[dict[str, Any]]:
        with tempfile.TemporaryDirectory() as scratch:
            run_conf = OmegaConf.create(OmegaConf.to_container(conf, resolve=False))
            run_conf.inference.seed = seed
            run_conf.inference.name = f"m3a_len{length}_seed{seed}"
            run_conf.inference.output_dir = scratch
            # The vendored sampler seeds its own rng from the config; the diffusion
            # draws come from torch's global generator, so seed that too.
            torch.manual_seed(seed)
            sampler = Sampler(run_conf)

            rows: list[dict[str, Any]] = []
            for index in range(samples):
                sample_dir = Path(scratch) / f"sample_{index}"
                sample_dir.mkdir(parents=True, exist_ok=True)
                output = sampler.sample(length)
                paths = sampler.save_traj(
                    output["prot_traj"],
                    output["rigid_0_traj"],
                    np.ones(length),
                    output_dir=str(sample_dir),
                )
                rows.append(
                    {
                        "backbone_id": f"bb_len{length}_seed{seed}_{index}",
                        "pdb_text": Path(paths["sample_path"]).read_text(),
                    }
                )
            return rows

    return generate


__all__ = ["BackboneGenerator", "framediff_generator", "generate_backbones"]
