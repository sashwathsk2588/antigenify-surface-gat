"""Self-consistency refolding behind an injected callable.

scRMSD compares the ESMFold structure of the *designed sequence* to the backbone
that sequence was designed for. It says whether the design refolds to its intended
backbone and nothing else: it is not evidence of expression, of MHC presentation,
or of any epitope adopting a particular structure.

The real ESMFold adapter is added in a later task and is exercised only by the
gated integration test.
"""

from __future__ import annotations

import math
import sys
from typing import Any, Callable

import numpy as np

from . import esm_compat, vendored
from ..geometry import aligned_rmsd, ca_coordinates

Folder = Callable[[str], dict[str, Any]]

# pLDDT lands in the B-factor field, columns 61-66 (0-based [60:66]), so a record
# shorter than 66 chars cannot hold one.
_BFACTOR_END = 66


def mean_plddt(pdb_text: str) -> float:
    """Mean CA B-factor, which is where ESMFold writes pLDDT (0-100)."""

    values = []
    for line in pdb_text.splitlines():
        if not (line[:6].strip() == "ATOM" and line[12:16].strip() == "CA"):
            continue
        # ca_coordinates only guards to column 54; a record truncated between 54
        # and 66 would otherwise die in float() with an empty string.
        if len(line) < _BFACTOR_END:
            raise ValueError(
                f"ATOM record too short to hold a B-factor ({len(line)} chars, "
                f"need {_BFACTOR_END}): {line!r}"
            )
        value = float(line[60:66])
        if not math.isfinite(value):
            raise ValueError(f"non-finite pLDDT B-factor {value!r} in: {line!r}")
        values.append(value)
    if not values:
        raise ValueError("no CA atoms found in PDB text")
    return sum(values) / len(values)


def refold(sequence: str, backbone_ca: np.ndarray, folder: Folder) -> dict[str, Any]:
    """Refold a designed sequence and score self-consistency against its backbone."""

    try:
        row = folder(sequence)
    except ValueError:
        raise  # already the boundary's contract type
    except Exception as error:
        # A real folder (ESMFold) can raise a CUDA OOM or other RuntimeError at
        # inference time. Re-raise as ValueError so the pipeline's per-design
        # handler records one refold failure instead of aborting the whole batch.
        raise ValueError(f"folder raised {type(error).__name__}: {error}") from error
    # The folder is an out-of-process GPU adapter, so validate its output at the
    # boundary rather than surfacing a bare KeyError downstream.
    if "pdb_text" not in row:
        raise ValueError("folder returned no 'pdb_text'")
    refolded_ca = ca_coordinates(row["pdb_text"])
    if refolded_ca.shape[0] != backbone_ca.shape[0]:
        raise ValueError(
            f"folder refolded {refolded_ca.shape[0]} residues, backbone has "
            f"{backbone_ca.shape[0]}"
        )
    # ESMFold can return non-finite coordinates for a hard sequence. Left alone
    # those reach aligned_rmsd's SVD as a cryptic LinAlgError; raise a clear error
    # at the boundary so the pipeline (Task 10) records a per-design refold failure
    # instead of aborting the patient's batch.
    if not np.isfinite(refolded_ca).all():
        raise ValueError("folder returned non-finite coordinates")
    return {
        "scrmsd": aligned_rmsd(refolded_ca, backbone_ca),
        "plddt": row.get("plddt"),
        "refolded_pdb": row["pdb_text"],
    }


def esmfold_folder(gpu_id: int | None = None, cache_dir: Any = None) -> Folder:
    """Build an ESMFold folder for self-consistency refolding (gated).

    Loads its own ESMFold weights rather than borrowing the FrameDiff sampler's, so
    the three adapters stay independent. Both models then sit on the GPU at once; on
    a tight card, pass `gpu_id` and run the stages on separate devices.

    `cache_dir` sets the process-global torch hub dir; the vendored Sampler also
    sets it (to its own config default), so if both adapters run in one process
    point them at the same path to avoid one silently redirecting the other's cache.

    fair-esm's ESMFold imports `openfold` at module scope, and `openfold` is not an
    installed package: only the vendored snapshot carries it. So this adapter puts the
    snapshot on `sys.path` itself instead of relying on the backbone adapter having
    done so, which a refold-only process never builds. This is not verified on a GPU.
    """

    try:
        import esm
        import torch
    except ImportError as error:
        raise RuntimeError(
            "fair-esm and torch are required for ESMFold refolding; install the "
            "'scaffold' extra in the Runpod pod's environment"
        ) from error

    if cache_dir is not None:
        torch.hub.set_dir(str(cache_dir))
    if torch.cuda.is_available():
        device = f"cuda:{gpu_id}" if gpu_id is not None else "cuda:0"
    else:
        device = "cpu"

    # esm and torch are imported above, before sys.path is touched, so the snapshot
    # can never shadow them. ensure_importable only now, right before the one call
    # that needs `openfold`. It prepends a root holding top-level `data`, `model`,
    # `config`, `analysis` and `experiments` packages, which could shadow same-named
    # third-party modules; that trade-off is unavoidable because openfold exists only
    # there, and the vendored sampler already runs ESMFold under the same sys.path.
    # It raises a clear RuntimeError when the snapshot is absent.
    already_on_path = str(vendored.SE3_ROOT) in sys.path
    root = vendored.ensure_importable()
    try:
        # After the snapshot is on the path (ESMFold imports openfold), before the
        # load: retries the import with the dataclass check relaxed if fair-esm hits it.
        esm_compat.ensure_esmfold_importable()
        model = esm.pretrained.esmfold_v1().eval().to(device)
    except (ImportError, ValueError) as error:
        # ImportError: a module is absent. ValueError: observed from fair-esm 2.0.0's
        # ESMFold import under Python 3.11 (a dataclass field with a mutable default),
        # but this try also spans weight loading and .to(device), so a ValueError from
        # those is caught here too; the message must not claim which step raised it.
        # Not bare Exception: other types (e.g. CUDA errors) surface as themselves.
        # A failed load must not leave the snapshot shadowing names for the rest of
        # the process (only if this call is what added it).
        if not already_on_path and str(root) in sys.path:
            sys.path.remove(str(root))
        if isinstance(error, ImportError):
            cause = "a module it needs is missing"
            hint = (
                "It needs the project environment (environment.yml) plus the "
                "vendored `openfold` under vendor/se3_diffusion"
            )
        else:
            cause = "loading it raised a ValueError"
            hint = (
                "This is not a missing module. Worth checking: the installed fair-esm "
                "version against this Python version, and the weights file"
            )
        raise RuntimeError(
            f"ESMFold could not be loaded: {cause} ({type(error).__name__}: "
            f"{error}). {hint}; see docs/scaffold-hpc-runbook.md"
        ) from error

    def fold(sequence: str) -> dict[str, Any]:
        with torch.no_grad():
            pdb_text = model.infer_pdb(sequence)
        return {"pdb_text": pdb_text, "plddt": mean_plddt(pdb_text)}

    return fold


__all__ = ["Folder", "esmfold_folder", "mean_plddt", "refold"]
