# M3a: polyepitope scaffold generation

Implements `docs/superpowers/specs/2026-09-12-scaffold-generation-design.md`.

For one patient, M3a takes the top-N epitopes from their M2 pool and produces
designed single-chain scaffolds that carry those epitope sequences verbatim.

## Stages

| Stage | Module | Runs on |
|---|---|---|
| Pick top-N, plan the residue layout | `scaffold/layout.py` | laptop |
| Generate unconditional backbones of length L | `scaffold/backbone.py` | GPU (FrameDiff) |
| Design the sequence with cassettes fixed | `scaffold/design.py` | GPU (ProteinMPNN) |
| Refold and score scRMSD | `scaffold/refold.py`, `scaffold/geometry.py` | GPU (ESMFold) |
| Epitope preservation + self-consistency | `scaffold/validate.py` | laptop |
| Versioned export with provenance | `scaffold/export.py`, `scaffold/provenance.py` | laptop |
| Wiring and the funnel ledger | `scaffold/pipeline.py` | laptop |

Each epitope sits in a cassette — a fixed flank (default `AAY`), the epitope, the
same flank again — and the cassettes are spaced evenly along the scaffold. Every
other residue is ProteinMPNN's to design. Total length is the payload plus a
per-epitope body budget, clamped to FrameDiff's trained 100-500 residue range.

## Running it

Unit tests need no GPU and no vendored tools:

    python -m pytest tests/test_scaffold_*.py tests/integration/test_scaffold_pipeline.py

The real stack runs on a GPU pod (see the Runpod runbook) with the `scaffold` extra
installed:

    RUN_SCAFFOLD=1 python -m pytest tests/integration/test_scaffold_pipeline.py -q

Defaults live in `configs/scaffold.json`.

## What a passing design does and does not mean

An accepted design is a **self-consistent, designable scaffold carrying the
epitope sequences**: every fixed epitope residue is present verbatim at its
assigned position, and ESMFold refolds the designed sequence onto its generating
backbone within the scRMSD threshold.

It is not evidence of expression, proteasomal cleavage, MHC presentation, or
immunogenicity. FrameDiff generates the backbone with no knowledge of the
epitopes, so M3a also makes no claim that any epitope segment adopts a particular
structure — scRMSD measures whole-chain refolding agreement only. Fixed 3D
epitope geometry (motif-scaffolding) was considered and declined for M3a; surface
conditioning is M3b.
