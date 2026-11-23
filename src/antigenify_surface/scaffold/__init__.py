"""M3a polyepitope scaffold generation: M2 epitope pools to designable scaffolds.

The heavy tools (FrameDiff, ProteinMPNN, ESMFold) are injected as callables and
their builders import nothing at module load, so this package imports on a laptop
with no GPU. It does pull in M2's package for the pool schema and hash freezing.
"""

from .backbone import generate_backbones
from .config import ScaffoldConfig, load_config
from .design import design_sequences, fixed_positions, stamp_fixed_sequence
from .driver import run_driver
from .export import export_patient_designs
from ..geometry import aligned_rmsd, ca_coordinates
from .layout import layout_summary, load_epitope_pool, plan_layout, top_epitopes
from .pipeline import accepted_designs, run_scaffold_generation
from .preflight import Finding, PreflightReport, run_preflight
from .provenance import freeze_scaffold_inputs
from .refold import refold
from .validate import epitope_preservation, evaluate_design, flanks_preserved

__all__ = [
    "Finding",
    "PreflightReport",
    "ScaffoldConfig",
    "accepted_designs",
    "aligned_rmsd",
    "ca_coordinates",
    "design_sequences",
    "epitope_preservation",
    "evaluate_design",
    "export_patient_designs",
    "fixed_positions",
    "flanks_preserved",
    "freeze_scaffold_inputs",
    "generate_backbones",
    "layout_summary",
    "load_config",
    "load_epitope_pool",
    "plan_layout",
    "refold",
    "run_driver",
    "run_preflight",
    "run_scaffold_generation",
    "stamp_fixed_sequence",
    "top_epitopes",
]
