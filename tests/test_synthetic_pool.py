"""The synthetic smoke-run pool loads through the real M3a loader and labels itself."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from antigenify_surface.scaffold.config import ScaffoldConfig
from antigenify_surface.scaffold.layout import load_epitope_pool, plan_layout, top_epitopes

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_synthetic_pool.py"
PATIENT_ID = "SYNTHETIC-SMOKE-01"


def _write_pool(tmp_path: Path) -> Path:
    out = tmp_path / "pool.json"
    # Scripts in this repo rely on PYTHONPATH=src rather than an installed package.
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run([sys.executable, str(SCRIPT), str(out)], check=True, env=env)
    return out


def test_synthetic_pool_loads_and_is_self_labeled(tmp_path):
    out = _write_pool(tmp_path)
    assert out.is_file()

    # Read n_epitopes from the config so a config change cannot silently
    # invalidate the pool.
    n = json.loads((ROOT / "configs" / "scaffold.json").read_text())["n_epitopes"]

    patient_id, epitopes, sha = load_epitope_pool(out)
    assert patient_id == PATIENT_ID
    assert len(epitopes) >= n
    assert len(sha) == 64

    ranks = [e["rank"] for e in top_epitopes(epitopes, n)]
    assert ranks == sorted(ranks)

    assert json.loads(out.read_text())["provenance"]["origin"] == "synthetic"
    assert all(e["patient_id"] == PATIENT_ID for e in epitopes)

    # The pool must be fit for the actual M3a path, not just the loader. plan_layout
    # is what driver.py calls after top_epitopes; it reads fields that the schema
    # does not police (gene, hgvsp). This assertion catches field-shape regressions
    # that KeyError at run time but pass the schema loader.
    config = ScaffoldConfig(
        n_epitopes=n,
        flank="AAY",
        body_per_epitope=25,
        min_length=100,
        max_length=500,
        samples_per_length=10,
        seq_per_sample=8,
        scrmsd_threshold=2.0,
        backbone_seed=123,
        design_seed=38,
    )
    layout = plan_layout(top_epitopes(epitopes, n), config)
    assert layout["length"] >= config.min_length
