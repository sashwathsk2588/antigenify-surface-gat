# run_m3a.py   usage: python run_m3a.py backbones | designs | all
#
# Verbatim from docs/scaffold-hpc-runbook.md section 4. Parameter names are
# run_driver's own; nothing here is guessed. Run from $WORK so that the
# vendored Sampler's pt_hub_dir (./.cache/torch, relative to cwd) and the
# cache_dir passed below resolve to the same staged cache (runbook 2.2).
import os
import sys
from pathlib import Path

from antigenify_surface.scaffold import load_config, run_driver
from antigenify_surface.scaffold.driver import format_run_report
from antigenify_surface.scaffold.vendored import DEFAULT_WEIGHTS, PROTEINMPNN_ROOT

step = sys.argv[1]
work = Path.cwd()
repo = Path(os.environ["REPO"])
weights = DEFAULT_WEIGHTS
mpnn_weights = PROTEINMPNN_ROOT / "vanilla_model_weights" / "v_48_020.pt"

report = run_driver(
    pool_path=Path(os.environ["POOL"]),
    out_dir=work / "out",
    config=load_config(repo / "configs" / "scaffold.json"),
    paths={"framediff_weights": weights, "proteinmpnn_weights": mpnn_weights},
    versions={
        "framediff_weights": "vendored-best_weights",
        "proteinmpnn_weights": "v_48_020",
    },
    adapters="real",
    step=step,
    weights_path=weights,
    cache_dir=work / ".cache" / "torch",
    gpu_id=0,
    mpnn_timeout=900,
)
print(format_run_report(report))
