"""M1 encoder training entrypoint: frozen corpus release -> reloadable checkpoint.

Boundary: pure wiring over `antigenify_surface.training`. It adds no training logic
and does not catch the release loader's errors, so a non-frozen or incomplete release
aborts before any checkpoint is written. The training loss is a representation-learning
quantity only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # scripts in this repo run with src on the path
    sys.path.insert(0, str(ROOT / "src"))

from antigenify_surface.training import (  # noqa: E402
    TrainingConfig,
    load_corpus_report,
    save_checkpoint,
    train_encoder,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="frozen corpus report directory")
    parser.add_argument("--recipe", type=Path, required=True, help="recipe JSON (e.g. configs/gat.json)")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, required=True, help="checkpoint path to write")
    args = parser.parse_args(argv)

    # Deliberately unguarded: a blocked/missing release must raise, not be swallowed.
    inputs = load_corpus_report(args.report)
    config = TrainingConfig.from_recipe(json.loads(args.recipe.read_text()), args.seed)
    result = train_encoder(inputs.train_graphs, inputs.val_graphs, config, stats=inputs.stats)
    save_checkpoint(args.output, result, config, inputs.stats)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "best_epoch": result.best_epoch,
                "stopped_early": result.stopped_early,
            }
        )
    )


__all__ = ["main"]

if __name__ == "__main__":
    main()
