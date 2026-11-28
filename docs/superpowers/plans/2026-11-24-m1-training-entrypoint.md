# M1 Training Entrypoint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development.

**Goal:** A CLI that trains the M1 surface encoder from a frozen corpus release and writes a checkpoint.

**Architecture:** A thin `scripts/train_m1.py` wiring the three existing functions — no new training logic. Everything it needs already exists in `antigenify_surface.training`.

**Tech Stack:** Python, argparse, torch (CPU), the existing `antigenify_surface` package.

**Spec:** `.claude/prds/m1-encoder-pretraining-decoupling.prd.md` (Milestone 2, code half).

## Global Constraints
- Reuse only; add no training logic. The CLI calls `load_corpus_report`, `TrainingConfig.from_recipe`, `train_encoder`, `save_checkpoint` exactly as `tests/test_training.py` uses them.
- GPU-free: tests run under `/opt/miniconda3/bin/python` (no `.venv`); use tiny configs (`max_epochs` 1).
- Fail loudly, don't invent: `load_corpus_report` already raises if the release is not frozen — the CLI must let that propagate (non-zero exit), not swallow it.
- No new dependency, no config flexibility beyond `--report/--recipe/--seed/--output`.

## Review Focus
- Not-frozen / missing report dir → the CLI exits non-zero with the loader's error, writes no checkpoint (owned by Task 1's test).
- `--output` checkpoint is reloadable by `load_checkpoint` with intact provenance (owned by Task 1's test).

---

### Task 1: `scripts/train_m1.py` CLI + console entry

**Files:**
- Create: `scripts/train_m1.py`
- Modify: `pyproject.toml` (`[project.scripts]` → `train-m1 = "..."` only if a module path is importable; otherwise document `python scripts/train_m1.py` and skip — do not restructure to force a console-script)
- Test: `tests/test_train_m1_cli.py` (written first by the tester)

**Interfaces (consume, do not reimplement):**
- `antigenify_surface.training.load_corpus_report(report_dir) -> CorpusInputs(train_graphs, val_graphs, test_graphs, stats)` — raises if not frozen.
- `TrainingConfig.from_recipe(recipe: dict, seed: int) -> TrainingConfig`.
- `train_encoder(train_graphs, val_graphs, config, *, stats) -> TrainingResult`.
- `save_checkpoint(path, result, config, stats)` ; `load_checkpoint(path) -> (model, provenance)`.

- [x] **Step 1 (tester): write the failing end-to-end test.** Build a tiny *frozen* report on disk (a few PyG graphs split train/val/test, a normalizer fitted on train, `splits.json`/`normalizer.json`/`release.json` with matching sha256 + `graph_records`), plus a tiny recipe. Run the CLI's `main([...])`; assert it exits 0, writes `--output`, and `load_checkpoint(output)` returns intact provenance. Add one case: a non-frozen/missing report → `main` raises / exits non-zero and writes no checkpoint. Reuse `tests/test_training.py` fixtures and `src/antigenify_surface/fixtures.py` where possible.

- [x] **Step 2: run it, confirm RED** (`main` / script missing).

- [x] **Step 3 (impl): implement `scripts/train_m1.py`.** `main(argv=None)`: argparse `--report --recipe --seed(=17) --output`; `inputs = load_corpus_report(report)`; `config = TrainingConfig.from_recipe(json.loads(recipe.read_text()), seed)`; `result = train_encoder(inputs.train_graphs, inputs.val_graphs, config, stats=inputs.stats)`; `save_checkpoint(output, result, config, inputs.stats)`; print a one-line JSON summary. Mirror `scripts/reachability_dryrun.py` for the `sys.path` insert of `src`. Add the `[project.scripts]` entry only if clean.

- [x] **Step 4: run tests GREEN** under `/opt/miniconda3/bin/python`.

- [x] **Step 5: commit** `scripts/train_m1.py`, `tests/test_train_m1_cli.py`, (optional) `pyproject.toml`.

**Close-out:** deliverables committed (`df826ee` test, `f1db371` impl); the `[project.scripts]` entry was intentionally **skipped** — `scripts/` is not a package, so it is run via `python scripts/train_m1.py` per this plan's own rule.

## Self-Review
- Spec coverage: the CLI is the only deliverable; it's one task. No corpus is produced here (that's Milestone 1); the test uses a synthetic frozen report.
- Proportion: the plan is longer than the ~20-line script by design — the real work is the frozen-report test fixture.
