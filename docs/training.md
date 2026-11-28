# Frozen corpus and training transformations

The original 18-structure public pilot has **two eligible connected groups** (`1CRN_A`, `1UBQ_A`). It is **not a benchmark release**. `reports/corpus-pilot/release.json` freezes that result, complete membership, source/alignment/graph hashes and the failed ten-group gate. No benchmark splits or fitted benchmark normalizer are created while this gate is unmet. General-protein pilot results do not establish vaccine, GBM, neoantigen, or clinical performance.

## Persisted interfaces for training and CLI integration

- `eligible-manifest.json` is a JSON list of rows. The required string fields are `structure_id`, `accession`, `chain` (author namespace), `sequence` (deposited mmCIF polymer entity, never ATOM-derived), `canonical_protein_id`, `sequence_cluster`, `structure_hash` (raw PDB SHA256), `graph_path`, `source_url`, `access_date` (ISO date), `license_note`, and `preparation_hash` (strict prepared-atom digest). Additional evidence includes entity and label-chain IDs, sequence hash, citations/revisions, graph hash, provider-manifest hash and cleanup-record hash. `validate_manifest(rows)` checks the contract.
- `release.json` binds the release ID, explicit eligible membership, connected groups, manifest, alignment and exclusion file hashes, and graph records. `benchmark_eligible` must be true and `status` must be `frozen` before benchmark training. A blocked result has `splits: null` and `normalizer: null`.
- `splits.json`, when the gate passes, is exactly `{structure_id: "train"|"validation"|"test"}`. Check its SHA256 against the release. Set `graph.split = splits[graph.structure_id]` before fitting. Never infer training membership from filenames, directory order, or a missing split attribute.
- Graphs are local `torch_geometric.data.Data` objects, saved with `torch.save`, satisfying `validate_graph`: `x [N,75]`, `y [N,5]`, boolean `target_valid [N,5]`, `edge_index [2,E]`, `edge_attr [E,7]`, `pos [N,3]`, boolean `surf_mask`, dense `residue_index`, `atom_ids`, `structure_id`, and `feature_hash`. They are raw and unnormalized. Validate the recorded file SHA256 before `torch.load(..., weights_only=False, map_location="cpu")`; load only these locally generated trusted graph files. Explicitly check graph ID against the manifest row. The graph `feature_hash` is the strict descriptor cache key, not the serialized graph-file hash.
- `normalizer.json`, when available, contains `version`, `schema_hash`, `training_membership`, `training_records` (structure ID, feature hash and feature/validity tensor digest), `training_hash`, `upstream`, `targets`, `target_x_indices`, and `normalizer_hash`. `upstream` maps continuous column index strings to `{mean,scale,count}`; `targets` maps target index strings 0–4 to the same. The normalizer SHA256 is canonical sorted compact JSON excluding `normalizer_hash`; the release also records the ordinary JSON file SHA256. Preserve both membership and transformation hashes in checkpoints.

`fit_normalizer(graphs, feature_schema())` selects only explicitly labeled training graphs, excludes all validation/test values, and rejects all-missing training target families. Means/stds are atom-weighted and computed in float64 using population std; constant fields use scale 1. Binary/categorical columns remain unchanged. `apply_normalizer(g, stats, schema)` clones its input, scales each valid `y` family and corresponding appended `x` column with the *same* target statistics, keeps missing target/input entries at zero, and records `normalizer_hash`. Legacy upstream SASA column 41 retains independent statistics from strict atomic-SASA target 3 / appended column 63. Normalize once, before masking/corruption; fit rejects masked or already-normalized graphs. Synthetic fixture normalization tests are software smoke tests, never corpus evidence.

## Preparation and exclusions

The source files are frozen RCSB PDB/mmCIF pairs, CC0-1.0 coordinate data with depositor citation pointers. Chain/model selection isolates the requested author chain and model 1, records every discarded coordinate record, removes water, retains explicit hydrogen atoms for strict provider accounting, and rejects nonwater HETATM records in the selected model. It does not convert nonstandard residues or repair chemistry. The strict adapter performs and documents occupancy-based atom-site alternate selection. Any dropped source atom, replaced source hydrogen, or provider-added/ambiguous heavy atom is a failure, so some incomplete terminal/side-chain structures fail instead of being silently repaired. This holds in the pilot run (release original18-2026-09-10) and in the current code: `preparation/reconciliation.py` briefly classified and kept reconstructed heavy atoms and replaced hydrogens in a later re-run, and now rejects them (chemistry reconciliation removed on `fix/forbid-chemistry-reconciliation`), alongside mesh repair (removed on `fix/mesh-regularization-cardinal-rule`). Coordinate-preserving renames (e.g. C-terminal O to OT1, matched within 1e-3 Å) and provider-added hydrogens (protonation) remain accepted, recorded as `retained_input_atom` / `provider_added_hydrogen`; only reconstruction (a provider-added heavy atom with no name or coordinate match) and replaced/dropped source hydrogens are rejected.

Every selected structure uses the exact recorded `config.json`: CHARMM, pH 7.4, MSMS 1.4 Å / density 3 / `-no_rest`, fixed APBS settings, MDTraj 0.14 nm / 960-point strict atom SASA. Every subprocess phase is bounded at 60 seconds. Provider success alone is insufficient: descriptor validation, explicit descriptor/legacy stable-ID joins, heavy-atom selection, MOL2-ID bond joins, legacy-SASA surface selection and complete graph validation must all pass. Graph cutoff is 5 Å.

The original exclusions are six strict chemistry heavy-atom failures (1BNI, 1CSP, 1ENH, 1R69, 1TEN, 6MRR), two source-hydrogen accounting failures (1APS, 1VII), six degenerate-mesh failures (1LYZ, 1MJC, 1PGB, 1SHG, 2CI2, 5L33), and two unsupported heterogen failures (5PTI PO4, 7RSA TBU). The complete stage/error/sourcehash record is `exclusions.json`. No radius restarts, mesh repairs (including mesh regularization — degenerate-face removal or normal fixing), hydrogen stripping or parameterization fallbacks were used.

## Sequence clustering and leakage audit

`sequences.fasta` and `sequence-metadata.json` freeze exact deposited entities and canonical IDs derived from acquired `_struct_ref` UniProt references (or PDB entity IDs when absent). Biological assembly copies and missing coordinate residues do not shorten clustering sequences. MMseqs2 version/executable SHA256, exact argv, output SHA256, stdout and stderr are retained in `sequence-audit-command.json` and companion files.

The small corpus uses all-pairs `easy-search` with no prefilter, `--alignment-mode 3 -a 1 --seq-id-mode 0 --cov-mode 0`, no low-complexity mask, acceptance/rejection limits at their maximum, and an E-value bound far above every observed result. All ordered pairs and exact self-hit identity/coverage are checked. Output `fident`, `qcov`, `tcov` are **fractions**, not percentages; `nident/alnlen` independently verifies true sequence identity. Thresholds use exact integer identity counts and query/target coordinate spans, not the rounded three-decimal printed fractions; those printed fractions are checked against exact ratios. The first audit omitted backtrace (`-a 1`) and produced unusable zero `nident`; its output is retained as `initial-no-backtrace-*` and is not accepted evidence.

Qualifying relationships require identity ≥0.30 and query *and* target coverage ≥0.80. `cluster_alignments` unions these edges with canonical-protein and prior sequence groups. `assign_splits(rows, seed=17)` sorts connected groups, shuffles them with the seed, and assigns floor(0.8*n) train, floor(0.1*n) validation, remainder test. It rejects fewer than ten groups. `audit_splits` checks exact membership, intact connected groups and cross-split qualifying alignments. The finalizer reuses the exhaustive pair table, unions all qualifying edges before assignment, and audits afterward; a violation cannot be accepted by relabeling only one conformer.

## Durable storage and replay

Preserve `data/corpus-pilot/raw/`, `data/corpus-pilot/work/`, and `data/corpus-pilot/graphs/` outside ephemeral `.superpowers/sdd`. Raw source pairs and actual graph files are durable in the checkout; large MSMS/APBS intermediates should remain local, not be committed. Hashes bind this run to absolute local paths, so moving/rebuilding provider artifacts may require regenerated cache keys and provenance. The later CLI can consume saved graphs without reopening SDD scratch. No original vendored example was edited.

From the checkout, with an acquired directory containing an `acquisition.json` ledger and accession PDB/mmCIF pairs:

```sh
PYTHONPATH=src .venv/bin/python scripts/freeze_corpus.py \
  --sources /absolute/path/to/acquired-pairs \
  --provider /Users/sashwathselvakumar/Documents/Biohub/antigenify-providers \
  --msms /Users/sashwathselvakumar/Documents/Biohub/antigenify-msms/msms_Arm64_2.6.1/msms_Arm64_2.6.1
```

A new report/storage directory can be selected with `--report` and `--storage`. To append additional acquired candidates without rerunning existing providers, add `--resume`; identical settings/source hashes are required. Every source ledger must include explicit `selections` keyed by accession, e.g. `{"1YU5":{"auth_asym_id":"X","model":1}}`. Author chain and model are never guessed from the accession or label chain. The original 18 selections are frozen in the durable merged ledger. The merged ledger is persisted in the report. Then:

```sh
PYTHONPATH=src .venv/bin/python scripts/audit_corpus_sequences.py \
  --sources reports/corpus-pilot --raw data/corpus-pilot/raw \
  --mmseqs /Users/sashwathselvakumar/Documents/Biohub/antigenify-mmseqs/mmseqs/bin/mmseqs
PYTHONPATH=src .venv/bin/python scripts/finalize_corpus.py
PYTHONPATH=src .venv/bin/python -m pytest tests/test_data.py tests/test_corpus.py -q
```

Finalization exits 2 for an explicitly blocked benchmark gate and 0 for a fully frozen release. The current original18 result exits 2. Expansion requires a new recorded candidate decision and renewed sequence audit; it must not lower the gate or silently split homologs.

Training entrypoint (aborts with the loader's error unless the release is frozen; `--seed` defaults to 17): `/opt/miniconda3/bin/python scripts/train_m1.py --report <frozen-report-dir> --recipe configs/gat.json --output <ckpt-path>`
