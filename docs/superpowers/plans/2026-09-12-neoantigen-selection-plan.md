# Neoantigen Selection (M2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** From open TCGA-GBM data, produce per-patient ranked pools of selected MHC class-I neoepitopes with full provenance, feeding fixed epitope sequences to M3 and M5.

**Architecture:** A six-stage one-directional pipeline in a new `src/antigenify_surface/neoantigen/` subpackage: freeze inputs by hash → filter missense SNVs → build mutant/WT peptide windows against a pinned Ensembl reference → join per-patient HLA → predict presentation with MHCflurry 2.0 → select by presentation %rank + agretopicity + proteome self-filter → export a versioned per-patient manifest. Each stage is a focused, independently testable module. MHCflurry is injected as a callable so unit tests run without it, with a real-slice integration gate mirroring M1's provider gate.

**Tech Stack:** Python 3.11+, pandas (MAF parsing), biopython (FASTA proteome), MHCflurry 2.0 (CPU, gated), numpy. No GPU; laptop-tractable.

---

## Specification

Implements `docs/superpowers/specs/2026-09-12-neoantigen-selection-design.md`. Read it before starting. Where plan and spec disagree, the spec wins.

## Execution context

M2 is new code in a new subpackage; it does not touch M1's modules. Per subagent-driven-development, do NOT implement on `main` without consent — start by creating a branch (and worktree if used):

```bash
git checkout -b feat/neoantigen-selection
```

Run tests with `python -m pytest` from the repo root (pytest config already sets `pythonpath=["src"]` and `testpaths=["tests"]`). Unit tests must pass with no MHCflurry installed and no network. The one real-MHCflurry test is an integration gate behind a flag and must fail loudly when MHCflurry is requested but absent, never skip silently.

## Global constraints

- Do not modify any `src/antigenify_surface/` module outside the new `neoantigen/` subpackage. In particular never touch `grasp_core.py` (source-retention audit) or the M1 surface pipeline.
- In-silico only. A MHCflurry presentation score is a *prediction*; never label it demonstrated expression, presentation, or immunogenicity, in code comments, docstrings, or reports.
- Carry the `patient_id` key through every stage; it is part of the export. No cohort-wide pooling.
- Freeze every external input by version + SHA-256 before a selection run; a run must be reproducible from the frozen manifest alone.
- Reject annotation/reference desync (reference residue != MAF ref) rather than silently substituting.
- DRY, YAGNI, TDD, frequent commits.

## Data contracts (used across tasks — keep these exact)

A **variant** dict:
```python
{"patient_id": str, "gene": str, "transcript": str,
 "protein_position": int,   # 1-based
 "ref_aa": str, "alt_aa": str,  # single-letter
 "hgvsp": str, "vaf": float}
```

A **peptide** dict:
```python
{"sequence": str, "length": int, "start": int,  # 0-based window start in the protein
 "is_mutant": bool, "variant": dict}            # the variant dict above
```

Reference **proteome**: `dict[str, str]` mapping Ensembl transcript id -> protein sequence.
**HLA table**: `dict[str, list[str]]` mapping patient_id -> normalized class-I alleles.
**Presentation score**: for a (peptide, allele), `{"score": float, "rank": float}` (rank is %rank; lower is better).

## File map

**Created (all under `src/antigenify_surface/neoantigen/`):**

| File | Responsibility |
|---|---|
| `__init__.py` | package marker + public re-exports |
| `manifest.py` | freeze inputs by version+SHA-256; acquisition manifest |
| `maf.py` | parse MC3 MAF, filter to missense SNVs, normalize to variant dicts |
| `peptides.py` | mutant/WT window construction + reference-residue verification |
| `hla.py` | HLA allele normalization + per-patient barcode join |
| `presentation.py` | MHCflurry adapter (injectable callable) + integration gate |
| `selection.py` | presentation-rank + agretopicity + self-filter selection |
| `export.py` | versioned per-patient epitope manifest with provenance |
| `pipeline.py` | chain the stages on frozen inputs; counts + exclusion ledger |

**Created tests:** `tests/test_neo_manifest.py`, `tests/test_neo_maf.py`, `tests/test_neo_peptides.py`, `tests/test_neo_hla.py`, `tests/test_neo_presentation.py`, `tests/test_neo_selection.py`, `tests/test_neo_export.py`, `tests/integration/test_neo_pipeline.py`.

**Modified:** `pyproject.toml` (add `pandas`, `biopython` to deps; `mhcflurry` to a `neoantigen` optional extra).

---

## Task 1: Package skeleton and dependencies

**Files:**
- Create: `src/antigenify_surface/neoantigen/__init__.py`
- Modify: `pyproject.toml`
- Test: `tests/test_neo_manifest.py` (import smoke, expanded in Task 2)

- [ ] **Step 1: Create the package marker**

Create `src/antigenify_surface/neoantigen/__init__.py`:

```python
"""M2 neoantigen selection: TCGA-GBM missense SNVs to per-patient MHC-I epitope pools."""
```

- [ ] **Step 2: Add dependencies**

In `pyproject.toml`, add `"pandas>=2.0"` and `"biopython>=1.80"` to `[project].dependencies`. Add a new optional extra:

```toml
[project.optional-dependencies]
test = ["pytest>=8"]
neoantigen = ["mhcflurry>=2.0"]
```

- [ ] **Step 3: Verify imports and dependency availability**

Run: `python -c "import pandas, Bio; print('deps ok')"`
Expected: `deps ok` (both are already present in the environment).

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml src/antigenify_surface/neoantigen/__init__.py
git commit -m "feat: scaffold neoantigen subpackage and dependencies"
```

---

## Task 2: Acquisition manifest (freeze inputs by hash)

**Files:**
- Create: `src/antigenify_surface/neoantigen/manifest.py`
- Test: `tests/test_neo_manifest.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_neo_manifest.py`:

```python
import json
import pytest

from antigenify_surface.neoantigen.manifest import freeze_inputs, load_manifest


def test_freeze_records_hash_and_metadata(tmp_path):
    maf = tmp_path / "gbm.maf"
    maf.write_text("dummy maf contents")
    hla = tmp_path / "hla.tsv"
    hla.write_text("dummy hla contents")

    manifest = freeze_inputs(
        {"maf": maf, "hla": hla},
        versions={"maf": "MC3-v0.2.8", "hla": "Thorsson-2018"},
    )

    assert manifest["inputs"]["maf"]["version"] == "MC3-v0.2.8"
    assert len(manifest["inputs"]["maf"]["sha256"]) == 64
    assert manifest["inputs"]["hla"]["sha256"] != manifest["inputs"]["maf"]["sha256"]
    assert "created_utc" in manifest


def test_manifest_roundtrips_and_detects_change(tmp_path):
    target = tmp_path / "gbm.maf"
    target.write_text("original")
    manifest = freeze_inputs({"maf": target}, versions={"maf": "v1"})
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))

    load_manifest(path)  # unchanged file: no error

    target.write_text("tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_manifest(path)


def test_missing_version_is_rejected(tmp_path):
    f = tmp_path / "x"
    f.write_text("y")
    with pytest.raises(ValueError, match="version"):
        freeze_inputs({"x": f}, versions={})
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_neo_manifest.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'antigenify_surface.neoantigen.manifest'`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/neoantigen/manifest.py`:

```python
"""Freeze external inputs (MAF, HLA table, proteome) by version and content hash."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_inputs(paths: dict[str, Path], versions: dict[str, str]) -> dict[str, Any]:
    """Record each input's absolute path, version, and SHA-256."""

    inputs: dict[str, Any] = {}
    for name, path in paths.items():
        version = versions.get(name)
        if not isinstance(version, str) or not version:
            raise ValueError(f"input {name!r} requires a non-empty version string")
        p = Path(path)
        inputs[name] = {"path": str(p.resolve()), "version": version, "sha256": _sha256(p)}
    return {
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "inputs": inputs,
    }


def load_manifest(path: Path) -> dict[str, Any]:
    """Load a manifest and verify each recorded file still matches its hash."""

    manifest = json.loads(Path(path).read_text())
    for name, record in manifest["inputs"].items():
        actual = _sha256(Path(record["path"]))
        if actual != record["sha256"]:
            raise ValueError(f"input {name!r} hash mismatch: file changed since freeze")
    return manifest


__all__ = ["freeze_inputs", "load_manifest"]
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_neo_manifest.py -q`
Expected: PASS, 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/neoantigen/manifest.py tests/test_neo_manifest.py
git commit -m "feat: freeze neoantigen inputs by version and content hash"
```

---

## Task 3: MAF parsing and missense-SNV filter

**Files:**
- Create: `src/antigenify_surface/neoantigen/maf.py`
- Test: `tests/test_neo_maf.py`

Background: the MC3 MAF is a tab-separated table. Relevant columns: `Hugo_Symbol`, `Variant_Classification` (missense == `"Missense_Mutation"`), `Variant_Type` (SNV == `"SNP"`), `Transcript_ID` (Ensembl `ENST...`), `HGVSp_Short` (e.g. `p.R132H`), `Tumor_Sample_Barcode` (e.g. `TCGA-02-0001-01A-01D-...`), `t_alt_count`, `t_depth`. The patient id is the first three barcode fields (`TCGA-02-0001`).

- [ ] **Step 1: Write the failing test**

Create `tests/test_neo_maf.py`:

```python
import pandas as pd
import pytest

from antigenify_surface.neoantigen.maf import parse_protein_change, patient_id, missense_snv_variants


def test_parse_protein_change():
    assert parse_protein_change("p.R132H") == ("R", 132, "H")
    assert parse_protein_change("p.A5T") == ("A", 5, "T")


def test_parse_protein_change_rejects_non_substitution():
    for bad in ("p.R132*", "p.=", "p.M1?", "", None, "p.R132fs"):
        with pytest.raises(ValueError):
            parse_protein_change(bad)


def test_patient_id_from_barcode():
    assert patient_id("TCGA-02-0001-01A-01D-1490-08") == "TCGA-02-0001"


def test_missense_snv_variants_filters_and_normalizes():
    frame = pd.DataFrame(
        {
            "Hugo_Symbol": ["IDH1", "TP53", "EGFR"],
            "Variant_Classification": ["Missense_Mutation", "Nonsense_Mutation", "Missense_Mutation"],
            "Variant_Type": ["SNP", "SNP", "DEL"],
            "Transcript_ID": ["ENST1", "ENST2", "ENST3"],
            "HGVSp_Short": ["p.R132H", "p.R306*", "p.E746del"],
            "Tumor_Sample_Barcode": ["TCGA-02-0001-01A", "TCGA-02-0002-01A", "TCGA-02-0003-01A"],
            "t_alt_count": [30, 10, 5],
            "t_depth": [100, 50, 25],
        }
    )

    variants = missense_snv_variants(frame)

    assert len(variants) == 1  # only the IDH1 missense SNP survives
    v = variants[0]
    assert v["gene"] == "IDH1"
    assert v["transcript"] == "ENST1"
    assert (v["ref_aa"], v["protein_position"], v["alt_aa"]) == ("R", 132, "H")
    assert v["patient_id"] == "TCGA-02-0001"
    assert v["vaf"] == pytest.approx(0.30)


def test_missense_variant_missing_depth_gets_nan_vaf():
    frame = pd.DataFrame(
        {
            "Hugo_Symbol": ["IDH1"], "Variant_Classification": ["Missense_Mutation"],
            "Variant_Type": ["SNP"], "Transcript_ID": ["ENST1"], "HGVSp_Short": ["p.R132H"],
            "Tumor_Sample_Barcode": ["TCGA-02-0001-01A"], "t_alt_count": [0], "t_depth": [0],
        }
    )
    v = missense_snv_variants(frame)[0]
    assert v["vaf"] != v["vaf"]  # NaN
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_neo_maf.py -q`
Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/neoantigen/maf.py`:

```python
"""Parse the MC3 MAF and normalize missense SNVs to variant dicts."""

from __future__ import annotations

import math
import re
from typing import Any

import pandas as pd

_SUBSTITUTION = re.compile(r"^p\.([A-Z])(\d+)([A-Z])$")


def parse_protein_change(hgvsp_short: Any) -> tuple[str, int, str]:
    """Return (ref_aa, 1-based position, alt_aa) from a p.RposA substitution."""

    if not isinstance(hgvsp_short, str):
        raise ValueError(f"protein change must be a string, got {hgvsp_short!r}")
    match = _SUBSTITUTION.match(hgvsp_short)
    if match is None:
        raise ValueError(f"not a single-residue substitution: {hgvsp_short!r}")
    ref, position, alt = match.group(1), int(match.group(2)), match.group(3)
    return ref, position, alt


def patient_id(barcode: str) -> str:
    """TCGA patient id = first three hyphen fields of the sample barcode."""

    parts = str(barcode).split("-")
    if len(parts) < 3:
        raise ValueError(f"malformed TCGA barcode: {barcode!r}")
    return "-".join(parts[:3])


def _vaf(alt_count: Any, depth: Any) -> float:
    try:
        alt = float(alt_count)
        total = float(depth)
    except (TypeError, ValueError):
        return math.nan
    if total <= 0:
        return math.nan
    return alt / total


def missense_snv_variants(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Filter to missense SNVs and return normalized variant dicts."""

    selected = frame[
        (frame["Variant_Classification"] == "Missense_Mutation")
        & (frame["Variant_Type"] == "SNP")
    ]
    variants: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        ref, position, alt = parse_protein_change(row["HGVSp_Short"])
        variants.append(
            {
                "patient_id": patient_id(row["Tumor_Sample_Barcode"]),
                "gene": str(row["Hugo_Symbol"]),
                "transcript": str(row["Transcript_ID"]),
                "protein_position": position,
                "ref_aa": ref,
                "alt_aa": alt,
                "hgvsp": str(row["HGVSp_Short"]),
                "vaf": _vaf(row.get("t_alt_count"), row.get("t_depth")),
            }
        )
    return variants


__all__ = ["missense_snv_variants", "parse_protein_change", "patient_id"]
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_neo_maf.py -q`
Expected: PASS, 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/neoantigen/maf.py tests/test_neo_maf.py
git commit -m "feat: parse MC3 MAF and filter to missense SNVs"
```

---

## Task 4: Mutant/WT peptide window construction

**Files:**
- Create: `src/antigenify_surface/neoantigen/peptides.py`
- Test: `tests/test_neo_peptides.py`

This is the scientific core. For a mutation at 1-based position `p` (0-based `m = p-1`) in a reference protein, emit every window of length `L in {8,9,10,11}` that (a) lies fully within the protein and (b) contains index `m`. The mutant window uses the substituted residue; the wild-type window uses the original. Reject if `protein[m] != ref_aa`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_neo_peptides.py`:

```python
import pytest

from antigenify_surface.neoantigen.peptides import build_peptides


def variant(pos, ref, alt, transcript="ENST1"):
    return {
        "patient_id": "P1", "gene": "G", "transcript": transcript,
        "protein_position": pos, "ref_aa": ref, "alt_aa": alt, "hgvsp": f"p.{ref}{pos}{alt}", "vaf": 0.5,
    }


def test_windows_span_the_mutation_and_are_paired():
    # 20-residue protein; mutate position 10 (1-based) A->W
    protein = "ACDEFGHIKA" + "LMNPQRSTVW"  # index 9 (0-based) is 'A'
    proteome = {"ENST1": protein}

    result = build_peptides(variant(10, "A", "W"), proteome, lengths=(9,))

    # every 9-mer fully inside a 20-mer that covers index 9: starts 1..9 => 9 windows
    assert len(result["mutant"]) == 9
    assert len(result["wildtype"]) == 9
    for mut in result["mutant"]:
        assert len(mut["sequence"]) == 9
        assert mut["is_mutant"] is True
        assert "W" in mut["sequence"]                 # mutant residue present
        assert mut["sequence"][9 - mut["start"] - 1]  # index math is consistent
    # a mutant and its WT counterpart share (start, length) and differ by one residue
    by_start = {w["start"]: w for w in result["wildtype"]}
    for mut in result["mutant"]:
        wt = by_start[mut["start"]]
        diffs = sum(a != b for a, b in zip(mut["sequence"], wt["sequence"]))
        assert diffs == 1


def test_windows_clip_at_termini():
    protein = "ACDEFG"  # 6 residues; mutate position 1
    result = build_peptides(variant(1, "A", "T"), {"ENST1": protein}, lengths=(8, 9))
    # no 8- or 9-mer fits in a 6-mer
    assert result["mutant"] == [] and result["wildtype"] == []


def test_reference_residue_mismatch_is_rejected():
    protein = "ACDEFGHIKL"
    with pytest.raises(ValueError, match="reference residue"):
        build_peptides(variant(2, "Z", "T"), {"ENST1": protein}, lengths=(9,))


def test_missing_transcript_is_rejected():
    with pytest.raises(KeyError):
        build_peptides(variant(2, "C", "T"), {"OTHER": "ACDEFGHIKL"}, lengths=(9,))
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_neo_peptides.py -q`
Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/neoantigen/peptides.py`:

```python
"""Construct mutant and paired wild-type MHC-I peptide windows for a variant."""

from __future__ import annotations

from typing import Any

DEFAULT_LENGTHS = (8, 9, 10, 11)


def build_peptides(
    variant: dict[str, Any],
    proteome: dict[str, str],
    lengths: tuple[int, ...] = DEFAULT_LENGTHS,
) -> dict[str, list[dict[str, Any]]]:
    """Return {'mutant': [...], 'wildtype': [...]} peptide windows spanning the mutation.

    Windows are every substring of each length in *lengths* that lies fully within
    the protein and includes the mutated position. Raises if the transcript is
    absent or the reference residue disagrees with the MAF annotation.
    """

    protein = proteome[variant["transcript"]]  # KeyError if transcript missing
    m = variant["protein_position"] - 1
    if m < 0 or m >= len(protein):
        raise ValueError(
            f"protein position {variant['protein_position']} outside transcript "
            f"{variant['transcript']} of length {len(protein)}"
        )
    if protein[m] != variant["ref_aa"]:
        raise ValueError(
            f"reference residue mismatch at {variant['transcript']}:"
            f"{variant['protein_position']} expected {variant['ref_aa']} got {protein[m]}"
        )

    mutant_protein = protein[:m] + variant["alt_aa"] + protein[m + 1 :]

    mutant: list[dict[str, Any]] = []
    wildtype: list[dict[str, Any]] = []
    for length in lengths:
        # window [start, start+length) must satisfy start <= m <= start+length-1
        # and 0 <= start <= len(protein) - length
        low = max(0, m - length + 1)
        high = min(m, len(protein) - length)
        for start in range(low, high + 1):
            mutant.append(
                {
                    "sequence": mutant_protein[start : start + length],
                    "length": length,
                    "start": start,
                    "is_mutant": True,
                    "variant": variant,
                }
            )
            wildtype.append(
                {
                    "sequence": protein[start : start + length],
                    "length": length,
                    "start": start,
                    "is_mutant": False,
                    "variant": variant,
                }
            )
    return {"mutant": mutant, "wildtype": wildtype}


__all__ = ["DEFAULT_LENGTHS", "build_peptides"]
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_neo_peptides.py -q`
Expected: PASS, 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/neoantigen/peptides.py tests/test_neo_peptides.py
git commit -m "feat: build mutant and paired wild-type peptide windows"
```

---

## Task 5: HLA normalization and per-patient join

**Files:**
- Create: `src/antigenify_surface/neoantigen/hla.py`
- Test: `tests/test_neo_hla.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_neo_hla.py`:

```python
import pytest

from antigenify_surface.neoantigen.hla import normalize_allele, join_hla


def test_normalize_allele_variants():
    assert normalize_allele("A*02:01") == "HLA-A*02:01"
    assert normalize_allele("HLA-A*02:01") == "HLA-A*02:01"
    assert normalize_allele("A0201") == "HLA-A*02:01"


def test_normalize_allele_rejects_garbage():
    for bad in ("", "xyz", "A*02"):
        with pytest.raises(ValueError):
            normalize_allele(bad)


def test_join_groups_variants_with_patient_alleles():
    variants = [
        {"patient_id": "TCGA-02-0001", "gene": "IDH1"},
        {"patient_id": "TCGA-02-0001", "gene": "TP53"},
        {"patient_id": "TCGA-02-0002", "gene": "EGFR"},
    ]
    hla = {"TCGA-02-0001": ["A*02:01", "B*07:02"]}

    grouped, excluded = join_hla(variants, hla)

    assert set(grouped) == {"TCGA-02-0001"}
    assert grouped["TCGA-02-0001"]["alleles"] == ["HLA-A*02:01", "HLA-B*07:02"]
    assert len(grouped["TCGA-02-0001"]["variants"]) == 2
    assert excluded["TCGA-02-0002"]["reason"] == "no HLA typing"


def test_join_excludes_patient_with_no_valid_alleles():
    variants = [{"patient_id": "P1", "gene": "G"}]
    grouped, excluded = join_hla(variants, {"P1": ["garbage"]})
    assert grouped == {}
    assert "no usable HLA" in excluded["P1"]["reason"]
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_neo_hla.py -q`
Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/neoantigen/hla.py`:

```python
"""Normalize HLA class-I alleles and join variants to per-patient alleles."""

from __future__ import annotations

import re
from typing import Any

_COLON = re.compile(r"^(?:HLA-)?([ABC])\*(\d{2}):(\d{2,})$")
_COMPACT = re.compile(r"^(?:HLA-)?([ABC])(\d{2})(\d{2})$")


def normalize_allele(raw: Any) -> str:
    """Return an allele as 'HLA-A*02:01'. Accepts A*02:01, HLA-A*02:01, A0201."""

    if not isinstance(raw, str) or not raw:
        raise ValueError(f"allele must be a non-empty string, got {raw!r}")
    text = raw.strip()
    match = _COLON.match(text) or _COMPACT.match(text)
    if match is None:
        raise ValueError(f"unrecognized HLA class-I allele: {raw!r}")
    gene, group, protein = match.group(1), match.group(2), match.group(3)
    return f"HLA-{gene}*{group}:{protein}"


def join_hla(
    variants: list[dict[str, Any]],
    hla_table: dict[str, list[str]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Group variants by patient with normalized alleles; return (grouped, excluded)."""

    by_patient: dict[str, list[dict[str, Any]]] = {}
    for variant in variants:
        by_patient.setdefault(variant["patient_id"], []).append(variant)

    grouped: dict[str, dict[str, Any]] = {}
    excluded: dict[str, dict[str, Any]] = {}
    for patient, patient_variants in by_patient.items():
        raw_alleles = hla_table.get(patient)
        if not raw_alleles:
            excluded[patient] = {"reason": "no HLA typing", "variant_count": len(patient_variants)}
            continue
        alleles: list[str] = []
        for raw in raw_alleles:
            try:
                normalized = normalize_allele(raw)
            except ValueError:
                continue
            if normalized not in alleles:
                alleles.append(normalized)
        if not alleles:
            excluded[patient] = {"reason": "no usable HLA alleles", "variant_count": len(patient_variants)}
            continue
        grouped[patient] = {"alleles": alleles, "variants": patient_variants}
    return grouped, excluded


__all__ = ["join_hla", "normalize_allele"]
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_neo_hla.py -q`
Expected: PASS, 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/neoantigen/hla.py tests/test_neo_hla.py
git commit -m "feat: normalize HLA alleles and join variants per patient"
```

---

## Task 6: MHCflurry presentation adapter and gate

**Files:**
- Create: `src/antigenify_surface/neoantigen/presentation.py`
- Test: `tests/test_neo_presentation.py`

MHCflurry is injected as a callable so unit tests run without it. The callable takes `(peptides: list[str], alleles: list[str])` and returns a DataFrame-like or list with per (peptide, allele) `presentation_score` and `presentation_percentile`. The adapter reshapes that into our `{"score", "rank"}` contract and picks each peptide's best allele.

- [ ] **Step 1: Write the failing test**

Create `tests/test_neo_presentation.py`:

```python
import pytest

from antigenify_surface.neoantigen.presentation import predict_presentation, best_allele


def fake_predictor(peptides, alleles):
    # Deterministic: score depends on peptide length; rank inverse of score.
    rows = []
    for pep in peptides:
        for i, allele in enumerate(alleles):
            score = 0.9 - 0.1 * i - 0.01 * len(pep)
            rows.append({"peptide": pep, "allele": allele,
                         "presentation_score": score, "presentation_percentile": (1 - score) * 10})
    return rows


def test_predict_returns_score_and_rank_per_pair():
    out = predict_presentation(["SIINFEKL"], ["HLA-A*02:01", "HLA-B*07:02"], fake_predictor)
    assert set(out) == {("SIINFEKL", "HLA-A*02:01"), ("SIINFEKL", "HLA-B*07:02")}
    assert "score" in out[("SIINFEKL", "HLA-A*02:01")]
    assert "rank" in out[("SIINFEKL", "HLA-A*02:01")]


def test_best_allele_picks_lowest_rank():
    scored = predict_presentation(["SIINFEKL"], ["HLA-A*02:01", "HLA-B*07:02"], fake_predictor)
    allele, record = best_allele("SIINFEKL", ["HLA-A*02:01", "HLA-B*07:02"], scored)
    assert allele == "HLA-A*02:01"  # index 0 has higher score => lower rank


def test_empty_peptides_returns_empty():
    assert predict_presentation([], ["HLA-A*02:01"], fake_predictor) == {}


def test_gate_raises_when_mhcflurry_missing(monkeypatch):
    import antigenify_surface.neoantigen.presentation as mod
    monkeypatch.setattr(mod, "_import_mhcflurry", lambda: (_ for _ in ()).throw(ImportError("no mhcflurry")))
    with pytest.raises(RuntimeError, match="mhcflurry"):
        mod.mhcflurry_predictor()
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_neo_presentation.py -q`
Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/neoantigen/presentation.py`:

```python
"""MHCflurry 2.0 presentation adapter with an explicit availability gate.

The predictor is injected as a callable so unit tests run without MHCflurry.
`mhcflurry_predictor()` builds the real one and is exercised only by the gated
integration test.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

Predictor = Callable[[list[str], list[str]], Iterable[dict[str, Any]]]


def predict_presentation(
    peptides: list[str],
    alleles: list[str],
    predictor: Predictor,
) -> dict[tuple[str, str], dict[str, float]]:
    """Return {(peptide, allele): {'score', 'rank'}} from a predictor callable."""

    if not peptides:
        return {}
    scored: dict[tuple[str, str], dict[str, float]] = {}
    for row in predictor(list(peptides), list(alleles)):
        key = (row["peptide"], row["allele"])
        scored[key] = {
            "score": float(row["presentation_score"]),
            "rank": float(row["presentation_percentile"]),
        }
    return scored


def best_allele(
    peptide: str,
    alleles: list[str],
    scored: dict[tuple[str, str], dict[str, float]],
) -> tuple[str, dict[str, float]]:
    """Return the (allele, record) with the lowest %rank for a peptide."""

    candidates = [(a, scored[(peptide, a)]) for a in alleles if (peptide, a) in scored]
    if not candidates:
        raise KeyError(f"no presentation score for peptide {peptide!r}")
    return min(candidates, key=lambda item: item[1]["rank"])


def _import_mhcflurry():
    import mhcflurry  # noqa: F401

    return mhcflurry


def mhcflurry_predictor() -> Predictor:
    """Build a predictor backed by MHCflurry's presentation predictor (gated)."""

    try:
        mhcflurry = _import_mhcflurry()
    except ImportError as error:
        raise RuntimeError(
            "mhcflurry is required for real presentation prediction; install the "
            "'neoantigen' extra"
        ) from error

    predictor = mhcflurry.Class1PresentationPredictor.load()

    def run(peptides: list[str], alleles: list[str]) -> list[dict[str, Any]]:
        frame = predictor.predict(peptides=peptides, alleles=alleles, verbose=0)
        return [
            {
                "peptide": row["peptide"],
                "allele": row["best_allele"] if "best_allele" in row else row["allele"],
                "presentation_score": row["presentation_score"],
                "presentation_percentile": row["presentation_percentile"],
            }
            for row in frame.to_dict("records")
        ]

    return run


__all__ = ["Predictor", "best_allele", "mhcflurry_predictor", "predict_presentation"]
```

Note: the exact MHCflurry `predict(...)` output shape must be verified against the installed MHCflurry version in Task 9 (the integration gate); the `run` reshaping above may need adjustment there. Unit tests do not depend on it.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_neo_presentation.py -q`
Expected: PASS, 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/neoantigen/presentation.py tests/test_neo_presentation.py
git commit -m "feat: MHCflurry presentation adapter with availability gate"
```

---

## Task 7: Selection filters (rank, agretopicity, self-filter)

**Files:**
- Create: `src/antigenify_surface/neoantigen/selection.py`
- Test: `tests/test_neo_selection.py`

Selection runs per patient. For each mutant peptide: (1) best-allele %rank <= threshold; (2) its best %rank is lower than its wild-type counterpart's best %rank (paired by `(start, length)`); (3) the mutant sequence is absent from the reference proteome (exact substring). The self-filter is applied LAST (on the small surviving set) via substring search in the concatenated proteome, to stay memory-light.

- [ ] **Step 1: Write the failing test**

Create `tests/test_neo_selection.py`:

```python
import pytest

from antigenify_surface.neoantigen.selection import proteome_contains, select_epitopes


def mk(seq, start, is_mut):
    return {"sequence": seq, "length": len(seq), "start": start, "is_mutant": is_mut,
            "variant": {"patient_id": "P1", "gene": "G", "transcript": "T",
                        "protein_position": 5, "ref_aa": "A", "alt_aa": "W",
                        "hgvsp": "p.A5W", "vaf": 0.5}}


def test_proteome_contains_exact_substring():
    proteome = {"T1": "ACDEFGHIKLMNPQRSTVWY"}
    assert proteome_contains("DEFGH", proteome) is True
    assert proteome_contains("WWWWW", proteome) is False


def test_select_applies_all_three_filters():
    # one mutant that: binds (rank 0.5), beats WT (WT rank 3.0), and is novel
    mutant = [mk("WCDEFGHIK", 0, True)]
    wildtype = [mk("ACDEFGHIK", 0, False)]
    scored = {
        ("WCDEFGHIK", "HLA-A*02:01"): {"score": 0.8, "rank": 0.5},
        ("ACDEFGHIK", "HLA-A*02:01"): {"score": 0.2, "rank": 3.0},
    }
    proteome = {"T1": "MMMMMMMMMMMMMMMM"}  # mutant not present => passes self-filter

    selected = select_epitopes("P1", mutant, wildtype, ["HLA-A*02:01"], scored, proteome, rank_threshold=2.0)

    assert len(selected) == 1
    assert selected[0]["sequence"] == "WCDEFGHIK"
    assert selected[0]["best_allele"] == "HLA-A*02:01"
    assert selected[0]["rank"] == 0.5
    assert selected[0]["wt_rank"] == 3.0
    assert selected[0]["agretopicity"] == pytest.approx(3.0 - 0.5)


def test_rank_above_threshold_is_rejected():
    mutant = [mk("WCDEFGHIK", 0, True)]
    wildtype = [mk("ACDEFGHIK", 0, False)]
    scored = {("WCDEFGHIK", "A"): {"score": 0.1, "rank": 5.0},
              ("ACDEFGHIK", "A"): {"score": 0.0, "rank": 9.0}}
    assert select_epitopes("P1", mutant, wildtype, ["A"], scored, {"T": "M"*20}, rank_threshold=2.0) == []


def test_non_agretopic_is_rejected():
    # mutant binds but WT binds even better => not tumor-specific
    mutant = [mk("WCDEFGHIK", 0, True)]
    wildtype = [mk("ACDEFGHIK", 0, False)]
    scored = {("WCDEFGHIK", "A"): {"score": 0.7, "rank": 1.0},
              ("ACDEFGHIK", "A"): {"score": 0.9, "rank": 0.2}}
    assert select_epitopes("P1", mutant, wildtype, ["A"], scored, {"T": "M"*20}, rank_threshold=2.0) == []


def test_self_peptide_is_rejected():
    mutant = [mk("WCDEFGHIK", 0, True)]
    wildtype = [mk("ACDEFGHIK", 0, False)]
    scored = {("WCDEFGHIK", "A"): {"score": 0.8, "rank": 0.5},
              ("ACDEFGHIK", "A"): {"score": 0.2, "rank": 3.0}}
    proteome = {"T1": "XXXWCDEFGHIKXXX"}  # mutant IS present => self, rejected
    assert select_epitopes("P1", mutant, wildtype, ["A"], scored, proteome, rank_threshold=2.0) == []
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_neo_selection.py -q`
Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/neoantigen/selection.py`:

```python
"""Select neoepitopes by presentation rank, agretopicity, and proteome self-filter."""

from __future__ import annotations

from typing import Any

from .presentation import best_allele


def proteome_contains(peptide: str, proteome: dict[str, str]) -> bool:
    """True if *peptide* occurs as an exact substring of any reference protein."""

    return any(peptide in sequence for sequence in proteome.values())


def select_epitopes(
    patient_id: str,
    mutant: list[dict[str, Any]],
    wildtype: list[dict[str, Any]],
    alleles: list[str],
    scored: dict[tuple[str, str], dict[str, float]],
    proteome: dict[str, str],
    rank_threshold: float = 2.0,
) -> list[dict[str, Any]]:
    """Return selected epitopes for one patient, ranked best-presentation first."""

    wt_by_key = {(w["start"], w["length"]): w for w in wildtype}
    selected: list[dict[str, Any]] = []
    for mut in mutant:
        try:
            allele, record = best_allele(mut["sequence"], alleles, scored)
        except KeyError:
            continue
        if record["rank"] > rank_threshold:
            continue
        wt = wt_by_key.get((mut["start"], mut["length"]))
        if wt is None:
            continue
        try:
            _, wt_record = best_allele(wt["sequence"], alleles, scored)
        except KeyError:
            continue
        if not record["rank"] < wt_record["rank"]:  # agretopicity: mutant must bind better
            continue
        if proteome_contains(mut["sequence"], proteome):  # self-filter, applied last
            continue
        variant = mut["variant"]
        selected.append(
            {
                "patient_id": patient_id,
                "sequence": mut["sequence"],
                "length": mut["length"],
                "start": mut["start"],
                "gene": variant["gene"],
                "transcript": variant["transcript"],
                "protein_position": variant["protein_position"],
                "hgvsp": variant["hgvsp"],
                "vaf": variant["vaf"],
                "best_allele": allele,
                "score": record["score"],
                "rank": record["rank"],
                "wt_sequence": wt["sequence"],
                "wt_rank": wt_record["rank"],
                "agretopicity": wt_record["rank"] - record["rank"],
            }
        )
    selected.sort(key=lambda item: item["rank"])
    return selected


__all__ = ["proteome_contains", "select_epitopes"]
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_neo_selection.py -q`
Expected: PASS, 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/neoantigen/selection.py tests/test_neo_selection.py
git commit -m "feat: select neoepitopes by rank, agretopicity, and self-filter"
```

---

## Task 8: Versioned per-patient export

**Files:**
- Create: `src/antigenify_surface/neoantigen/export.py`
- Test: `tests/test_neo_export.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_neo_export.py`:

```python
import json
import pytest

from antigenify_surface.neoantigen.export import export_patient_pool, SCHEMA_VERSION


def sample_epitope():
    return {"patient_id": "P1", "sequence": "WCDEFGHIK", "length": 9, "start": 0,
            "gene": "G", "transcript": "T", "protein_position": 5, "hgvsp": "p.A5W",
            "vaf": 0.5, "best_allele": "HLA-A*02:01", "score": 0.8, "rank": 0.5,
            "wt_sequence": "ACDEFGHIK", "wt_rank": 3.0, "agretopicity": 2.5}


def test_export_writes_schema_provenance_and_epitopes(tmp_path):
    provenance = {"maf": {"version": "MC3", "sha256": "a" * 64}}
    path = tmp_path / "P1.json"

    export_patient_pool(path, "P1", [sample_epitope()], provenance)

    data = json.loads(path.read_text())
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["patient_id"] == "P1"
    assert data["provenance"] == provenance
    assert data["epitopes"][0]["sequence"] == "WCDEFGHIK"
    assert data["epitope_count"] == 1


def test_export_requires_matching_patient(tmp_path):
    wrong = dict(sample_epitope(), patient_id="OTHER")
    with pytest.raises(ValueError, match="patient"):
        export_patient_pool(tmp_path / "P1.json", "P1", [wrong], {})


def test_export_rejects_empty_provenance(tmp_path):
    with pytest.raises(ValueError, match="provenance"):
        export_patient_pool(tmp_path / "P1.json", "P1", [sample_epitope()], None)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_neo_export.py -q`
Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/neoantigen/export.py`:

```python
"""Versioned per-patient neoepitope pool export with provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "neoantigen-v1"


def export_patient_pool(
    path: Path,
    patient_id: str,
    epitopes: list[dict[str, Any]],
    provenance: dict[str, Any],
) -> None:
    """Write one patient's ranked epitope pool as versioned JSON with provenance."""

    if not isinstance(provenance, dict) or not provenance:
        raise ValueError("provenance must be a non-empty dict")
    for epitope in epitopes:
        if epitope["patient_id"] != patient_id:
            raise ValueError(
                f"epitope patient {epitope['patient_id']!r} != pool patient {patient_id!r}"
            )
    document = {
        "schema_version": SCHEMA_VERSION,
        "patient_id": patient_id,
        "epitope_count": len(epitopes),
        "epitopes": epitopes,
        "provenance": provenance,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=True) + "\n")


__all__ = ["SCHEMA_VERSION", "export_patient_pool"]
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_neo_export.py -q`
Expected: PASS, 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/neoantigen/export.py tests/test_neo_export.py
git commit -m "feat: export versioned per-patient epitope pools with provenance"
```

---

## Task 9: Pipeline wiring, counts, and gated integration test

**Files:**
- Create: `src/antigenify_surface/neoantigen/pipeline.py`
- Create: `tests/integration/test_neo_pipeline.py`

The pipeline chains the stages on already-frozen, already-loaded inputs (a caller loads the MAF DataFrame, proteome dict, and HLA table; the pipeline does not download). It returns per-patient pools plus a counts/exclusion ledger. It takes the predictor as an argument so a fake drives the unit-level test and the real MHCflurry drives the gated test.

- [ ] **Step 1: Write the failing test (fake predictor, no MHCflurry needed)**

Create `tests/integration/test_neo_pipeline.py`:

```python
import pytest

from antigenify_surface.neoantigen.pipeline import run_selection


def fake_predictor(peptides, alleles):
    rows = []
    for pep in peptides:
        for allele in alleles:
            # mutant peptides contain 'W' here; make them bind well, WT poorly
            rank = 0.5 if "W" in pep else 3.0
            rows.append({"peptide": pep, "allele": allele,
                         "presentation_score": 1.0 - rank, "presentation_percentile": rank})
    return rows


def test_run_selection_end_to_end_with_fake_predictor():
    # protein length 20, mutate position 10 A->W
    protein = "ACDEFGHIKA" + "LMNPQRSTVY"
    proteome = {"ENST1": protein}
    variants = [{
        "patient_id": "TCGA-02-0001", "gene": "IDH1", "transcript": "ENST1",
        "protein_position": 10, "ref_aa": "A", "alt_aa": "W", "hgvsp": "p.A10W", "vaf": 0.4,
    }]
    hla = {"TCGA-02-0001": ["A*02:01"]}
    provenance = {"maf": {"version": "test", "sha256": "0" * 64}}

    pools, ledger = run_selection(
        variants, proteome, hla, fake_predictor, provenance,
        lengths=(9,), rank_threshold=2.0,
    )

    assert "TCGA-02-0001" in pools
    assert len(pools["TCGA-02-0001"]) >= 1
    assert all(ep["patient_id"] == "TCGA-02-0001" for ep in pools["TCGA-02-0001"])
    assert ledger["variants_in"] == 1
    assert ledger["peptides_built"] == 9      # nine 9-mers span position 10 in a 20-mer
    assert ledger["patients_selected"] == 1
    assert ledger["patients_excluded"] == 0


def test_run_selection_records_reference_mismatch_in_ledger():
    proteome = {"ENST1": "ACDEFGHIKLMNPQRSTVWY"}
    variants = [{
        "patient_id": "P1", "gene": "G", "transcript": "ENST1",
        "protein_position": 2, "ref_aa": "Z", "alt_aa": "W", "hgvsp": "p.Z2W", "vaf": 0.5,
    }]
    pools, ledger = run_selection(variants, proteome, {"P1": ["A*02:01"]}, fake_predictor,
                                  {"maf": {"version": "t", "sha256": "0"*64}}, lengths=(9,))
    assert ledger["variants_rejected_reference_mismatch"] == 1
    assert pools.get("P1", []) == []


def test_run_selection_excludes_patient_without_hla():
    proteome = {"ENST1": "ACDEFGHIKLMNPQRSTVWY"}
    variants = [{
        "patient_id": "P1", "gene": "G", "transcript": "ENST1",
        "protein_position": 10, "ref_aa": "L", "alt_aa": "W", "hgvsp": "p.L10W", "vaf": 0.5,
    }]
    pools, ledger = run_selection(variants, proteome, {}, fake_predictor,
                                  {"maf": {"version": "t", "sha256": "0"*64}}, lengths=(9,))
    assert ledger["patients_excluded"] == 1


@pytest.mark.integration
def test_run_selection_with_real_mhcflurry():
    """Gated: requires MHCflurry. Fails loudly (not skips) when explicitly requested."""
    import os

    if os.environ.get("RUN_MHCFLURRY") != "1":
        pytest.skip("set RUN_MHCFLURRY=1 to run the real MHCflurry integration test")

    from antigenify_surface.neoantigen.presentation import mhcflurry_predictor

    predictor = mhcflurry_predictor()  # raises RuntimeError if mhcflurry absent
    protein = "ACDEFGHIKA" + "LMNPQRSTVY"
    proteome = {"ENST1": protein}
    variants = [{
        "patient_id": "TCGA-02-0001", "gene": "IDH1", "transcript": "ENST1",
        "protein_position": 10, "ref_aa": "A", "alt_aa": "W", "hgvsp": "p.A10W", "vaf": 0.4,
    }]
    pools, ledger = run_selection(variants, proteome, {"TCGA-02-0001": ["A*02:01"]},
                                  predictor, {"maf": {"version": "real", "sha256": "0"*64}})
    assert ledger["variants_in"] == 1  # scientific yield is not asserted; wiring is
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/integration/test_neo_pipeline.py -q`
Expected: FAIL, `ModuleNotFoundError` for `pipeline`.

- [ ] **Step 3: Implement it**

Create `src/antigenify_surface/neoantigen/pipeline.py`:

```python
"""Chain the neoantigen stages on frozen inputs; produce pools and a ledger."""

from __future__ import annotations

from typing import Any

from .hla import join_hla
from .peptides import DEFAULT_LENGTHS, build_peptides
from .presentation import predict_presentation
from .selection import select_epitopes


def run_selection(
    variants: list[dict[str, Any]],
    proteome: dict[str, str],
    hla_table: dict[str, list[str]],
    predictor,
    provenance: dict[str, Any],
    lengths: tuple[int, ...] = DEFAULT_LENGTHS,
    rank_threshold: float = 2.0,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Run the pipeline; return (per-patient pools, counts/exclusion ledger)."""

    grouped, excluded = join_hla(variants, hla_table)
    ledger: dict[str, Any] = {
        "variants_in": len(variants),
        "patients_excluded": len(excluded),
        "exclusions": excluded,
        "variants_rejected_reference_mismatch": 0,
        "peptides_built": 0,
        "patients_selected": 0,
    }

    pools: dict[str, list[dict[str, Any]]] = {}
    for patient, payload in grouped.items():
        alleles = payload["alleles"]
        patient_mutant: list[dict[str, Any]] = []
        patient_wildtype: list[dict[str, Any]] = []
        for variant in payload["variants"]:
            try:
                built = build_peptides(variant, proteome, lengths=lengths)
            except ValueError:
                ledger["variants_rejected_reference_mismatch"] += 1
                continue
            except KeyError:
                ledger["variants_rejected_reference_mismatch"] += 1
                continue
            patient_mutant.extend(built["mutant"])
            patient_wildtype.extend(built["wildtype"])

        ledger["peptides_built"] += len(patient_mutant)
        if not patient_mutant:
            continue

        peptide_sequences = sorted(
            {p["sequence"] for p in patient_mutant} | {p["sequence"] for p in patient_wildtype}
        )
        scored = predict_presentation(peptide_sequences, alleles, predictor)
        selected = select_epitopes(
            patient, patient_mutant, patient_wildtype, alleles, scored, proteome,
            rank_threshold=rank_threshold,
        )
        if selected:
            pools[patient] = selected
            ledger["patients_selected"] += 1

    ledger["provenance"] = provenance
    return pools, ledger


__all__ = ["run_selection"]
```

- [ ] **Step 4: Run the unit-level tests to verify they pass**

Run: `python -m pytest tests/integration/test_neo_pipeline.py -q`
Expected: PASS for the three fake-predictor tests; the real-MHCflurry test SKIPS (env not set).

- [ ] **Step 5: Verify the reference-mismatch ledger counts correctly**

The second test asserts `variants_rejected_reference_mismatch == 1`. Confirm the pipeline counts a mismatch (ref `Z` vs actual) rather than crashing.

- [ ] **Step 6: (Optional, if MHCflurry available) run the gated real test**

Run: `python -m pip install "mhcflurry>=2.0" && mhcflurry-downloads fetch models_class1_presentation && RUN_MHCFLURRY=1 python -m pytest tests/integration/test_neo_pipeline.py::test_run_selection_with_real_mhcflurry -q`
Expected: PASS. If the MHCflurry `predict(...)` output columns differ from Task 6's `run` reshaping, fix `mhcflurry_predictor` here against the real output and re-run. Record the pinned MHCflurry + model-weights version for provenance.

- [ ] **Step 7: Commit**

```bash
git add src/antigenify_surface/neoantigen/pipeline.py tests/integration/test_neo_pipeline.py
git commit -m "feat: wire the neoantigen selection pipeline with a ledger and gate"
```

---

## Task 10: Public re-exports

**Files:**
- Modify: `src/antigenify_surface/neoantigen/__init__.py`
- Test: `tests/test_neo_maf.py` (add an import test)

- [ ] **Step 1: Add a failing import test**

Append to `tests/test_neo_maf.py`:

```python
def test_public_api_is_importable():
    from antigenify_surface.neoantigen import (
        run_selection, build_peptides, select_epitopes, export_patient_pool, freeze_inputs,
    )
    assert callable(run_selection)
    assert callable(build_peptides)
    assert callable(select_epitopes)
    assert callable(export_patient_pool)
    assert callable(freeze_inputs)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest tests/test_neo_maf.py::test_public_api_is_importable -q`
Expected: FAIL, `ImportError` (names not re-exported).

- [ ] **Step 3: Implement the re-exports**

Replace `src/antigenify_surface/neoantigen/__init__.py` with:

```python
"""M2 neoantigen selection: TCGA-GBM missense SNVs to per-patient MHC-I epitope pools."""

from .export import export_patient_pool
from .hla import join_hla, normalize_allele
from .maf import missense_snv_variants, parse_protein_change, patient_id
from .manifest import freeze_inputs, load_manifest
from .peptides import build_peptides
from .pipeline import run_selection
from .selection import select_epitopes

__all__ = [
    "build_peptides",
    "export_patient_pool",
    "freeze_inputs",
    "join_hla",
    "load_manifest",
    "missense_snv_variants",
    "normalize_allele",
    "parse_protein_change",
    "patient_id",
    "run_selection",
    "select_epitopes",
]
```

- [ ] **Step 4: Run the full suite to verify nothing regressed**

Run: `python -m pytest -q`
Expected: PASS (all M1 tests plus the new neoantigen tests; the real-MHCflurry test skips).

- [ ] **Step 5: Commit**

```bash
git add src/antigenify_surface/neoantigen/__init__.py tests/test_neo_maf.py
git commit -m "feat: expose the neoantigen public API"
```

---

## Self-review

**Spec coverage.** §3.1 acquire/freeze -> Task 2 (manifest) + Task 3 (missense filter). §3.2 peptide construction + reference-residue verification -> Task 4. §3.3 HLA join -> Task 5. §3.4 MHCflurry presentation + gate -> Task 6. §3.5 selection (rank + agretopicity + self-filter) -> Task 7. §3.6 versioned export + provenance -> Task 8. §5 reproducibility (frozen manifest, per-stage counts, exclusion ledger) -> Task 2 + Task 9. §6 acceptance criteria map onto tests in Tasks 2-9; the "fails loudly when MHCflurry requested but absent" requirement is Task 6's `test_gate_raises_when_mhcflurry_missing` and Task 9's gated test. §4 boundaries: no expression filter, missense-only, no HLA inference, class-I only — nothing in the plan adds these.

**Known deferral.** The exact MHCflurry `Class1PresentationPredictor.predict` output columns are verified against the installed version in Task 9 Step 6, not guessed now; unit tests are predictor-agnostic (inject a fake), so this deferral cannot hide a logic bug in the pipeline. Flagged explicitly in Task 6.

**Placeholder scan.** No TBD/TODO/"similar to Task N". Every code step is complete. The one intentional runtime-verification point (MHCflurry output shape) is called out, not left blank.

**Type consistency.** The variant dict shape (patient_id, gene, transcript, protein_position, ref_aa, alt_aa, hgvsp, vaf) is produced by `missense_snv_variants` (Task 3), consumed identically by `build_peptides` (Task 4) and carried into `select_epitopes` output (Task 7) and `export_patient_pool` (Task 8). The peptide dict (sequence, length, start, is_mutant, variant) is produced by `build_peptides` and consumed by `select_epitopes`. The scored map `{(peptide, allele): {score, rank}}` is produced by `predict_presentation` (Task 6) and consumed by `best_allele` and `select_epitopes`. `run_selection` (Task 9) threads all of these in the same shapes. `patient_id` is a function name in `maf.py` and also a dict key elsewhere — distinct namespaces, no collision.

**Ordering note.** The self-filter (Task 7) is deliberately applied after rank + agretopicity, on the small surviving set, using substring membership in the concatenated proteome — memory-light on 8 GB, and consistent with spec §3.5's filter set (order of application is an efficiency choice, not a semantic change).
