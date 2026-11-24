"""Guard: pilot exclusions map to cardinal-rule-forbidden classes and stay excluded.

Milestone-2 triage (reports/corpus-candidates/exclusion-triage.md) concluded that every one of the
16 pilot exclusions fails for a reason whose only "fix" is a forbidden operation (chemistry
reconciliation, source-hydrogen stripping, mesh repair, or heterogen parameterization). This test
pins that conclusion against the frozen pilot record: no excluded structure may be silently
retained, and the eligible set must stay exactly {1CRN_A, 1UBQ_A}. GPU-free, provider-free.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "reports" / "corpus-pilot"

# Each forbidden-ops class, keyed by a substring that appears verbatim in the exclusion `reason`.
FORBIDDEN_CLASS_BY_REASON = {
    "added or ambiguously renamed a heavy atom": "chemistry reconciliation",
    "dropped": "source-atom (hydrogen) stripping",            # "... dropped N input protein atoms"
    "mesh contains a degenerate triangle": "mesh repair",
    "unsupported HETATM": "heterogen parameterization fallback",
}
EXPECTED_ELIGIBLE = {"1CRN_A", "1UBQ_A"}


def _classify(reason: str) -> str | None:
    for needle, klass in FORBIDDEN_CLASS_BY_REASON.items():
        if needle in reason:
            return klass
    return None


def _load(name):
    return json.loads((PILOT / name).read_text())


def test_every_exclusion_maps_to_a_forbidden_class():
    rows = _load("exclusions.json")
    assert rows, "pilot exclusions.json is empty"
    unclassified = [r["structure_id"] for r in rows if _classify(r.get("reason") or "") is None]
    # A new exclusion reason with no forbidden-class mapping must be triaged, not ignored.
    assert not unclassified, f"exclusions with no forbidden-class mapping (triage them): {unclassified}"


def test_forbidden_class_structures_stay_excluded():
    elig = _load("eligibility.json")
    status = {r["structure_id"]: r["status"] for r in elig}
    for r in _load("exclusions.json"):
        sid = r["structure_id"]
        if _classify(r.get("reason") or ""):
            assert status.get(sid) == "excluded", (
                f"{sid} fails for a forbidden-ops reason but is not excluded in eligibility.json "
                f"(status={status.get(sid)!r}) — a forbidden retention would have slipped in"
            )


def test_eligible_set_did_not_grow_by_a_forbidden_retention():
    elig = _load("eligibility.json")
    eligible = {r["structure_id"] for r in elig if r["status"] == "eligible"}
    assert eligible == EXPECTED_ELIGIBLE, (
        f"pilot eligible set changed to {sorted(eligible)}; a forbidden retention or silent "
        f"re-preparation would explain this — re-triage before accepting"
    )
