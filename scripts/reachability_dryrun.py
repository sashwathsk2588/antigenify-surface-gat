"""Milestone-1 reachability dry run: is >=10 eligible connected groups reachable?

Sequence-only, GPU-free. Clusters a candidate pool with MMseqs2 and counts eligible
connected groups using the SAME logic the frozen release uses
(`antigenify_surface.data.splits.cluster_alignments` / `connected_groups`) at the
SAME thresholds (identity .30, query+target coverage .80 -- see ELIGIBILITY, identical
to scripts/audit_corpus_sequences.py). It invents no thresholds and lowers no gate.

The reported count is an UPPER BOUND on eligible groups: it is sequence-only, so it
precedes the strict MSMS/APBS/chemistry preparation whose historical survival is ~11%.
A pool clears the gate for planning only with comfortable margin above 10.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # scripts in this repo run with src on the path
    sys.path.insert(0, str(ROOT / "src"))

from antigenify_surface.data.corpus import parse_alignment  # noqa: E402
from antigenify_surface.data.splits import cluster_alignments, connected_groups  # noqa: E402

# The eligibility thresholds, byte-identical to audit_corpus_sequences.py's criteria.
ELIGIBILITY = {"identity": 0.30, "qcov": 0.80, "tcov": 0.80}
REQUIRED_GROUPS = 10
FORMAT_FIELDS = "query,target,fident,qcov,tcov,nident,alnlen,qlen,tlen,evalue,qstart,qend,tstart,tend"


def build_rows(candidates):
    """Candidate dicts -> grouping rows.

    Same-antigen chains share `canonical_protein_id` (so they never split); the initial
    `sequence_cluster` is unique per structure, so only canonical identity and qualifying
    alignments drive grouping.
    """
    rows = []
    for c in candidates:
        sid = c["structure_id"]
        canon = c.get("canonical_protein_id")
        if not isinstance(canon, str) or not canon:
            raise ValueError(f"{sid} has no canonical_protein_id")
        rows.append({"structure_id": sid, "canonical_protein_id": canon, "sequence_cluster": "init:" + sid})
    return rows


def count_connected_groups(rows, hits):
    """Eligible connected groups after unioning same-antigen chains and qualifying hits.

    Pure (no mmseqs, no GPU): delegates to the repo's own eligibility logic, so the
    count is the real one the finalizer would see from these alignments.
    """
    clustered = cluster_alignments(rows, hits)
    return connected_groups(clustered)


def run_mmseqs(mmseqs, fasta, report, threads=1, timeout=600):
    """All-vs-all alignment of the candidate FASTA, mirroring the audit's alignment
    parameters. Prefilter is looser than ELIGIBILITY so no boundary hit is lost; the
    exact .30/.80/.80 gate is applied in Python by cluster_alignments."""
    report.mkdir(parents=True, exist_ok=True)
    out = (report / "candidate-alignments.tsv").resolve()
    tmp = (report / "mmseqs-tmp").resolve()
    argv = [mmseqs, "easy-search", str(Path(fasta).resolve()), str(Path(fasta).resolve()), str(out), str(tmp),
            "--search-type", "1", "--alignment-mode", "3", "-a", "1",
            "--cov-mode", "0", "--seq-id-mode", "0",
            "--min-seq-id", "0.25", "-c", "0.75", "--max-seqs", "4000",
            "--threads", str(threads), "--format-output", FORMAT_FIELDS]
    version = subprocess.run([mmseqs, "version"], capture_output=True, text=True, timeout=60, check=True)
    result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    (report / "mmseqs.stdout.txt").write_text(result.stdout)
    (report / "mmseqs.stderr.txt").write_text(result.stderr)
    if result.returncode != 0:
        raise SystemExit(f"mmseqs failed ({result.returncode}); see {report/'mmseqs.stderr.txt'}")
    hits = [parse_alignment(line) for line in out.read_text().splitlines() if line.strip()]
    record = {"argv": argv, "version": version.stdout.strip(), "returncode": result.returncode,
              "raw_hit_count": len(hits), "prefilter": {"min_seq_id": 0.25, "c": 0.75, "cov_mode": 0}}
    return hits, record


def _antigens(group_ids, canon_by_id):
    return sorted({canon_by_id[i] for i in group_ids})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ledger", type=Path, default=ROOT / "reports/corpus-candidates/acquisition.json",
                   help="acquisition.json with candidates[].structure_id + canonical_protein_id")
    p.add_argument("--fasta", type=Path, default=ROOT / "reports/corpus-candidates/candidates.fasta")
    p.add_argument("--mmseqs", required=True, help="path to the mmseqs executable")
    p.add_argument("--report", type=Path, default=ROOT / "reports/corpus-candidates")
    a = p.parse_args(argv)

    ledger = json.loads(a.ledger.read_text())
    candidates = ledger["candidates"]
    rows = build_rows(candidates)
    canon_by_id = {r["structure_id"]: r["canonical_protein_id"] for r in rows}
    antigen_count = len(set(canon_by_id.values()))

    hits, mmseqs_record = run_mmseqs(a.mmseqs, a.fasta, a.report)
    # Keep only hits whose endpoints are in the pool (defensive; headers already match).
    ids = set(canon_by_id)
    hits = [h for h in hits if h["query"] in ids and h["target"] in ids]

    groups = count_connected_groups(rows, hits)
    group_summ = sorted(({"size": len(g), "antigens": _antigens(g, canon_by_id)} for g in groups),
                        key=lambda d: (-d["size"], d["antigens"]))
    n_groups = len(groups)

    result = {
        "candidate_count": len(rows),
        "antigen_count": antigen_count,
        "connected_group_count": n_groups,
        "required_groups": REQUIRED_GROUPS,
        "reachable": n_groups >= REQUIRED_GROUPS,
        "eligibility": ELIGIBILITY,
        "upper_bound_note": ("Sequence-only UPPER BOUND on eligible groups: precedes strict "
                             "MSMS/APBS/chemistry preparation (historical survival ~11%). Clearing "
                             "the gate for planning requires comfortable margin above "
                             f"{REQUIRED_GROUPS}, not merely meeting it."),
        "mmseqs": mmseqs_record,
        "qualifying_hit_count": sum(1 for h in hits
                                    if h["fident"] >= ELIGIBILITY["identity"]
                                    and h["qcov"] >= ELIGIBILITY["qcov"]
                                    and h["tcov"] >= ELIGIBILITY["tcov"]),
        "groups": group_summ,
    }
    (a.report / "reachability.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in
                      ("candidate_count", "antigen_count", "connected_group_count",
                       "required_groups", "reachable", "qualifying_hit_count")}))
    return result


if __name__ == "__main__":
    main()
