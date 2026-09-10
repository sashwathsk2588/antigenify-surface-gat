"""Report the provider atom records behind each chemistry rejection."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def main(report: Path) -> int:
    records = json.loads(report.read_text())
    reasons: Counter[str] = Counter()
    for record in records:
        status = record.get("provider_status") or {}
        if status.get("graph_eligible"):
            continue
        if status.get("stage") != "chemistry":
            continue
        message = str(record.get("reason", ""))
        reasons[message] += 1
        print(f"{record.get('accession')}_{record.get('chain')}: {message}")
    print("\n--- counts ---")
    for message, count in reasons.most_common():
        print(f"{count:3d}  {message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
