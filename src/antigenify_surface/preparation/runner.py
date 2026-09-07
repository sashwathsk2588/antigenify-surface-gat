"""Safe subprocess execution for external scientific providers."""

from __future__ import annotations

import subprocess
from pathlib import Path


def run_checked(argv: list[str], cwd: Path, timeout: int = 300) -> str:
    """Run *argv* without a shell and return stdout only on success."""

    result = subprocess.run(
        argv,
        cwd=cwd,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"provider exit={result.returncode}: {result.stderr[-2000:]}"
        )
    return result.stdout
