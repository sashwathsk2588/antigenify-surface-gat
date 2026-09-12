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


def file_record(path):
    """Hash finalized bytes at a durable absolute path."""
    import hashlib
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def run_recorded(argv, cwd, timeout, outputs=(), allowed_exits=(0,)):
    """Run once, rejecting pre-existing outputs and preserving even failure logs."""
    import json
    import time
    cwd = Path(cwd).resolve()
    if not 0 < timeout <= 60:
        raise ValueError('provider timeout must be positive and at most 60 seconds')
    outputs = [Path(p) if Path(p).is_absolute() else cwd / p for p in outputs]
    if any(p.exists() for p in outputs):
        raise ValueError('provider output already exists; use a fresh attempt')
    records_path = cwd / 'commands.json'
    records = json.loads(records_path.read_text()) if records_path.exists() else []
    stem = f'command-{len(records):03d}'
    record = dict(argv=list(map(str, argv)), cwd=str(cwd), timeout_seconds=timeout,
                  executable=file_record(argv[0]), returncode=None, timed_out=False)
    started = time.monotonic()
    error = None
    stdout = stderr = ''
    try:
        result = subprocess.run(argv, cwd=cwd, text=True, capture_output=True, timeout=timeout, check=False)
        stdout, stderr = result.stdout, result.stderr
        record['returncode'] = result.returncode
    except subprocess.TimeoutExpired as exc:
        stdout, stderr = exc.stdout or '', exc.stderr or ''
        record['timed_out'] = True
        error = RuntimeError(f'provider timed out after {timeout}s: {argv[0]}')
    except OSError as exc:
        error = exc
    record['elapsed_seconds'] = time.monotonic() - started
    for name, data in [('stdout', stdout), ('stderr', stderr)]:
        path = cwd / f'{stem}.{name}'
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
        record[name] = file_record(path)
    record['outputs'] = [file_record(p) for p in outputs if p.is_file()]
    records.append(record)
    records_path.write_text(json.dumps(records, indent=2, allow_nan=False))
    if error:
        raise error
    if result.returncode not in allowed_exits:
        raise RuntimeError(f'provider exit={result.returncode}: {stderr[-2000:]}')
    if any(not p.is_file() or not p.stat().st_size for p in outputs):
        raise RuntimeError('provider output missing or empty')
    return result
