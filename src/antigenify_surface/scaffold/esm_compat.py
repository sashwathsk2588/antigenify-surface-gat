"""Make fair-esm's ESMFold module importable under newer Pythons.

Boundary: this module only re-runs one import with `dataclasses.dataclass` briefly
wrapped. It does not load weights, fold anything, or edit any installed or vendored
file. fair-esm 2.0.0 declares a non-frozen dataclass instance as another dataclass's
field default; Python 3.11+ rejects that (the instance is unhashable) with a
`ValueError` at import time. Neither upgrading fair-esm nor lowering Python is
available (see docs/evidence/2026-11-18-a40/verify-env.log), so the import is retried
with the decorator's `unsafe_hash` defaulted on, which gives the default instance a
`__hash__` and lets the same shared default through, as older Pythons did.

Verified only against a synthetic stand-in of that shape (tests/test_scaffold_esm_compat.py),
not against fair-esm itself.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import sys
from collections.abc import Iterator
from typing import Any

ESMFOLD_MODULE = "esm.esmfold.v1.esmfold"
# The exact phrase Python's dataclasses uses for this rejection; any other ValueError
# is a different problem and must surface untouched.
_FLAW_MARKER = "mutable default"


@contextlib.contextmanager
def _hashable_dataclasses(root_package: str) -> Iterator[None]:
    """Default `unsafe_hash=True` for dataclasses defined in `root_package` only.

    Dataclasses first imported in the same window from other packages (torch,
    openfold, ...) get the untouched decorator: forcing `unsafe_hash` on them could
    raise TypeError (a class defining its own `__hash__`) or change `eq=False`
    hashing, and neither call site catches that. The window is one import, and the
    original decorator is restored on every exit path.
    """

    original = dataclasses.dataclass

    def dataclass(cls: Any = None, /, **kwargs: Any) -> Any:
        def apply(target: Any) -> Any:
            options = dict(kwargs)
            if target.__module__.partition(".")[0] == root_package:
                options.setdefault("unsafe_hash", True)
            return original(target, **options)

        # `@dataclass(...)` call form: the class does not exist yet, so the
        # package test must wait until the returned decorator receives it.
        return apply if cls is None else apply(cls)

    dataclasses.dataclass = dataclass  # type: ignore[assignment]
    try:
        yield
    finally:
        dataclasses.dataclass = original  # type: ignore[assignment]


def ensure_esmfold_importable(module: str = ESMFOLD_MODULE) -> bool:
    """Import `module`, repairing the unhashable-default rejection if it occurs.

    Idempotent: once the module is in `sys.modules` (or imports cleanly) nothing is
    patched. Returns True only when the repair was needed and applied. An absent
    module (`ImportError`) is left for `esm.pretrained.esmfold_v1()` to report, since
    its caller already words that failure; any `ValueError` other than the flaw, and
    any failure of the retry, propagates unchanged.

    Call it right before `esmfold_v1()`, after `vendored.ensure_importable()` (ESMFold
    imports `openfold`, which only the vendored snapshot carries).
    """

    try:
        importlib.import_module(module)
        return False
    except ImportError:
        return False
    except ValueError as error:
        if _FLAW_MARKER not in str(error):
            raise
    # Python removed the half-imported module on failure, so this is a fresh attempt.
    sys.modules.pop(module, None)
    with _hashable_dataclasses(module.partition(".")[0]):
        importlib.import_module(module)
    return True


__all__ = ["ESMFOLD_MODULE", "ensure_esmfold_importable"]
