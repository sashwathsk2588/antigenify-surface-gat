"""GPU-free tests of the dataclass import repair, against a synthetic stand-in.

Real fair-esm is not installed here, so these prove the repair MECHANISM on a module
shaped like fair-esm's flaw (a non-frozen dataclass instance used as another
dataclass's field default). They say nothing about fair-esm's actual values.
"""

from __future__ import annotations

import dataclasses
import sys
import textwrap

import pytest

from antigenify_surface.scaffold.esm_compat import ensure_esmfold_importable

FLAWED = """
from dataclasses import dataclass

@dataclass
class InnerConfig:
    depth: int = 8
    width: float = 0.5

@dataclass
class OuterConfig:
    inner: InnerConfig = InnerConfig()
    name: str = "outer"
"""

SOUND = """
from dataclasses import dataclass, field

@dataclass
class InnerConfig:
    depth: int = 8

@dataclass
class OuterConfig:
    inner: InnerConfig = field(default_factory=InnerConfig)
"""


def _stage(tmp_path, monkeypatch, source, name):
    (tmp_path / f"{name}.py").write_text(textwrap.dedent(source))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    return name


def test_the_synthetic_module_really_fails_to_import_unrepaired(tmp_path, monkeypatch):
    # Guards the tests below: if this stops raising, they would pass vacuously.
    name = _stage(tmp_path, monkeypatch, FLAWED, "flawed_unrepaired")
    with pytest.raises(ValueError, match="mutable default"):
        __import__(name)


def test_repair_makes_the_flawed_module_importable_with_the_stand_ins_values(
    tmp_path, monkeypatch
):
    name = _stage(tmp_path, monkeypatch, FLAWED, "flawed_repaired")

    assert ensure_esmfold_importable(name) is True

    module = sys.modules[name]
    inner = dataclasses.fields(module.OuterConfig)[0].default
    assert (inner.depth, inner.width) == (8, 0.5)
    built = module.OuterConfig()
    assert (built.inner.depth, built.inner.width, built.name) == (8, 0.5, "outer")


def test_repair_restores_dataclasses_afterwards(tmp_path, monkeypatch):
    name = _stage(tmp_path, monkeypatch, FLAWED, "flawed_restore")
    original = dataclasses.dataclass

    ensure_esmfold_importable(name)

    assert dataclasses.dataclass is original


def test_repair_restores_dataclasses_even_when_the_import_still_fails(
    tmp_path, monkeypatch
):
    name = _stage(tmp_path, monkeypatch, FLAWED + "\nraise ValueError('other')\n", "bad")
    original = dataclasses.dataclass

    with pytest.raises(ValueError, match="other"):
        ensure_esmfold_importable(name)

    assert dataclasses.dataclass is original


def test_calling_twice_is_a_no_op(tmp_path, monkeypatch):
    name = _stage(tmp_path, monkeypatch, FLAWED, "flawed_twice")

    assert ensure_esmfold_importable(name) is True
    first = sys.modules[name]
    assert ensure_esmfold_importable(name) is False
    assert sys.modules[name] is first


def test_a_module_without_the_flaw_is_left_untouched(tmp_path, monkeypatch):
    name = _stage(tmp_path, monkeypatch, SOUND, "sound")
    original = dataclasses.dataclass

    assert ensure_esmfold_importable(name) is False

    assert dataclasses.dataclass is original
    assert sys.modules[name].OuterConfig().inner.depth == 8


def test_a_missing_module_is_left_for_the_loader_to_report(monkeypatch):
    # The ImportError belongs to esmfold_v1(), which already words it for the user.
    monkeypatch.delitem(sys.modules, "no_such_esm_stand_in", raising=False)
    assert ensure_esmfold_importable("no_such_esm_stand_in") is False


def test_a_dataclass_with_its_own_hash_defined_outside_the_package_still_decorates(
    tmp_path, monkeypatch
):
    # First imported inside the retry window (the flawed class fails before this
    # import on the first attempt). Wrapping it with unsafe_hash=True would raise
    # TypeError; only the target's own root package may get the relaxed default.
    (tmp_path / "other_hashed.py").write_text(
        textwrap.dedent(
            """
            from dataclasses import dataclass

            @dataclass
            class Keyed:
                key: int = 0

                def __hash__(self) -> int:
                    return 7
            """
        )
    )
    monkeypatch.delitem(sys.modules, "other_hashed", raising=False)
    name = _stage(tmp_path, monkeypatch, FLAWED + "\nimport other_hashed\n", "flawed_scoped")

    assert ensure_esmfold_importable(name) is True

    assert hash(sys.modules["other_hashed"].Keyed()) == 7
