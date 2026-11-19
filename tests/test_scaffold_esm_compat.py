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

# A class that defines __eq__ in its body gets `__hash__ = None` in its class dict,
# so it is unhashable and IS rejected as a field default -- it needs the relaxation,
# and the relaxation applies to it without raising. Staged to pin that the hash guard
# in `apply` does not skip it along with the shapes that are already hashable.
EQ_IN_BODY = """
from dataclasses import dataclass

@dataclass
class Compared:
    key: int = 0

    def __eq__(self, other):
        return isinstance(other, Compared)

@dataclass
class Holder:
    compared: Compared = Compared()
"""


def _stage(tmp_path, monkeypatch, source, name):
    (tmp_path / f"{name}.py").write_text(textwrap.dedent(source))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    return name


def _stage_package(tmp_path, monkeypatch, name):
    """Stage `<name>/deep/{trunk,mod}.py` with the flaw in a SIBLING submodule.

    fair-esm's real shape: the target `esm.esmfold.v1.esmfold` imports the flawed
    `esm.esmfold.v1.trunk`, so the rejected default is declared in neither the target
    module nor its parent. A flat stand-in cannot express that, because there
    `root == module` and module-scoped and package-scoped relaxation agree.
    """

    package = tmp_path / name / "deep"
    package.mkdir(parents=True)
    (tmp_path / name / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "trunk.py").write_text(textwrap.dedent(FLAWED))
    (package / "mod.py").write_text(f"from {name}.deep.trunk import OuterConfig\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    for suffix in ("", ".deep", ".deep.trunk", ".deep.mod"):
        monkeypatch.delitem(sys.modules, name + suffix, raising=False)
    return f"{name}.deep.mod"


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


def test_the_repair_reaches_a_flaw_in_a_sibling_submodule_of_the_target(
    tmp_path, monkeypatch
):
    # The only test here where the target is not top-level, so the only one that can
    # tell root-PACKAGE scoping from target-MODULE scoping. Narrowing the scope to the
    # module itself leaves fair-esm's actual shape unrepaired while every flat
    # stand-in above keeps passing.
    target = _stage_package(tmp_path, monkeypatch, "standin_root")

    assert ensure_esmfold_importable(target) is True

    outer = sys.modules[target].OuterConfig
    assert dataclasses.fields(outer)[0].default.depth == 8


def test_a_dataclass_with_its_own_hash_inside_the_package_is_not_relaxed(
    tmp_path, monkeypatch
):
    # Same shape as the out-of-package test above, but INSIDE the target's root
    # package, so scoping alone does not save it: forcing unsafe_hash=True on a class
    # that defines __hash__ raises TypeError, which neither call site catches, so it
    # would escape past refold.py's sys.path cleanup and leave the vendored root
    # shadowing top-level `data`, `model`, `config`, `analysis` and `experiments`.
    source = (
        FLAWED
        + """
@dataclass
class Keyed:
    key: int = 0

    def __hash__(self):
        return 7
"""
    )
    name = _stage(tmp_path, monkeypatch, source, "flawed_own_hash")

    assert ensure_esmfold_importable(name) is True

    assert hash(sys.modules[name].Keyed()) == 7


def test_an_eq_false_dataclass_inside_the_package_keeps_identity_hashing(
    tmp_path, monkeypatch
):
    # eq=False leaves object.__hash__ in place; unsafe_hash=True would replace it
    # with a field-based hash, silently changing how such a class behaves in a dict
    # or set for the rest of the process.
    source = (
        FLAWED
        + """
@dataclass(eq=False)
class Loose:
    key: int = 0
"""
    )
    name = _stage(tmp_path, monkeypatch, source, "flawed_eq_false")

    assert ensure_esmfold_importable(name) is True

    loose = sys.modules[name].Loose()
    assert hash(loose) == object.__hash__(loose)


def test_a_dataclass_defining_eq_inside_the_package_is_still_repaired(
    tmp_path, monkeypatch
):
    # The shape the hash guard must NOT skip. `__hash__` is present in the class dict
    # but it is None (Python sets that when a body defines __eq__), so the class is
    # unhashable, is rejected as a field default, and needs the relaxation -- and the
    # relaxation applies to it without raising TypeError.
    name = _stage(tmp_path, monkeypatch, EQ_IN_BODY, "flawed_eq_in_body")

    assert ensure_esmfold_importable(name) is True

    module = sys.modules[name]
    assert dataclasses.fields(module.Holder)[0].default == module.Compared()
