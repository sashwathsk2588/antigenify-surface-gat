import sys

import pytest

from antigenify_surface.scaffold.fakes import fake_backbone_pdb, fake_folder, noisy_folder
from antigenify_surface.scaffold.geometry import ca_coordinates
from antigenify_surface.scaffold.refold import mean_plddt, refold


def test_refolding_onto_the_same_geometry_scores_near_zero():
    backbone_ca = ca_coordinates(fake_backbone_pdb(60))

    scored = refold("G" * 60, backbone_ca, fake_folder)

    assert scored["scrmsd"] == pytest.approx(0.0, abs=1e-6)
    assert scored["plddt"] == 85.0
    assert scored["refolded_pdb"].startswith("ATOM")


def test_a_displaced_refold_scores_above_zero():
    backbone_ca = ca_coordinates(fake_backbone_pdb(60))

    scored = refold("G" * 60, backbone_ca, noisy_folder(3.0))

    assert scored["scrmsd"] > 2.0


def test_a_refold_of_the_wrong_length_is_rejected():
    backbone_ca = ca_coordinates(fake_backbone_pdb(60))

    def short_folder(sequence):
        return {"pdb_text": fake_backbone_pdb(59)}

    with pytest.raises(ValueError, match="refolded 59 residues"):
        refold("G" * 60, backbone_ca, short_folder)


def test_a_folder_without_plddt_is_tolerated():
    backbone_ca = ca_coordinates(fake_backbone_pdb(10))

    def plain_folder(sequence):
        return {"pdb_text": fake_backbone_pdb(10)}

    assert refold("G" * 10, backbone_ca, plain_folder)["plddt"] is None


def test_mean_plddt_averages_the_ca_b_factor_column():
    pdb = (
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N\n"
        "ATOM      2  CA  ALA A   1       0.000   0.000   0.000  1.00 80.00           C\n"
        "ATOM      3  CA  GLY A   2       0.000   0.000   0.000  1.00 90.00           C\n"
    )
    assert mean_plddt(pdb) == pytest.approx(85.0)


def test_mean_plddt_rejects_a_pdb_with_no_ca_atoms():
    with pytest.raises(ValueError, match="no CA atoms"):
        mean_plddt("END\n")


def test_mean_plddt_rejects_a_truncated_record():
    # 60 chars: past ca_coordinates' 54-char guard but short of the B-factor field.
    with pytest.raises(ValueError, match="too short"):
        mean_plddt("ATOM      2  CA  ALA A   1       0.000   0.000   0.000  1.00\n")


def test_refold_rejects_a_folder_without_pdb_text():
    backbone_ca = ca_coordinates(fake_backbone_pdb(3))
    with pytest.raises(ValueError, match="no 'pdb_text'"):
        refold("GGG", backbone_ca, lambda sequence: {"plddt": 50.0})


def test_refold_rejects_non_finite_coordinates():
    # ESMFold can emit NaN coordinates for a hard sequence; left unguarded they
    # reach aligned_rmsd's SVD as a cryptic LinAlgError.
    backbone_ca = ca_coordinates(fake_backbone_pdb(3))

    def nan_folder(sequence):
        lines = []
        for index in range(3):
            x = "nan" if index == 0 else f"{float(index):.3f}"
            lines.append(
                f"ATOM  {index + 1:>5}  CA  ALA A{index + 1:>4}    "
                f"{x:>8}{0.0:8.3f}{0.0:8.3f}  1.00 85.00           C"
            )
        return {"pdb_text": "\n".join(lines) + "\n"}

    with pytest.raises(ValueError, match="non-finite"):
        refold("GGG", backbone_ca, nan_folder)


def test_esmfold_folder_explains_how_to_install_the_extra(monkeypatch):
    import builtins

    from antigenify_surface.scaffold.refold import esmfold_folder

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "esm":
            raise ImportError("no module named esm")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(RuntimeError, match="scaffold") as excinfo:
        esmfold_folder()
    # The operator runs on a Runpod pod, not an HPC cluster; same wording as the
    # preflight 'scaffold' extra remediation.
    assert "Runpod" in str(excinfo.value)
    assert "HPC" not in str(excinfo.value)


def test_mean_plddt_rejects_a_non_finite_b_factor():
    # ESMFold pLDDT is bounded 0-100, but a garbage B-factor must not flow through
    # as a non-finite plddt that the export would serialise as an invalid-JSON token.
    line = "ATOM      2  CA  ALA A   1       0.000   0.000   0.000  1.00   nan           C\n"
    with pytest.raises(ValueError, match="finite"):
        mean_plddt(line)


def test_refold_converts_a_non_value_error_from_the_folder():
    # A real folder can raise a CUDA OOM (RuntimeError); refold must re-raise it as
    # ValueError so the pipeline's per-design handler catches it rather than letting
    # it abort the whole patient's batch.
    backbone_ca = ca_coordinates(fake_backbone_pdb(10))

    def oom_folder(sequence):
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(ValueError, match="RuntimeError"):
        refold("G" * 10, backbone_ca, oom_folder)


# --- esmfold_folder must put the vendored `openfold` on sys.path itself ----------
#
# fair-esm's ESMFold imports `openfold` at module scope, and `openfold` exists only
# inside the vendored snapshot. A refold-only (`step="designs"`) process never builds
# the backbone generator, so esmfold_folder has to make it importable on its own.


def _fake_esm_and_torch(monkeypatch, on_load):
    """Install GPU-free stand-ins for esm and torch; `on_load` runs in esmfold_v1."""

    import types

    class FakeModel:
        def eval(self):
            return self

        def to(self, device):
            return self

    def esmfold_v1():
        on_load()
        return FakeModel()

    esm = types.ModuleType("esm")
    esm.pretrained = types.SimpleNamespace(esmfold_v1=esmfold_v1)
    torch = types.ModuleType("torch")
    torch.hub = types.SimpleNamespace(set_dir=lambda path: None)
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.no_grad = lambda: None
    monkeypatch.setitem(sys.modules, "esm", esm)
    monkeypatch.setitem(sys.modules, "torch", torch)


def _stage_snapshot(tmp_path, monkeypatch, with_openfold=True):
    from antigenify_surface.scaffold import vendored

    root = tmp_path / "se3_diffusion"
    root.mkdir()
    if with_openfold:
        (root / "openfold").mkdir()
        (root / "openfold" / "__init__.py").write_text("")
    monkeypatch.setattr(vendored, "SE3_ROOT", root)
    # Restore sys.path and the module cache whatever the code under test does.
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "openfold", raising=False)
    return root


def test_esmfold_folder_makes_the_vendored_openfold_importable_before_loading(
    tmp_path, monkeypatch
):
    from antigenify_surface.scaffold.refold import esmfold_folder

    root = _stage_snapshot(tmp_path, monkeypatch)
    seen = {}

    def on_load():
        # What fair-esm's ESMFold does at module scope. Fails with
        # ModuleNotFoundError unless the snapshot is already on sys.path.
        import openfold

        seen["file"] = openfold.__file__

    _fake_esm_and_torch(monkeypatch, on_load)

    folder = esmfold_folder()

    assert callable(folder)
    assert seen["file"].startswith(str(root))


def test_esmfold_folder_reports_a_missing_snapshot_clearly_and_leaves_sys_path(
    tmp_path, monkeypatch
):
    from antigenify_surface.scaffold import vendored
    from antigenify_surface.scaffold.refold import esmfold_folder

    monkeypatch.setattr(vendored, "SE3_ROOT", tmp_path / "absent")
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = list(sys.path)
    loaded = []
    _fake_esm_and_torch(monkeypatch, lambda: loaded.append(True))

    with pytest.raises(RuntimeError, match="vendored tool path not found"):
        esmfold_folder()

    assert loaded == []
    assert sys.path == before


def test_esmfold_folder_does_not_touch_sys_path_when_fair_esm_is_missing(
    tmp_path, monkeypatch
):
    import builtins

    from antigenify_surface.scaffold.refold import esmfold_folder

    root = _stage_snapshot(tmp_path, monkeypatch)
    before = list(sys.path)
    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "esm":
            raise ImportError("no module named esm")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(RuntimeError, match="scaffold"):
        esmfold_folder()

    assert str(root) not in sys.path
    assert sys.path == before


def test_esmfold_folder_removes_the_snapshot_from_sys_path_when_the_load_fails(
    tmp_path, monkeypatch
):
    from antigenify_surface.scaffold.refold import esmfold_folder

    root = _stage_snapshot(tmp_path, monkeypatch, with_openfold=False)
    before = list(sys.path)

    def on_load():
        import openfold  # noqa: F401  (absent from this snapshot)

    _fake_esm_and_torch(monkeypatch, on_load)

    with pytest.raises(RuntimeError, match="ESMFold could not be loaded"):
        esmfold_folder()

    assert str(root) not in sys.path
    assert sys.path == before


def test_esmfold_folder_handles_a_malformed_dataclass_load_failure_like_a_missing_module(
    tmp_path, monkeypatch
):
    # The failure observed on the A40: importing fair-esm's ESMFold raises a
    # ValueError (a dataclass with a mutable default), not an ImportError.
    from antigenify_surface.scaffold.refold import esmfold_folder

    root = _stage_snapshot(tmp_path, monkeypatch)
    before = list(sys.path)

    def on_load():
        raise ValueError(
            "mutable default <class 'StructureModuleConfig'> for field "
            "structure_module is not allowed: use default_factory"
        )

    _fake_esm_and_torch(monkeypatch, on_load)

    with pytest.raises(RuntimeError, match="ESMFold could not be loaded") as info:
        esmfold_folder()

    assert "use default_factory" in str(info.value)
    assert isinstance(info.value.__cause__, ValueError)
    assert str(root) not in sys.path
    assert sys.path == before


def test_esmfold_folder_keeps_a_snapshot_path_an_earlier_caller_added(
    tmp_path, monkeypatch
):
    from antigenify_surface.scaffold.refold import esmfold_folder

    root = _stage_snapshot(tmp_path, monkeypatch)
    sys.path.insert(0, str(root))

    def on_load():
        raise ValueError("malformed dataclass")

    _fake_esm_and_torch(monkeypatch, on_load)

    with pytest.raises(RuntimeError, match="ESMFold could not be loaded"):
        esmfold_folder()

    assert str(root) in sys.path


def test_esmfold_folder_does_not_convert_unexpected_exception_types(
    tmp_path, monkeypatch
):
    # Pins the narrow catch: only ImportError and ValueError are converted. Widening
    # it to Exception would turn this KeyError into a RuntimeError. The snapshot path
    # is deliberately not asserted here; leaving it in place for a type outside the
    # catch is an accepted consequence of keeping the catch narrow.
    from antigenify_surface.scaffold.refold import esmfold_folder

    _stage_snapshot(tmp_path, monkeypatch)

    def on_load():
        raise KeyError("unexpected")

    _fake_esm_and_torch(monkeypatch, on_load)

    with pytest.raises(KeyError):
        esmfold_folder()


def test_esmfold_folder_repairs_the_esmfold_import_before_loading(tmp_path, monkeypatch):
    # Call site 1 of 2 (the other is the backbone generator). All three positions are
    # load-bearing, and the repair must sit BETWEEN the other two:
    #   - before the load, or esmfold_v1() imports the module unrepaired;
    #   - after ensure_importable, because the repair imports the ESMFold module
    #     itself, and that imports `openfold`, which only the snapshot carries.
    # Hoisting it above ensure_importable fails SILENTLY rather than loudly: the
    # repair hits ImportError, reports "nothing to repair" by returning False, and the
    # original ValueError then surfaces from the load. Hence the order, not the pair.
    from antigenify_surface.scaffold import esm_compat, vendored
    from antigenify_surface.scaffold.refold import esmfold_folder

    _stage_snapshot(tmp_path, monkeypatch)
    order = []
    ensure_importable = vendored.ensure_importable

    def recording_ensure_importable():
        order.append("ensure_importable")
        return ensure_importable()

    monkeypatch.setattr(vendored, "ensure_importable", recording_ensure_importable)
    monkeypatch.setattr(
        esm_compat, "ensure_esmfold_importable", lambda: order.append("repair")
    )
    _fake_esm_and_torch(monkeypatch, lambda: order.append("load"))

    esmfold_folder()

    assert order == ["ensure_importable", "repair", "load"]
