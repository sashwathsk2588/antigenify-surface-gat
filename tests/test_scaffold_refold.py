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
    with pytest.raises(RuntimeError, match="scaffold"):
        esmfold_folder()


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
