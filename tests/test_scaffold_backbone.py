import pytest

from antigenify_surface.scaffold.backbone import generate_backbones
from antigenify_surface.scaffold.fakes import fake_backbone_generator, fake_backbone_pdb


def test_generates_the_requested_number_of_backbones():
    backbones = generate_backbones(120, 3, 123, fake_backbone_generator)

    assert len(backbones) == 3
    assert {b["backbone_id"] for b in backbones} == {
        "fake_bb_123_0", "fake_bb_123_1", "fake_bb_123_2"
    }
    assert all(b["pdb_text"].startswith("ATOM") for b in backbones)


def test_passes_length_samples_and_seed_to_the_generator():
    seen = {}

    def recording_generator(length, samples, seed):
        seen.update(length=length, samples=samples, seed=seed)
        return fake_backbone_generator(length, samples, seed)

    generate_backbones(137, 2, 99, recording_generator)

    assert seen == {"length": 137, "samples": 2, "seed": 99}


def test_rejects_a_backbone_of_the_wrong_length():
    def wrong_length_generator(length, samples, seed):
        return [{"backbone_id": "bad", "pdb_text": fake_backbone_pdb(length - 1)}]

    with pytest.raises(ValueError, match="residues, expected"):
        generate_backbones(120, 1, 1, wrong_length_generator)


def test_rejects_the_wrong_number_of_backbones():
    def stingy_generator(length, samples, seed):
        return fake_backbone_generator(length, samples - 1, seed)

    with pytest.raises(ValueError, match="returned 1 backbones, expected 2"):
        generate_backbones(120, 2, 1, stingy_generator)


def test_rejects_a_backbone_row_without_pdb_text():
    def keyless_generator(length, samples, seed):
        return [{"backbone_id": "bb0"}]

    with pytest.raises(ValueError, match="missing the 'pdb_text' key"):
        generate_backbones(120, 1, 1, keyless_generator)


def test_fills_in_a_backbone_id_when_the_generator_omits_one():
    def anonymous_generator(length, samples, seed):
        return [{"pdb_text": fake_backbone_pdb(length)} for _ in range(samples)]

    backbones = generate_backbones(120, 2, 5, anonymous_generator)

    assert [b["backbone_id"] for b in backbones] == ["backbone_0", "backbone_1"]


def test_framediff_generator_names_the_missing_weights_file(tmp_path):
    from antigenify_surface.scaffold.backbone import framediff_generator

    missing = tmp_path / "absent_weights.pth"
    with pytest.raises(RuntimeError, match="absent_weights.pth"):
        framediff_generator(weights_path=missing)


def test_framediff_generator_cleans_sys_path_when_the_import_fails():
    import sys

    from antigenify_surface.scaffold.backbone import framediff_generator

    before = list(sys.path)
    try:
        framediff_generator()
    except RuntimeError:
        # A failed build (vendored stack absent) must leave sys.path as it was.
        assert sys.path == before
        return
    # On a full GPU environment the build succeeds and legitimately keeps the
    # vendored root on the path for call-time imports; nothing to assert here.
    pytest.skip("vendored FrameDiff stack importable; failure-cleanup path not exercised")


def test_framediff_generator_repairs_the_esmfold_import_before_building_the_sampler(
    tmp_path, monkeypatch
):
    # Call site 2 of 2. The vendored Sampler.__init__ calls esm.pretrained.esmfold_v1()
    # itself and vendor/ cannot be edited, so the repair must precede Sampler(...).
    # The order is three-way, as at call site 1 (tests/test_scaffold_refold.py): the
    # repair has to sit after ensure_importable too, because the import it retries
    # pulls in `openfold`, which only the vendored snapshot carries. Hoisting it above
    # ensure_importable fails SILENTLY -- the repair hits ImportError and returns False
    # -- so the position is asserted, not just the pair.
    import sys
    import types

    from antigenify_surface.scaffold import backbone

    root = tmp_path / "se3_diffusion"
    (root / "config").mkdir(parents=True)
    (root / "config" / "base.yaml").write_text("inference: {diffusion: {}}\n")
    (root / "config" / "inference.yaml").write_text("defaults: [base]\n")
    weights = tmp_path / "weights.pth"
    weights.write_text("")
    order = []

    class FakeSampler:
        def __init__(self, conf):
            order.append("sampler")

    experiments = types.ModuleType("experiments")
    module = types.ModuleType("experiments.inference_se3_diffusion")
    module.Sampler = FakeSampler
    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None
    monkeypatch.setitem(sys.modules, "experiments", experiments)
    monkeypatch.setitem(sys.modules, "experiments.inference_se3_diffusion", module)
    monkeypatch.setitem(sys.modules, "torch", torch)
    def recording_ensure_importable():
        # Still a stand-in -- the real one requires the actual snapshot, not this
        # tmp_path one -- but it now reports when it ran instead of vanishing.
        order.append("ensure_importable")
        return root

    monkeypatch.setattr(backbone, "ensure_importable", recording_ensure_importable)
    monkeypatch.setattr(backbone, "PROTEINMPNN_ROOT", tmp_path / "pmpnn")
    monkeypatch.setattr(
        backbone, "ensure_esmfold_importable", lambda: order.append("repair")
    )

    backbone.framediff_generator(weights_path=weights)(8, 0, 1)

    assert order == ["ensure_importable", "repair", "sampler"]
