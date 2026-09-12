import hashlib
import json
import torch
from pathlib import Path
from antigenify_surface.fixtures import toy_graph
from antigenify_surface.grasp_core import GAT_model
from antigenify_surface.audit import retention


def test_core_retains_source_and_backpropagates():
    model = GAT_model(input_dim=75, output_dim=5, group_layers=12)
    pred, recon, emb = model(toy_graph())
    assert (pred.shape, recon.shape, emb.shape) == ((8, 5), (8, 75), (8, 64))
    (pred.square().mean() + recon.square().mean()).backward()
    assert all(p.grad is not None for p in model.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    report = retention(
        Path("third_party/grasp/model.py").read_text(),
        Path("src/antigenify_surface/grasp_core.py").read_text(),
    )
    assert report["ratio"] >= 0.8


def test_grasp_reference_subset_is_pinned_and_byte_identical():
    vendored = Path("third_party/grasp")
    expected_hashes = {
        "model.py": "e0e53a974311ad6ccf8c33275c43d4c1baa5d06df285a7f51e1fe1e6848d6cbc",
        "featurize_protein.py": "6c8d97ad1b242b7ae21e95983ea07e9b5b25579738141366661e937fc04b3d4f",
        "GASP_dataset.py": "5469f80b7385b58c533d41dd7ce97801962ce10d37e6ac7c4370503d68dcd2e2",
        "LICENSE": "82ad0f5183b9689385fbb7dfdbbcec11f0dc5ba85bc59c79e28f16da83e6f8af",
    }

    provenance = json.loads((vendored / "provenance.json").read_text())
    assert provenance["upstream_url"] == "https://github.com/tiwarylab/GrASP.git"
    assert provenance["upstream_commit"] == "0a0125147aa8b5e8501155b7be57dcd2e887ae6e"
    assert provenance["adaptation"] == {
        "reference": "model.py",
        "adapted": "../../src/antigenify_surface/grasp_core.py",
        "changes": [
            "Added source attribution comments.",
            "Exposed final 64-dimensional messages as the third forward return value.",
        ],
        "audit": "../../reports/grasp-reuse.json",
        "diff": "../../reports/grasp-core.diff",
    }

    for filename, expected_hash in expected_hashes.items():
        vendored_bytes = (vendored / filename).read_bytes()
        assert hashlib.sha256(vendored_bytes).hexdigest() == expected_hash
        assert provenance["copied_files"][filename]["sha256"] == expected_hash
        assert provenance["copied_files"][filename]["bytes"] == len(vendored_bytes)
