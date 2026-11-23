from pathlib import Path
import antigenify_surface

PKG = Path(antigenify_surface.__file__).parent

# Cardinal rule: a non-manifold MSMS mesh is excluded, never repaired. These modules
# form the strict descriptor/preparation path and must not reference mesh repair.
STRICT_PATH_MODULES = [
    "descriptors/bundle.py",
    "descriptors/mesh.py",
    "preparation/raw.py",
]

def test_strict_path_does_not_reference_regularize_mesh():
    offenders = [
        rel for rel in STRICT_PATH_MODULES
        if "regularize_mesh" in (PKG / rel).read_text(encoding="utf-8")
    ]
    assert offenders == [], f"mesh repair re-coupled onto the strict path: {offenders}"

def test_regularize_module_is_retained_for_non_strict_use():
    # The guard is about the strict path, not deletion of the helper.
    source = (PKG / "descriptors" / "regularize.py").read_text(encoding="utf-8")
    assert "def regularize_mesh" in source
