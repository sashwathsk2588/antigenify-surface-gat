from pathlib import Path
import antigenify_surface

PKG = Path(antigenify_surface.__file__).parent

def test_nanoparticle_does_not_import_geometry_from_scaffold():
    offenders = [
        p.name for p in (PKG / "nanoparticle").glob("*.py")
        if "scaffold.geometry" in p.read_text(encoding="utf-8")
    ]
    assert offenders == [], f"M4 must import geometry from antigenify_surface.geometry, not scaffold: {offenders}"

def test_old_scaffold_geometry_module_is_gone():
    assert not (PKG / "scaffold" / "geometry.py").exists()
