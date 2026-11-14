from __future__ import annotations

import json
from pathlib import Path

import pytest

from antigenify_surface.nanoparticle.config import (
    NanoparticleConfig,
    SubunitSpec,
    load_config,
)

SHIPPED_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "nanoparticle.json"


def test_load_config_rejects_unknown_keys_naming_them(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"linker_length": 12, "bogus": 1, "extra": 2}))
    with pytest.raises(ValueError, match="unknown config keys.*bogus, extra"):
        load_config(path)


def test_a_looser_subunit_threshold_than_scaffold_is_refused():
    with pytest.raises(ValueError, match="subunit_scrmsd_threshold must be <="):
        NanoparticleConfig(
            scaffold_scrmsd_threshold=2.0, subunit_scrmsd_threshold=2.5
        )


def test_a_fusion_terminus_outside_n_or_c_is_refused(tmp_path):
    with pytest.raises(ValueError, match="fusion_terminus must be one of"):
        SubunitSpec(
            structure_path=tmp_path / "s.pdb",
            interface_residues=(0,),
            operators=(),
            fusion_terminus="X",
        )


def test_the_shipped_config_round_trips_into_the_documented_defaults():
    assert load_config(SHIPPED_CONFIG) == NanoparticleConfig()


@pytest.mark.parametrize(
    "field", ["scaffold_scrmsd_threshold", "subunit_scrmsd_threshold", "clash_distance"]
)
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_non_finite_float_field_is_refused(field, bad):
    with pytest.raises(ValueError, match="must be finite"):
        NanoparticleConfig(**{field: bad})


def test_a_nan_literal_in_a_config_file_is_refused(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"scaffold_scrmsd_threshold": NaN}')
    with pytest.raises(ValueError, match="must be finite"):
        load_config(path)
