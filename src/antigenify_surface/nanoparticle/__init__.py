"""M4 self-assembling nanoparticle scaffolding.

Takes M3a's accepted polyepitope scaffold designs and produces fusion constructs
on a characterized self-assembling subunit, with structural quality control.

The particle check is geometric: it tests clash and accessibility. It does not
model assembly thermodynamics and cannot show that a construct self-assembles.
Nothing here is evidence of expression, cleavage, presentation or immunogenicity.
"""

from .assembly import expand_particle
from .config import NanoparticleConfig, SubunitSpec, load_config
from .driver import run_nanoparticle_driver
from .graft import graft_construct
from .subunit import LoadedSubunit, load_subunit

__all__ = [
    "LoadedSubunit",
    "NanoparticleConfig",
    "SubunitSpec",
    "expand_particle",
    "graft_construct",
    "load_config",
    "load_subunit",
    "run_nanoparticle_driver",
]
