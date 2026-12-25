"""Makes the package importable and turns on double precision."""

import pathlib
import sys

import jax

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "src"))
jax.config.update("jax_enable_x64", True)
