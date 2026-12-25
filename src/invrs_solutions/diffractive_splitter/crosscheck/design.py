"""Read designs and reference efficiencies without JAX, invrs_gym or totypes."""

import base64
import dataclasses
import json
import pathlib
from typing import Any

import numpy as np

PIXEL_UM = 0.04
WAVELENGTH_UM = 0.6328
INDEX_AIR = 1.0
INDEX_SILICA = 1.46
GRID_SHAPE = (180, 180)
NUM_ORDERS = 7

# Every special value is stored by totypes as `[prefix, data]`.
_PREFIX_ARRAY = "\x93TYPES.ARRAY"
_PREFIX_CUSTOM = "\x93TOTYPES.REGISTERED_CUSTOM_TYPE."


@dataclasses.dataclass(frozen=True)
class Grating:
    """A pixelated layer between air (incidence side) and silica.

    Attributes:
        index: Refractive index of each 40 nm pixel. Axis 0 is x and axis 1 is y, as in
            the gym, where the first lattice vector is along x.
        thickness: Thickness of the layer in microns.
    """

    index: np.ndarray
    thickness: float

    def __post_init__(self) -> None:
        """Checks what the discretisation relies on."""
        if self.index.ndim != 2 or self.index.shape[0] != self.index.shape[1]:
            raise ValueError(f"The unit cell must be square, got {self.index.shape}")
        if self.index.shape[0] % 2:
            raise ValueError("The number of pixels per period must be even")
        if self.index.min() < INDEX_AIR or self.index.max() > INDEX_SILICA:
            raise ValueError("Indices must lie between those of air and silica")

    @property
    def period(self) -> float:
        """Return the period in microns."""
        return self.index.shape[0] * PIXEL_UM


def _decode(node: Any) -> Any:
    """Return `node` with the arrays and dataclasses of totypes restored."""
    if isinstance(node, dict):
        return {key: _decode(value) for key, value in node.items()}
    if isinstance(node, list):
        if len(node) == 2 and isinstance(node[0], str):
            prefix, data = node
            if prefix == _PREFIX_ARRAY:
                raw = base64.b64decode(data["bytes"])
                return np.frombuffer(raw, data["dtype"]).reshape(data["shape"])
            if prefix.startswith(_PREFIX_CUSTOM):
                return _decode(data)
        return [_decode(value) for value in node]
    return node


def load_design(path: pathlib.Path) -> Grating:
    """Load a design written by `core.save_params`; its density must be binary.

    The cap (silica on silica) and the spacer (air on air) have no optical effect, so
    their thicknesses are ignored.
    """
    params = _decode(json.loads(path.read_text()))
    density = np.asarray(params["density"]["array"], dtype=float)
    if density.shape != GRID_SHAPE:
        raise ValueError(f"{path}: density has shape {density.shape}")
    if not np.all((density == 0) | (density == 1)):
        raise ValueError(f"{path}: density is not binary; binarise the design first")
    thickness = float(params["thickness_grating"]["array"])
    return Grating(np.where(density == 1, INDEX_SILICA, INDEX_AIR), thickness)


def load_reference(path: pathlib.Path) -> np.ndarray:
    """Load reference efficiencies, with x orders on axis 0 and y orders on axis 1.

    The file holds either the array, or a dictionary with it as `order_efficiencies`,
    such as the `metrics.json` of `report.py`. Larger arrays are cropped about order 0.
    """
    data = json.loads(path.read_text())
    array = np.asarray(data["order_efficiencies"] if isinstance(data, dict) else data)
    size = array.shape[0] if array.ndim == 2 else 0
    if array.shape != (size, size) or size < NUM_ORDERS or size % 2 == 0:
        raise ValueError(f"{path}: expected an odd square array, got {array.shape}")
    margin = (size - NUM_ORDERS) // 2
    return array[margin : size - margin, margin : size - margin].astype(float)
