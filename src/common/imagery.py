"""Shared imagery conventions. Owned by the main agent."""
import numpy as np

BANDS = ["B02", "B03", "B04", "B08", "B11"]  # blue, green, red, NIR, SWIR1
IDX = {b: i for i, b in enumerate(BANDS)}
NODATA = 0  # pixels with no clear observation are stored as 0 in every band


def to_rgb_uint8(arr: np.ndarray, max_reflectance: float = 0.3) -> np.ndarray:
    """(5,H,W) uint16 reflectance*1e4 -> (H,W,3) uint8 true colour, linear 0..0.3 stretch."""
    rgb = arr[[IDX["B04"], IDX["B03"], IDX["B02"]]].astype(np.float32) / 1e4
    rgb = np.clip(rgb / max_reflectance, 0, 1)
    return (rgb.transpose(1, 2, 0) * 255).round().astype(np.uint8)


def valid_mask(arr: np.ndarray) -> np.ndarray:
    return (arr != NODATA).all(axis=0)
