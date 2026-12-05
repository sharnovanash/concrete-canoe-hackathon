"""Pure helpers for the backup demo (no streamlit import, so they are easy to test)."""
import math

import numpy as np


def quadkey_to_tile(qk: str):
    """Bing quadkey -> (x, y, zoom)."""
    qk = str(qk)
    x = y = 0
    z = len(qk)
    for i, ch in enumerate(qk):
        mask = 1 << (z - 1 - i)
        d = int(ch)
        if d & 1:
            x |= mask
        if d & 2:
            y |= mask
    return x, y, z


def _tile_lat(y: float, z: int) -> float:
    n = math.pi * (1 - 2 * y / (1 << z))
    return math.degrees(math.atan(math.sinh(n)))


def quadkey_bounds(qk: str):
    """Return (south, west, north, east) in degrees for a quadkey."""
    x, y, z = quadkey_to_tile(qk)
    n = 1 << z
    west = x / n * 360.0 - 180.0
    east = (x + 1) / n * 360.0 - 180.0
    north = _tile_lat(y, z)
    south = _tile_lat(y + 1, z)
    return south, west, north, east


def bottom_k_recall(y_true, y_pred, k: float) -> float:
    """|bottom-k% of truth  ∩  bottom-k% of prediction| / |bottom-k% of truth|."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    m = max(1, int(round(k * n)))
    true_set = set(np.argsort(y_true, kind="stable")[:m])
    pred_set = set(np.argsort(y_pred, kind="stable")[:m])
    return len(true_set & pred_set) / m
