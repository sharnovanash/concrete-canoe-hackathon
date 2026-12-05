"""Bing quadkey tile math and nearest-tile lookup."""
from __future__ import annotations

import math

import numpy as np

MAX_LAT = 85.05112878


def latlon_to_quadkey(lat: float, lon: float, zoom: int = 14) -> str:
    """WGS84 point -> Bing quadkey string at `zoom`."""
    lat = min(max(lat, -MAX_LAT), MAX_LAT)
    n = 1 << zoom
    x = int((lon + 180.0) / 360.0 * n)
    s = math.sin(math.radians(lat))
    y = int((0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n)
    x, y = min(max(x, 0), n - 1), min(max(y, 0), n - 1)
    digits = []
    for i in range(zoom, 0, -1):
        mask = 1 << (i - 1)
        d = (1 if x & mask else 0) + (2 if y & mask else 0)
        digits.append(str(d))
    return "".join(digits)


def quadkey_to_xyz(qk: str) -> tuple[int, int, int]:
    qk = str(qk).strip()
    x = y = 0
    z = len(qk)
    for i, ch in enumerate(qk):
        if ch not in "0123":
            raise ValueError(f"invalid quadkey {qk!r}")
        mask = 1 << (z - 1 - i)
        d = int(ch)
        if d & 1:
            x |= mask
        if d & 2:
            y |= mask
    return x, y, z


def _y_to_lat(y: float, z: int) -> float:
    return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / (1 << z)))))


def quadkey_bounds(qk: str) -> tuple[float, float, float, float]:
    """Quadkey -> (south, west, north, east) in degrees."""
    x, y, z = quadkey_to_xyz(qk)
    n = 1 << z
    return (_y_to_lat(y + 1, z), x / n * 360.0 - 180.0,
            _y_to_lat(y, z), (x + 1) / n * 360.0 - 180.0)


def quadkey_center(qk: str) -> tuple[float, float]:
    """Centre of the tile in Mercator space, returned as (lat, lon)."""
    x, y, z = quadkey_to_xyz(qk)
    n = 1 << z
    return _y_to_lat(y + 0.5, z), (x + 0.5) / n * 360.0 - 180.0


def tiles_geojson(tile_ids, props: list[dict] | None = None) -> dict:
    """One FeatureCollection with every tile drawn as its quadkey square."""
    feats = []
    for i, qk in enumerate(tile_ids):
        s, w, n, e = quadkey_bounds(qk)
        p = {"i": i, "tile_id": str(qk)}
        if props is not None:
            p.update(props[i])
        feats.append({"type": "Feature", "properties": p,
                      "geometry": {"type": "Polygon",
                                   "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}})
    return {"type": "FeatureCollection", "features": feats}


def nearest_tile(lats, lons, lat: float, lon: float) -> tuple[int, float]:
    """Index of the tile centre nearest to (lat, lon) and its distance in km
    (equirectangular approximation, fine at tile scale)."""
    lats = np.asarray(lats, float)
    lons = np.asarray(lons, float)
    dy = (lats - lat) * 111.32
    dx = (lons - lon) * 111.32 * np.cos(np.radians(lat))
    d = np.hypot(dx, dy)
    i = int(np.nanargmin(d))
    return i, float(d[i])
