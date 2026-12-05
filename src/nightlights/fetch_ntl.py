"""Per-tile VIIRS nighttime-light stats (no account needed).

.venv/bin/python -m src.nightlights.fetch_ntl --subset smoke
Writes data/<ISO3>/features/nightlights.csv:
  tile_id, ntl_mean, ntl_max, ntl_std, ntl_sum, ntl_log_mean (=log1p(ntl_mean)), source, year

Source: annual VIIRS VNL v2.1 "average" composite, 15 arc-sec (~460 m), as re-published
as a global Cloud-Optimized GeoTIFF on Zenodo (OpenGeoHub / T. Hengl, record 17294744,
CC-BY). For 2012-2024 the values are the original EOG VNL v2.1 radiance x10 (int16);
2000-2011 in that record are extrapolated and NOT used here (year must be >= 2012).
Only the country bbox window is read over HTTP (/vsicurl, ~1-2 s, a few MB) -- nothing
is stored except the output CSV.

Decoding: radiance [nW/cm2/sr] = value / 10. Very bright pixels (gas flares in the Niger
Delta) overflowed the int16 x10 encoding and wrapped to negative numbers; those are
unwrapped by +65536. -32768 is nodata.

Tile box: the zoom-14 Bing quadkey bounds when tile_id is a valid 14-digit quadkey,
otherwise +-1.12 km around (lat, lon). Pixels whose centre falls in the box are used
(~5x5 pixels per tile).
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds

from src.baseline.io import load_tiles, setup

ZENODO = ("https://zenodo.org/records/17294744/files/"
          "nightlights.average_viirs.v21_m_500m_s_{y}0101_{y}1231_go_epsg4326_v20250904.tif")
SOURCE = "VIIRS VNL v2.1 annual average (EOG), COG mirror zenodo.org/records/17294744"
NODATA = -32768


def quadkey_bounds(qk: str):
    """(lon_min, lat_min, lon_max, lat_max) of a Bing quadkey tile."""
    x = y = 0
    z = len(qk)
    for i, ch in enumerate(qk):
        mask = 1 << (z - 1 - i)
        d = int(ch)
        if d & 1:
            x |= mask
        if d & 2:
            y |= mask
    n = 2 ** z

    def lat(yy):
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * yy / n))))
    return x / n * 360 - 180, lat(y + 1), (x + 1) / n * 360 - 180, lat(y)


def tile_box(tid: str, lat: float, lon: float, half_km: float = 1.12):
    if len(tid) == 14 and set(tid) <= set("0123"):
        b = quadkey_bounds(tid)
        # sanity: quadkey must contain the stated centre, else fall back
        if b[0] - 0.01 <= lon <= b[2] + 0.01 and b[1] - 0.01 <= lat <= b[3] + 0.01:
            return b, True
    dlat = half_km / 111.32
    dlon = dlat / math.cos(math.radians(lat))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat), False


def load_raster(year: int, bbox):
    if year < 2012:
        raise SystemExit(f"year {year}: no observed VIIRS annual composite before 2012")
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3"):
        with rasterio.open("/vsicurl/" + ZENODO.format(y=year)) as s:
            w = from_bounds(*bbox, s.transform).round_offsets().round_lengths()
            a = s.read(1, window=w).astype(np.float64)
            t = s.window_transform(w)
    nod = a == NODATA
    a[(a < 0) & ~nod] += 65536  # unwrap int16 overflow (gas flares)
    a /= 10.0
    a[nod] = np.nan
    return a, t


def tile_stats(a, t, box):
    lon0, lat0, lon1, lat1 = box
    # pixel-centre coordinates -> index ranges
    c0 = math.ceil((lon0 - t.c) / t.a - 0.5); c1 = math.floor((lon1 - t.c) / t.a - 0.5)
    r0 = math.ceil((lat1 - t.f) / t.e - 0.5); r1 = math.floor((lat0 - t.f) / t.e - 0.5)
    if c1 < c0:  # box narrower than a pixel: take the nearest one
        c0 = c1 = int((0.5 * (lon0 + lon1) - t.c) / t.a)
    if r1 < r0:
        r0 = r1 = int((0.5 * (lat0 + lat1) - t.f) / t.e)
    if r0 < 0 or c0 < 0 or r1 >= a.shape[0] or c1 >= a.shape[1]:
        return None
    v = a[r0:r1 + 1, c0:c1 + 1].ravel()
    v = v[~np.isnan(v)]
    if v.size == 0:
        return None
    m = float(v.mean())
    return {"ntl_mean": m, "ntl_max": float(v.max()), "ntl_std": float(v.std()),
            "ntl_sum": float(v.sum()), "ntl_log_mean": float(np.log1p(m)), "n_px": int(v.size)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--root", default=None, help="test override: alternative repo root")
    a = ap.parse_args()
    cfg, p, _ = setup(a.root)
    year = int(cfg["imagery"]["year"])
    tiles = load_tiles(p, a.subset, require_imagery=False)  # NTL needs no imagery; train.py filters
    bbox = cfg["country"].get("bbox") or [tiles.lon.min() - .1, tiles.lat.min() - .1,
                                          tiles.lon.max() + .1, tiles.lat.max() + .1]
    arr, tr = load_raster(year, bbox)
    print(f"read {arr.shape} window for bbox {bbox}, year {year}")
    rows, n_qk = [], 0
    for tid, lat, lon in tiles[["tile_id", "lat", "lon"]].itertuples(index=False):
        box, is_qk = tile_box(tid, lat, lon)
        n_qk += is_qk
        s = tile_stats(arr, tr, box)
        if s is not None:
            rows.append({"tile_id": tid, **s})
    df = pd.DataFrame(rows)
    npx = df.pop("n_px")
    df["source"], df["year"] = SOURCE, year
    out = p["nightlights"]
    if out.exists():  # merge with rows from an earlier (e.g. smoke) run
        prev = pd.read_csv(out, dtype={"tile_id": str})
        df = pd.concat([prev, df]).drop_duplicates("tile_id", keep="last")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} rows ({len(tiles) - len(rows)} tiles without data; "
          f"{n_qk} quadkey boxes; px/tile median {int(npx.median())}); "
          f"ntl_mean>0 for {(df.ntl_mean > 0).mean():.0%}")


if __name__ == "__main__":
    main()
