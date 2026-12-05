"""Stratified tile sample -> data/<ISO3>/tiles.csv (schema: docs/interfaces.md).

- RWI quantile bins (cfg sampling.strata) over all country tiles; equal count per bin.
- Smoke subset (cfg sampling.n_smoke) = equal count per bin, drawn from the full sample.
- Folds via src.common.cv.assign_folds on the full sample.
The HDX per-country CSVs carry no quadkey column, so the zoom-14 Bing quadkey is derived
from the (tile-centre) lat/lon when missing.

Usage: .venv/bin/python -m src.data.sample_tiles
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.config import load_config, paths, set_seed
from src.common.cv import assign_folds

ZOOM = 14


def latlon_to_quadkey(lat: float, lon: float, zoom: int = ZOOM) -> str:
    n = 2 ** zoom
    lat_r = np.radians(np.clip(lat, -85.05112878, 85.05112878))
    x = int(np.floor((lon + 180.0) / 360.0 * n))
    y = int(np.floor((1.0 - np.log(np.tan(lat_r) + 1.0 / np.cos(lat_r)) / np.pi) / 2.0 * n))
    x, y = min(max(x, 0), n - 1), min(max(y, 0), n - 1)
    digits = []
    for i in range(zoom, 0, -1):
        mask = 1 << (i - 1)
        d = (1 if x & mask else 0) + (2 if y & mask else 0)
        digits.append(str(d))
    return "".join(digits)


def stratified_pick(df: pd.DataFrame, n_total: int, strata: int, rng: np.random.Generator) -> pd.Index:
    per = n_total // strata
    extra = n_total - per * strata  # spread any remainder over the first bins
    picks = []
    for s in range(strata):
        idx = df.index[df["rwi_stratum"] == s].to_numpy()
        k = min(per + (1 if s < extra else 0), len(idx))
        picks.append(rng.choice(np.sort(idx), size=k, replace=False))
    return pd.Index(np.sort(np.concatenate(picks)))


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    set_seed(seed)
    s = cfg["sampling"]
    p = paths(cfg)
    raw = pd.read_csv(p["rwi_raw"], dtype={"quadkey": str})
    raw = raw.dropna(subset=["latitude", "longitude", "rwi"]).reset_index(drop=True)
    if "quadkey" in raw.columns and raw["quadkey"].notna().all():
        qk = raw["quadkey"].astype(str).str.zfill(ZOOM)
    else:
        qk = [latlon_to_quadkey(a, b) for a, b in zip(raw["latitude"], raw["longitude"])]
    df = pd.DataFrame({
        "tile_id": pd.Series(qk, dtype=str),
        "lat": raw["latitude"].astype(float),
        "lon": raw["longitude"].astype(float),
        "rwi": raw["rwi"].astype(float),
        "rwi_error": raw["error"].astype(float),
    })
    df = df.drop_duplicates("tile_id").reset_index(drop=True)
    df["rwi_stratum"] = pd.qcut(df["rwi"], s["strata"], labels=False, duplicates="drop").astype(int)

    rng = np.random.default_rng(seed)
    full = df.loc[stratified_pick(df, s["n_tiles"], s["strata"], rng)].copy()
    smoke_idx = stratified_pick(full, s["n_smoke"], s["strata"], rng)
    full["in_smoke"] = full.index.isin(smoke_idx)
    full = full.reset_index(drop=True)

    full = assign_folds(full, cfg["cv"]["n_folds"], cfg["cv"]["block_km"], seed)
    cols = ["tile_id", "lat", "lon", "rwi", "rwi_error", "rwi_stratum", "in_smoke",
            "block_id", "fold_spatial", "fold_random"]
    full = full[cols]
    p["tiles"].parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(p["tiles"], index=False)

    chk = pd.read_csv(p["tiles"], dtype={"tile_id": str, "block_id": str})
    assert chk["tile_id"].str.len().eq(ZOOM).all() and chk["tile_id"].is_unique
    print(f"country tiles={len(df)}  sample={len(full)}  smoke={int(full['in_smoke'].sum())}")
    print("per stratum (full / smoke):")
    print(full.groupby("rwi_stratum").agg(n=("tile_id", "size"), smoke=("in_smoke", "sum"),
                                          rwi_min=("rwi", "min"), rwi_max=("rwi", "max")).to_string())
    print(f"blocks={full['block_id'].nunique()}  fold_spatial sizes={full['fold_spatial'].value_counts().sort_index().tolist()}")
    print(f"wrote {p['tiles']}")


if __name__ == "__main__":
    main()
