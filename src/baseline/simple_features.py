"""Hand-crafted per-tile features from the Sentinel-2 composites.

.venv/bin/python -m src.baseline.simple_features --subset smoke
Writes data/<ISO3>/features/simple_features.csv (tile_id + numeric columns).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.common.imagery import BANDS, IDX, valid_mask
from .io import image_path, load_tiles, setup

NAMES = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir", "B11": "swir"}
EPS = 1e-6


def _nd(a, b):
    return (a - b) / (a + b + EPS)


def features(arr: np.ndarray) -> dict:
    """arr: (5,H,W) uint16 reflectance*1e4, 0 = nodata."""
    vm = valid_mask(arr)
    out = {"valid_frac": float(vm.mean())}
    x = arr.astype(np.float32) / 1e4
    if vm.sum() < 10:  # nothing usable: NaNs (filled by the training pipeline)
        return out
    v = x[:, vm]  # (5, n_valid)
    for b in BANDS:
        s = v[IDX[b]]
        out[f"{NAMES[b]}_mean"] = float(s.mean())
        out[f"{NAMES[b]}_std"] = float(s.std())
    blue, green, red, nir, swir = (v[IDX[b]] for b in BANDS)
    idx = {"ndvi": _nd(nir, red), "ndbi": _nd(swir, nir), "ndwi": _nd(green, nir),
           "brightness": v[[IDX["B02"], IDX["B03"], IDX["B04"]]].mean(0)}
    for k, s in idx.items():
        q10, q50, q90 = np.percentile(s, [10, 50, 90])
        out.update({f"{k}_mean": float(s.mean()), f"{k}_std": float(s.std()),
                    f"{k}_p10": float(q10), f"{k}_p50": float(q50), f"{k}_p90": float(q90)})
    out["frac_ndbi_pos"] = float((idx["ndbi"] > 0).mean())      # built-up / bare share
    out["frac_ndvi_gt03"] = float((idx["ndvi"] > 0.3).mean())   # vegetated share
    out["frac_water"] = float((idx["ndwi"] > 0).mean())
    # texture: gradient magnitude of brightness over pixel pairs where both are valid
    br = x[[IDX["B02"], IDX["B03"], IDX["B04"]]].mean(0)
    gx = np.abs(np.diff(br, axis=1))[vm[:, 1:] & vm[:, :-1]]
    gy = np.abs(np.diff(br, axis=0))[vm[1:, :] & vm[:-1, :]]
    g = np.concatenate([gx, gy])
    if g.size:
        out["grad_mean"] = float(g.mean())
        out["grad_p90"] = float(np.percentile(g, 90))
        out["edge_density"] = float((g > 0.02).mean())  # >2% reflectance step between neighbours
    return out


def _one(args):
    tid, path = args
    try:
        return {"tile_id": tid, **features(np.load(path))}
    except Exception as e:  # corrupt / missing file: skip, report
        print(f"  skip {tid}: {e}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--root", default=None, help="test override: alternative repo root")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg, p, root = setup(a.root)
    tiles = load_tiles(p, a.subset)
    out_path = p["simple_features"]
    # keep rows already computed (e.g. smoke run before full)
    prev = pd.read_csv(out_path, dtype={"tile_id": str}) if out_path.exists() else None
    done = set(prev["tile_id"]) if prev is not None else set()
    todo = [(t, image_path(cfg, t, root)) for t in tiles["tile_id"] if t not in done]
    print(f"{len(tiles)} ok tiles in {a.subset}; {len(todo)} to compute")
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for r in ex.map(_one, todo, chunksize=16) if r is not None]
    df = pd.concat([prev, pd.DataFrame(rows)], ignore_index=True) if prev is not None else pd.DataFrame(rows)
    df = df.drop_duplicates("tile_id", keep="last")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(df)} rows, {df.shape[1] - 1} features)")


if __name__ == "__main__":
    main()
