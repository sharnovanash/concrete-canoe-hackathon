"""Small fallback dataset for the demo app.

    python -m src.app.make_mock

Writes data/mock/predictions_mock.csv (~300 tiles), data/mock/metrics_mock.json (same keys as
results/metrics.json, with one leakage entry) and placeholder PNGs in data/mock/thumbs/ for about
a third of the tiles (the others point at files that do not exist). Fully deterministic.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.app.analysis import bottom_k_recall
from src.app.geo import latlon_to_quadkey, quadkey_center

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "mock"
SEED = 20261205
N_TILES = 300
N_FOLDS = 5

# Rough Nigeria outline (lon, lat), clockwise from the Lagos coast.
NIGERIA = np.array([
    (2.72, 6.37), (2.75, 7.9), (3.0, 9.1), (3.6, 10.3), (3.6, 11.7), (4.1, 13.4), (5.5, 13.85),
    (7.0, 13.0), (8.5, 13.05), (10.0, 13.3), (12.3, 13.1), (13.6, 13.7), (14.2, 12.5),
    (14.5, 12.0), (13.7, 10.8), (13.2, 9.9), (12.4, 8.5), (11.8, 7.1), (10.6, 7.0),
    (9.8, 6.3), (8.9, 5.8), (8.5, 4.7), (7.3, 4.4), (6.0, 4.3), (5.3, 5.2), (4.6, 6.2),
    (3.4, 6.4), (2.72, 6.37)])

# (lon, lat, height, sigma_deg): wealth bumps around cities
CITIES = [(3.38, 6.52, 1.9, 0.35), (7.49, 9.06, 1.4, 0.3), (8.52, 12.0, 0.9, 0.3),
          (7.01, 4.82, 1.1, 0.3), (3.90, 7.38, 0.8, 0.3), (5.62, 6.34, 0.7, 0.3),
          (7.50, 6.45, 0.6, 0.3), (8.89, 9.90, 0.6, 0.25)]

MODELS = {  # name: (signal weight, noise sd, extra "lights" weight)
    "baseline_simple_ridge": (0.30, 0.45, 0.0),
    "baseline_ntl_ridge": (0.25, 0.40, 0.30),
    "resnet_imagenet_ridge": (0.50, 0.42, 0.0),
    "resnet_imagenet_lgbm": (0.45, 0.42, 0.0),
    "resnet_SENTINEL2_RGB_MOCO_ridge": (0.60, 0.36, 0.0),
    "resnet_SENTINEL2_RGB_MOCO_lgbm": (0.55, 0.37, 0.0),
    "combined_ridge": (0.60, 0.37, 0.05),
    "finetune_moco_l4": (0.60, 0.37, 0.0),
}
MAIN, BASE = "resnet_SENTINEL2_RGB_MOCO_ridge", "baseline_ntl_ridge"


def in_polygon(lon, lat, poly) -> np.ndarray:
    """Even-odd ray casting for arrays of points."""
    x, y = np.asarray(lon), np.asarray(lat)
    inside = np.zeros(x.shape, bool)
    for (x1, y1), (x2, y2) in zip(poly[:-1], poly[1:]):
        crosses = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses & (x < xint)
    return inside


def wealth_field(lon, lat):
    lon, lat = np.asarray(lon), np.asarray(lat)
    v = 0.25 * (8.5 - lat) / 4.0 - 0.55          # south richer than north
    for cx, cy, h, s in CITIES:
        v = v + h * np.exp(-((lon - cx) ** 2 + (lat - cy) ** 2) / (2 * s ** 2))
    return v


def lights_field(lon, lat):
    lon, lat = np.asarray(lon), np.asarray(lat)
    v = np.zeros_like(lon, dtype=float)
    for cx, cy, h, s in CITIES:
        v = v + h * np.exp(-((lon - cx) ** 2 + (lat - cy) ** 2) / (2 * (0.6 * s) ** 2))
    return v - v.mean()


def r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def evaluate(y, p, n=None):
    return {"n": int(len(y)), "r2": r2(y, p), "spearman": float(spearmanr(y, p).correlation),
            "bottom20_recall": bottom_k_recall(y, p, 0.2), "bottom20_random_recall": 0.2}


def block_folds(lat, lon, block_km, rng):
    deg = block_km / 111.32
    bx = np.floor(np.asarray(lon) / deg).astype(int)
    by = np.floor(np.asarray(lat) / deg).astype(int)
    blocks = pd.Series(list(zip(bx, by)))
    uniq = blocks.drop_duplicates().tolist()
    order = rng.permutation(len(uniq))
    fold_of = {b: int(order[i] % N_FOLDS) for i, b in enumerate(uniq)}
    return np.array([fold_of[b] for b in blocks])


def knn_coords_r2(lat, lon, y, folds, k=8):
    lat, lon, y = map(np.asarray, (lat, lon, y))
    pred = np.empty_like(y, dtype=float)
    xy = np.c_[lon * np.cos(np.radians(9.0)), lat]
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        d = ((xy[te, None, :] - xy[None, tr, :]) ** 2).sum(-1)
        idx = np.argsort(d, axis=1)[:, :k]
        pred[te] = y[tr][idx].mean(1)
    return r2(y, pred)


def make_thumb(path: Path, rwi: float, tile_id: str, rng) -> None:
    from PIL import Image, ImageDraw

    size = 224
    t = float(np.clip((rwi + 1.2) / 3.0, 0, 1))
    base = np.array([150 - 60 * t, 125 - 25 * t, 85 + 10 * t])          # tan -> grey
    img = base + rng.normal(0, 14, (size, size, 3))
    n_blocks = int(5 + 40 * t)                                            # "buildings"
    for _ in range(n_blocks):
        x, y = rng.integers(0, size - 12, 2)
        w, h = rng.integers(4, 12, 2)
        img[y:y + h, x:x + w] = rng.uniform(170, 220)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, size, 16], fill=(0, 0, 0))
    d.text((4, 2), f"MOCK {tile_id}", fill=(255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def main() -> None:
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    # --- tiles: sample inside Nigeria, snap to zoom-14 tile centres
    ids = []
    while len(ids) < N_TILES:
        lon = rng.uniform(2.7, 14.7, 4000)
        lat = rng.uniform(4.2, 13.9, 4000)
        ok = in_polygon(lon, lat, NIGERIA)
        for a, b in zip(lat[ok], lon[ok]):
            qk = latlon_to_quadkey(float(a), float(b), 14)
            if qk not in ids:
                ids.append(qk)
            if len(ids) == N_TILES:
                break
    cen = np.array([quadkey_center(q) for q in ids])
    lat, lon = cen[:, 0], cen[:, 1]

    rwi_true = wealth_field(lon, lat) + rng.normal(0, 0.2, N_TILES)
    rwi_true = np.round(rwi_true, 3)
    lights = lights_field(lon, lat)
    centered = rwi_true - rwi_true.mean()

    noise = {m: rng.normal(0, 1, N_TILES) for m in MODELS}

    def predict(name, noise_scale=1.0):
        """Noisy signal, then an in-sample linear calibration (ridge-like shrinkage)."""
        w, sd, lw = MODELS[name]
        raw = w * centered + lw * lights + 0.5 * sd * noise_scale * noise[name]
        a, b = np.polyfit(raw, rwi_true, 1)
        return a * raw + b

    preds_sp = {m: predict(m) for m in MODELS}
    preds_rd = {m: predict(m, 0.96) for m in MODELS}     # random CV: very slightly easier

    fold = block_folds(lat, lon, 50, np.random.default_rng(SEED + 1))
    df = pd.DataFrame({
        "tile_id": ids, "lat": np.round(lat, 7), "lon": np.round(lon, 7),
        "rwi_true": rwi_true, "rwi_pred": preds_sp[MAIN], "rwi_pred_baseline": preds_sp[BASE],
    })
    df["residual"] = df["rwi_pred"] - df["rwi_true"]
    df["fold"] = fold
    df["fold_spatial"] = fold
    q = int(round(0.2 * N_TILES))
    df["is_bottom20_true"] = False
    df.loc[np.argsort(df["rwi_true"].to_numpy(), kind="stable")[:q], "is_bottom20_true"] = True
    df["is_bottom20_pred"] = False
    df.loc[np.argsort(df["rwi_pred"].to_numpy(), kind="stable")[:q], "is_bottom20_pred"] = True
    df["thumb_path"] = [f"data/mock/thumbs/{t}.png" for t in ids]
    df["model"] = MAIN
    df.to_csv(OUT / "predictions_mock.csv", index=False)

    # --- thumbnails for about a third of the tiles; the rest point at missing files
    thumb_rng = np.random.default_rng(SEED + 2)
    has = thumb_rng.random(N_TILES) < 0.35
    for t, r, h in zip(ids, rwi_true, has):
        p = OUT / "thumbs" / f"{t}.png"
        if h:
            make_thumb(p, float(r), t, thumb_rng)
        elif p.exists():
            p.unlink()

    # --- metrics
    models = {m: {"spatial": evaluate(rwi_true, preds_sp[m]),
                  "random": evaluate(rwi_true, preds_rd[m])} for m in MODELS}
    leak_rng = np.random.default_rng(SEED + 3)
    leak = {"random": {"r2": knn_coords_r2(lat, lon, rwi_true, leak_rng.integers(0, N_FOLDS, N_TILES)),
                       "n": N_TILES}}
    for km in (10, 25, 50, 100, 200):
        f = block_folds(lat, lon, km, leak_rng)
        leak[f"spatial_{km}km"] = {"r2": knn_coords_r2(lat, lon, rwi_true, f), "n": N_TILES}
    leak["meta"] = {"k": 8, "purpose": "mock leakage demo"}
    metrics = {
        "main_model": MAIN,
        "baseline_model": BASE,
        "app_meta": {"iso3": "NGA", "subset": "mock", "n_common_tiles": N_TILES,
                     "note": "MOCK data generated by src/app/make_mock.py"},
        "models": models,
        "NGA/mock/leakage_knn_coords": leak,
    }
    with open(OUT / "metrics_mock.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"wrote {OUT / 'predictions_mock.csv'} ({len(df)} tiles), {OUT / 'metrics_mock.json'}, "
          f"{int(has.sum())} thumbnails")


if __name__ == "__main__":
    main()
