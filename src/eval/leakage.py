"""Spatial-leakage demo: why spatial CV matters.

Predict RWI from coordinates alone (kNN, ridge) and from the best image embeddings
(MoCo + PCA + RidgeCV), under random CV and under spatial-block CV at several block sizes.
Run on (1) the sparse 3,000-tile country-wide sample (tiles.csv) and (2) a DENSE sample of
3,000 adjacent tiles from the densest ~1.5 deg box in rwi.csv, where neighbours are 2.4 km apart.

Folds for the sweep are recomputed in memory with src.common.cv.assign_folds; tiles.csv is
never rewritten.  Usage: .venv/bin/python -m src.eval.leakage
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.common.config import embeddings_path, load_config, paths, set_seed
from src.common.cv import KM_PER_DEG, assign_folds, evaluate
from src.common.metrics import log_metrics

BLOCKS_SPARSE = [10, 25, 50, 100, 200]
BLOCKS_DENSE = [5, 10, 25, 50]
K = 8
BOX_DEG = 1.5
# Okabe-Ito (colourblind-safe)
C = {"knn": "#0072B2", "ridge": "#E69F00", "moco": "#009E73", "dense": "#D55E00"}


def xy_km(lat, lon):
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    return np.c_[lat * KM_PER_DEG, lon * KM_PER_DEG * np.cos(np.radians(lat.mean()))]


def make_knn():
    return KNeighborsRegressor(n_neighbors=K, weights="uniform")


def make_ridge_coords():
    # quadratic surface in lat/lon: a smooth national trend, no local memory
    return make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0))


def make_moco():
    return Pipeline([("sc", StandardScaler()), ("pca", PCA(128, random_state=42)),
                     ("ridge", RidgeCV(alphas=np.logspace(-2, 5, 30)))])


def oof(make, X, y, folds):
    pred = np.zeros(len(y))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        m = make().fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def sweep(df, X, make, blocks, n_folds, seed):
    """Returns {scheme: metrics} for random + spatial_<b>km."""
    y = df["rwi"].to_numpy(float)
    out = {"random": evaluate(y, oof(make, X, y, df["fold_random"].to_numpy()),
                              df["fold_random"].to_numpy())}
    for b in blocks:
        f = assign_folds(df[["lat", "lon"]], n_folds, b, seed)["fold_spatial"].to_numpy()
        out[f"spatial_{b}km"] = evaluate(y, oof(make, X, y, f), f)
        out[f"spatial_{b}km"]["n_blocks"] = int(len(np.unique(
            assign_folds(df[["lat", "lon"]], n_folds, b, seed)["block_id"])))
    return out


def dense_sample(raw: pd.DataFrame, n: int, seed: int):
    """n tiles from the ~BOX_DEG box with the most RWI tiles (sliding 0.1 deg grid)."""
    lat, lon = raw["latitude"].to_numpy(), raw["longitude"].to_numpy()
    best = (0, None)
    for la0 in np.arange(lat.min(), lat.max() - BOX_DEG / 2, 0.1):
        m_la = (lat >= la0) & (lat < la0 + BOX_DEG)
        if m_la.sum() <= best[0]:
            continue
        for lo0 in np.arange(lon.min(), lon.max() - BOX_DEG / 2, 0.1):
            c = int((m_la & (lon >= lo0) & (lon < lo0 + BOX_DEG)).sum())
            if c > best[0]:
                best = (c, (la0, lo0))
    la0, lo0 = best[1]
    box = raw[(lat >= la0) & (lat < la0 + BOX_DEG) & (lon >= lo0) & (lon < lo0 + BOX_DEG)]
    sub = box.sample(min(n, len(box)), random_state=seed)
    d = pd.DataFrame({"lat": sub["latitude"].to_numpy(), "lon": sub["longitude"].to_numpy(),
                      "rwi": sub["rwi"].to_numpy()})
    d["fold_random"] = np.random.default_rng(seed).permutation(np.arange(len(d)) % 5)
    info = {"box_lat": [round(la0, 2), round(la0 + BOX_DEG, 2)],
            "box_lon": [round(lo0, 2), round(lo0 + BOX_DEG, 2)],
            "tiles_in_box": int(len(box)), "n_used": int(len(d))}
    return d, info


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    P = paths(cfg)
    iso, nf, seed = cfg["country"]["iso3"], cfg["cv"]["n_folds"], cfg["seed"]
    tiles = pd.read_csv(P["tiles"], dtype={"tile_id": str}).reset_index(drop=True)
    res = {}

    # --- 1. sparse, coordinates only ---
    Xc = xy_km(tiles["lat"], tiles["lon"])
    res["knn_coords"] = sweep(tiles, Xc, make_knn, BLOCKS_SPARSE, nf, seed)
    res["ridge_coords"] = sweep(tiles, Xc, make_ridge_coords, BLOCKS_SPARSE, nf, seed)
    # the tiles.csv columns themselves (should match spatial_50km)
    y = tiles["rwi"].to_numpy(float)
    for name, make in [("knn_coords", make_knn), ("ridge_coords", make_ridge_coords)]:
        fs = tiles["fold_spatial"].to_numpy()
        res[name]["spatial"] = evaluate(y, oof(make, Xc, y, fs), fs)

    # --- 2. sparse, best image model ---
    ep = embeddings_path(cfg, "SENTINEL2_RGB_MOCO")
    if ep.exists():
        z = np.load(ep, allow_pickle=True)
        emb = pd.DataFrame(z["emb"], index=z["tile_id"].astype(str))
        t2 = tiles[tiles["tile_id"].isin(emb.index)].reset_index(drop=True)
        Xe = emb.loc[t2["tile_id"]].to_numpy(np.float32)
        res["moco_ridge"] = sweep(t2, Xe, make_moco, BLOCKS_SPARSE, nf, seed)

    # --- 3. dense region, coordinates only ---
    raw = pd.read_csv(P["rwi_raw"])
    dense, dinfo = dense_sample(raw, len(tiles), seed)
    Xd = xy_km(dense["lat"], dense["lon"])
    res["knn_coords_dense"] = sweep(dense, Xd, make_knn, BLOCKS_DENSE, nf, seed)

    # --- log ---
    names = {"knn_coords": "leakage_knn_coords", "ridge_coords": "leakage_ridge_coords",
             "moco_ridge": "leakage_moco_ridge", "knn_coords_dense": "leakage_knn_coords_dense"}
    for k, schemes in res.items():
        meta = {"purpose": "spatial-leakage demo (src/eval/leakage.py)", "k": K}
        if k.endswith("dense"):
            meta.update(dinfo)
        for s, m in schemes.items():
            log_metrics(iso, "full", names[k], s, m, meta)

    # --- print table ---
    for k, schemes in res.items():
        print(k, {s: round(m["r2"], 3) for s, m in schemes.items()})
    print("dense box:", json.dumps(dinfo))

    from sklearn.neighbors import NearestNeighbors
    for X_, key in [(Xc, "nn_km"), (Xd, "nn_km_dense")]:
        dist, _ = NearestNeighbors(n_neighbors=2).fit(X_).kneighbors(X_)
        dinfo[key] = float(np.median(dist[:, 1]))
    print("median NN km sparse/dense:", dinfo["nn_km"], dinfo["nn_km_dense"])
    plot(res, dinfo, P["figures"] / "leakage_blocksize.png")


def plot(res, dinfo, out):
    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})
    series = [("knn_coords", f"Coordinates only, kNN (k={K})", C["knn"]),
              ("ridge_coords", "Coordinates only, smooth trend (ridge)", C["ridge"]),
              ("moco_ridge", "Satellite image model (MoCo + ridge)", C["moco"])]
    ax = axes[0]
    for key, lab, col in series:
        if key not in res:
            continue
        r = res[key]
        ax.plot(BLOCKS_SPARSE, [r[f"spatial_{b}km"]["r2"] for b in BLOCKS_SPARSE], "o-",
                color=col, lw=2.5, ms=7, label=lab)
        ax.axhline(r["random"]["r2"], color=col, ls="--", lw=1.6)
    ax.set_xscale("log")
    ax.set_xticks(BLOCKS_SPARSE, [str(b) for b in BLOCKS_SPARSE])
    ax.set_xlabel("Spatial CV block size (km)")
    ax.set_ylabel("Out-of-fold R²")
    ax.set_title(f"Sparse sample: {res['knn_coords']['random']['n']:,} tiles across Nigeria\n(median nearest-neighbour distance {dinfo['nn_km']:.1f} km)")
    ax.axhline(0, color="grey", lw=0.8)
    ax.plot([], [], "k--", lw=1.6, label="Random CV (same colour)")
    ax.legend(fontsize=10.5, loc="center right")
    ax.grid(alpha=0.3)

    ax = axes[1]
    r = res["knn_coords_dense"]
    ax.plot(BLOCKS_DENSE, [r[f"spatial_{b}km"]["r2"] for b in BLOCKS_DENSE], "o-",
            color=C["dense"], lw=2.5, ms=7, label=f"Coordinates only, kNN (k={K}), spatial CV")
    ax.axhline(r["random"]["r2"], color=C["dense"], ls="--", lw=1.6,
               label=f"Same model, random CV (R²={r['random']['r2']:.2f})")
    ax.set_xscale("log")
    ax.set_xticks(BLOCKS_DENSE, [str(b) for b in BLOCKS_DENSE])
    ax.set_xlabel("Spatial CV block size (km)")
    ax.set_ylabel("Out-of-fold R²")
    la, lo = dinfo["box_lat"], dinfo["box_lon"]
    ax.set_title(f"Dense sample: {dinfo['n_used']:,} tiles in one {BOX_DEG}° box\n"
                 f"({la[0]:.1f}–{la[1]:.1f}°N, {lo[0]:.1f}–{lo[1]:.1f}°E), median "
                 f"nearest neighbour {dinfo['nn_km_dense']:.1f} km", fontsize=12)
    ax.axhline(0, color="grey", lw=0.8)
    ax.legend(fontsize=10.5, loc="lower left")
    ax.grid(alpha=0.3)
    lo_y = min(a.get_ylim()[0] for a in axes)
    hi_y = max(a.get_ylim()[1] for a in axes)
    for a in axes:
        a.set_ylim(lo_y, hi_y)
    fig.suptitle("Random CV rewards memorising neighbours; spatial CV removes that shortcut",
                 fontsize=15, fontweight="bold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
