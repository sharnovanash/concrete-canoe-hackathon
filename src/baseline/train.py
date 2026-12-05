"""Ridge baseline on a per-tile feature CSV, out-of-fold over the fixed fold columns.

.venv/bin/python -m src.baseline.train --features simple --subset smoke
--features simple | ntl | <path/to/features.csv>   (CSV: tile_id + numeric columns)
NTL columns ntl_mean/max/std/sum are log1p-transformed and an ntl_lit indicator added.
Model name defaults to baseline_simple_ridge / baseline_ntl_ridge / baseline_<stem>_ridge.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.config import set_seed
from src.common.cv import evaluate
from src.common.metrics import log_metrics
from .io import load_tiles, oof_path, setup

CV_SCHEMES = ("spatial", "random")


def make_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         RidgeCV(alphas=np.logspace(-3, 4, 30)))


def oof_predict(X, y, folds):
    pred = np.full(len(y), np.nan)
    alphas = []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        m = make_model().fit(X[tr], y[tr])
        # clip to the training-label range: guards against wild linear extrapolation on
        # atypical tiles (no leakage: uses training folds only)
        pred[te] = np.clip(m.predict(X[te]), y[tr].min(), y[tr].max())
        alphas.append(float(m[-1].alpha_))
    return pred, alphas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="simple", help="simple | ntl | path to CSV")
    ap.add_argument("--subset", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--model", default=None, help="model name override")
    ap.add_argument("--all-tiles", action="store_true",
                    help="skip the imagery-manifest filter (for features that need no imagery, e.g. ntl)")
    ap.add_argument("--root", default=None, help="test override: alternative repo root")
    a = ap.parse_args()
    cfg, p, root = setup(a.root)
    set_seed(cfg["seed"])
    iso3 = cfg["country"]["iso3"]

    fpath = {"simple": p["simple_features"], "ntl": p["nightlights"]}.get(a.features, Path(a.features))
    tag = a.features if a.features in ("simple", "ntl") else Path(a.features).stem
    model = a.model or f"baseline_{tag}_ridge"

    tiles = load_tiles(p, a.subset, require_imagery=not a.all_tiles)
    feats = pd.read_csv(fpath, dtype={"tile_id": str})
    feats = feats.drop(columns=[c for c in ("source", "year") if c in feats])  # NTL metadata cols
    # heavy-tailed radiances (gas flares up to ~2800 nW) destabilise a linear fit: log1p them
    ntl_raw = [c for c in ("ntl_mean", "ntl_max", "ntl_std", "ntl_sum") if c in feats]
    if ntl_raw:
        feats["ntl_lit"] = (feats[ntl_raw].max(axis=1) > 0).astype(float)
        feats[ntl_raw] = np.log1p(feats[ntl_raw].clip(lower=0))
    cols = [c for c in feats.columns if c != "tile_id" and pd.api.types.is_numeric_dtype(feats[c])]
    df = tiles.merge(feats[["tile_id"] + cols], on="tile_id", how="inner")
    if len(df) < len(tiles):
        print(f"warning: {len(tiles) - len(df)} tiles lack features, dropped")
    X, y = df[cols].to_numpy(float), df["rwi"].to_numpy(float)
    print(f"{model}: n={len(df)}, {len(cols)} features from {fpath}")

    rows = {}
    for cv in CV_SCHEMES:
        folds = df[f"fold_{cv}"].to_numpy(int)
        pred, alphas = oof_predict(X, y, folds)
        out = pd.DataFrame({"tile_id": df.tile_id, "lat": df.lat, "lon": df.lon, "rwi_true": y,
                            "rwi_pred": pred, "fold": folds, "model": model, "cv_scheme": cv})
        op = oof_path(cfg, model, cv, a.subset, root)
        op.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(op, index=False)
        met = evaluate(y, pred, folds)
        log_metrics(iso3, a.subset, model, cv, met,
                    meta={"features": str(a.features),
                          "tile_filter": "all tiles.csv rows" if a.all_tiles else "manifest status ok", "feature_cols": cols, "n_features": len(cols),
                          "estimator": "StandardScaler+RidgeCV(logspace(-3,4,30)), preds clipped to train-y range",
                          "transform": f"log1p({ntl_raw}) + ntl_lit" if ntl_raw else "none",
                          f"alphas_{cv}": alphas})
        rows[cv] = met
    t = pd.DataFrame(rows).T[["n", "r2", "spearman", "pearson_r2", "bottom20_recall",
                              "r2_fold_mean", "r2_fold_std"]]
    print(t.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
