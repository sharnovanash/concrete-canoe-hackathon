"""Linear / GBM heads on frozen ResNet embeddings, scored out-of-fold.

    .venv/bin/python -m src.model.train --backbone SENTINEL2_RGB_MOCO --head both --subset smoke

For cv_scheme in (spatial, random), using the fold_spatial / fold_random columns of tiles.csv,
each fold's model is fit on the other folds only (scaler, PCA, alpha selection included).
  ridge: StandardScaler -> [PCA(<=256)] -> RidgeCV(alphas=logspace(-2,5,30)).
         Alpha is chosen by GroupKFold over block_id inside the training folds for the spatial
         scheme (LOO would pick too-small alphas under spatial autocorrelation), and by
         efficient LOO for the random scheme.
  lgbm:  StandardScaler -> PCA(<=64) -> LGBMRegressor (fixed params, no early stopping).
Writes results/<ISO3>/oof/<subset>_resnet_<backbone>_<head>_<cv>.csv and logs metrics.
"""
from __future__ import annotations

import argparse
import random

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common.cv import evaluate
from src.common.metrics import log_metrics
from src.model.io import add_common_args, load_embeddings, load_tiles, resolve

ALPHAS = np.logspace(-2, 5, 30)
SCHEMES = {"spatial": "fold_spatial", "random": "fold_random"}


def ridge_fold(Xtr, ytr, Xte, groups, scheme, pca_dims, seed):
    steps = [("scale", StandardScaler())]
    k = None
    if pca_dims:
        k = int(min(pca_dims, Xtr.shape[0] - 1, Xtr.shape[1]))
        steps.append(("pca", PCA(n_components=k, random_state=seed)))
    cv = None
    if scheme == "spatial":
        n_g = len(np.unique(groups))
        if n_g >= 3:
            cv = list(GroupKFold(n_splits=min(5, n_g)).split(Xtr, ytr, groups))
    steps.append(("ridge", RidgeCV(alphas=ALPHAS, cv=cv)))
    pipe = Pipeline(steps).fit(Xtr, ytr)
    return pipe.predict(Xte), {"alpha": float(pipe["ridge"].alpha_), "pca": k}


def lgbm_fold(Xtr, ytr, Xte, pca_dims, seed, n_jobs):
    import lightgbm as lgb
    k = int(min(pca_dims, Xtr.shape[0] - 1, Xtr.shape[1]))
    pre = Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=k, random_state=seed))])
    Ztr = pre.fit_transform(Xtr)
    m = lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=seed, deterministic=True, force_row_wise=True, n_jobs=n_jobs, verbose=-1,
    ).fit(Ztr, ytr)
    return m.predict(pre.transform(Xte)), {"pca": k}


COMBINE_BACKBONES = ["SENTINEL2_RGB_MOCO", "imagenet"]
NTL_RAW = ["ntl_mean", "ntl_max", "ntl_std", "ntl_sum"]


def load_tabular(p: dict, tile_ids: pd.Series) -> pd.DataFrame:
    """simple_features + nightlights (log1p on raw radiances + ntl_lit), left-joined; NaN kept."""
    out = pd.DataFrame({"tile_id": tile_ids.values})
    for key in ("simple_features", "nightlights"):
        path = p[key]
        if not path.exists():
            print(f"[warn] {path} missing; combined model runs without it")
            continue
        d = pd.read_csv(path, dtype={"tile_id": str})
        num = d.drop(columns=["tile_id"]).select_dtypes("number").drop(columns=["year"], errors="ignore")
        if key == "nightlights":
            raw = [c for c in NTL_RAW if c in num]
            num["ntl_lit"] = (num[raw].max(axis=1) > 0).astype(float)
            num[raw] = np.log1p(num[raw].clip(lower=0))
        num.columns = [f"{key}:{c}" for c in num.columns]
        out = out.merge(pd.concat([d[["tile_id"]], num], axis=1).drop_duplicates("tile_id"),
                        on="tile_id", how="left")
    return out.drop(columns="tile_id")


def combined_fold(Xtr, ytr, Xte, groups, scheme, blocks, pca_dims, seed):
    """blocks: [(start, stop, kind)] kind in {emb, tab}. Embedding blocks: scale+PCA (train fold);
    tabular: median impute. Then StandardScaler -> RidgeCV; preds clipped to train-y range."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    parts, ks = [], []
    for j, (a, b, kind) in enumerate(blocks):
        if kind == "emb":
            k = int(min(pca_dims, Xtr.shape[0] - 1, b - a))
            ks.append(k)
            parts.append((f"emb{j}", Pipeline([("s", StandardScaler()),
                                                ("pca", PCA(n_components=k, random_state=seed))]),
                          list(range(a, b))))
        else:
            parts.append((f"tab{j}", SimpleImputer(strategy="median", keep_empty_features=True),
                          list(range(a, b))))
    cv = None
    if scheme == "spatial" and len(np.unique(groups)) >= 3:
        cv = list(GroupKFold(n_splits=min(5, len(np.unique(groups)))).split(Xtr, ytr, groups))
    pipe = Pipeline([("ct", ColumnTransformer(parts)), ("scale", StandardScaler()),
                     ("ridge", RidgeCV(alphas=ALPHAS, cv=cv))]).fit(Xtr, ytr)
    pr = np.clip(pipe.predict(Xte), ytr.min(), ytr.max())
    return pr, {"alpha": float(pipe["ridge"].alpha_), "pca": ks}


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--head", choices=["ridge", "lgbm", "both"], default="both")
    ap.add_argument("--pca", type=int, default=256, help="ridge PCA dims (0 = no PCA)")
    ap.add_argument("--lgbm-pca", type=int, default=64)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--combine", action="store_true",
                    help="combined_ridge: PCA(MOCO)+PCA(ImageNet)+simple_features+nightlights")
    ap.add_argument("--combine-pca", type=int, default=128)
    args = ap.parse_args()

    p = resolve(args)
    cfg, backbone = p["cfg"], p["backbone"]
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)  # (no torch import here; lightgbm runs in this process)

    tiles = load_tiles(p, args.subset)
    bbs = COMBINE_BACKBONES if args.combine else [backbone]
    embs = {}
    for bb in bbs:
        ids, emb, extra = load_embeddings(p["emb_of"](bb))
        embs[bb] = ({t: i for i, t in enumerate(ids)}, emb, extra)
        miss = ~tiles["tile_id"].isin(embs[bb][0])
        if miss.any():
            print(f"[warn] {miss.sum()} tiles have no {bb} embedding (run src.model.embed); dropped")
        tiles = tiles[~miss].reset_index(drop=True)
    mats, blocks, c = [], [], 0
    for bb in bbs:
        pos, emb, extra = embs[bb]
        mats.append(emb[[pos[t] for t in tiles["tile_id"]]])
        blocks.append((c, c + emb.shape[1], "emb"))
        c += emb.shape[1]
    tab_cols = []
    if args.combine:
        tab = load_tabular(p, tiles["tile_id"])
        tab_cols = list(tab.columns)
        if tab_cols:
            mats.append(tab.to_numpy(float))
            blocks.append((c, c + len(tab_cols), "tab"))
    X = np.concatenate(mats, axis=1).astype(np.float64 if args.combine else np.float32)
    y = tiles["rwi"].to_numpy(float)
    print(f"n={len(y)}  D={X.shape[1]}  backbones={bbs}  tab_cols={len(tab_cols)}  "
          f"prep={extra.get('prep')}")

    heads = ["combined"] if args.combine else (
        ["ridge", "lgbm"] if args.head == "both" else [args.head])
    rows = []
    for head in heads:
        model = "combined_ridge" if head == "combined" else f"resnet_{backbone}_{head}"
        meta = {"backbone": "+".join(bbs), "head": head, "n_features": int(X.shape[1]),
                "prep": extra.get("prep"), "seed": seed}
        if head == "combined":
            meta.update(tab_cols=tab_cols, estimator="concat[StandardScaler+PCA per embedding, "
                        "median-imputed tabular] -> StandardScaler -> RidgeCV; clipped to train-y")
        for scheme, col in SCHEMES.items():
            folds = tiles[col].to_numpy(int)
            pred = np.full(len(y), np.nan)
            info = []
            for f in np.unique(folds):
                tr, te = folds != f, folds == f
                if head == "combined":
                    pr, inf = combined_fold(X[tr], y[tr], X[te], tiles["block_id"].to_numpy()[tr],
                                            scheme, blocks, args.combine_pca, seed)
                elif head == "ridge":
                    pr, inf = ridge_fold(X[tr], y[tr], X[te], tiles["block_id"].to_numpy()[tr],
                                         scheme, args.pca, seed)
                else:
                    pr, inf = lgbm_fold(X[tr], y[tr], X[te], args.lgbm_pca, seed, args.n_jobs)
                pred[te] = pr
                info.append(inf)
            assert np.isfinite(pred).all()
            met = evaluate(y, pred, folds)
            oof = pd.DataFrame({
                "tile_id": tiles["tile_id"], "lat": tiles["lat"], "lon": tiles["lon"],
                "rwi_true": y, "rwi_pred": pred, "fold": folds, "model": model,
                "cv_scheme": scheme,
            })
            out = p["oof"](model, scheme)
            out.parent.mkdir(parents=True, exist_ok=True)
            oof.to_csv(out, index=False)
            m = dict(meta)
            m[f"pca_dims_{scheme}"] = [i["pca"] for i in info]
            if head in ("ridge", "combined"):
                al = [i["alpha"] for i in info]
                m[f"alpha_per_fold_{scheme}"] = al
                edge = [a for a in al if a <= ALPHAS[0] * 1.0001 or a >= ALPHAS[-1] * 0.9999]
                if edge:
                    print(f"[warn] {model}/{scheme}: alpha at grid edge in {len(edge)} folds: {edge}")
            if p["log_metrics"]:
                log_metrics(cfg["country"]["iso3"], args.subset, model, scheme, met, m)
            rows.append({"model": model, "cv": scheme, **{k: met[k] for k in (
                "n", "r2", "spearman", "bottom20_recall", "r2_fold_mean", "r2_fold_std")},
                **({"alphas": " ".join(f"{a:.3g}" for a in m.get(f"alpha_per_fold_{scheme}", []))}
                   if head in ("ridge", "combined") else {})})
            print(f"wrote {out}")

    tab = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:.3f}".format):
        print(tab.to_string(index=False))
    if not p["log_metrics"]:
        print("[info] --root fixture mode: metrics.json NOT written")


if __name__ == "__main__":
    main()
