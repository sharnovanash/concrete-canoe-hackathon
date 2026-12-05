"""Shared fold assignment + metrics so every model is scored identically. Owned by the main agent.

Fold columns live in tiles.csv (fold_spatial, fold_random) and are computed once by
assign_folds(); models must use those columns, never re-split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

KM_PER_DEG = 111.32


def block_ids(lat: np.ndarray, lon: np.ndarray, block_km: float) -> np.ndarray:
    """Square ~block_km grid cells (lon scaled by cos(lat)) -> string id 'r_c'."""
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    row = np.floor(lat * KM_PER_DEG / block_km).astype(int)
    col = np.floor(lon * KM_PER_DEG * np.cos(np.radians(lat.mean())) / block_km).astype(int)
    return np.char.add(np.char.add(row.astype(str), "_"), col.astype(str))


def assign_folds(df: pd.DataFrame, n_folds: int, block_km: float, seed: int) -> pd.DataFrame:
    """Adds block_id, fold_spatial (whole blocks per fold, size-balanced), fold_random."""
    df = df.copy()
    df["block_id"] = block_ids(df["lat"].values, df["lon"].values, block_km)
    rng = np.random.default_rng(seed)
    sizes = df["block_id"].value_counts()
    blocks = sizes.index.to_numpy().copy()  # copy: shuffle must not mutate the index
    rng.shuffle(blocks)
    # greedy: biggest blocks first (stable after shuffle), into the currently smallest fold
    blocks = sorted(blocks, key=lambda b: -sizes[b])
    load = np.zeros(n_folds)
    fold_of = {}
    for b in blocks:
        f = int(np.argmin(load))
        fold_of[b] = f
        load[f] += sizes[b]
    df["fold_spatial"] = df["block_id"].map(fold_of).astype(int)
    df["fold_random"] = rng.permutation(np.arange(len(df)) % n_folds)
    return df


def bottom_mask(x: np.ndarray, q: float = 0.2) -> np.ndarray:
    x = np.asarray(x, float)
    k = int(round(q * len(x)))
    m = np.zeros(len(x), bool)
    m[np.argsort(x, kind="stable")[:k]] = True
    return m


def evaluate(y_true, y_pred, folds=None, q: float = 0.2) -> dict:
    """Pooled out-of-fold metrics (+ per-fold R² mean/std if folds given).

    bottom20_recall: share of truly-poorest q tiles that are in the predicted-poorest q
    (equals precision since both sets have the same size; random targeting = q).
    bottom20_accuracy: plain binary accuracy of the poor/not-poor classification.
    """
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    t, p = bottom_mask(y_true, q), bottom_mask(y_pred, q)
    out = {
        "n": int(len(y_true)),
        "r2": float(r2_score(y_true, y_pred)),
        "spearman": float(spearmanr(y_true, y_pred).correlation),
        "pearson_r2": float(np.corrcoef(y_true, y_pred)[0, 1] ** 2),
        "bottom20_recall": float((t & p).sum() / max(t.sum(), 1)),
        "bottom20_accuracy": float((t == p).mean()),
        "bottom20_random_recall": q,
    }
    if folds is not None:
        folds = np.asarray(folds)
        r2s = [r2_score(y_true[folds == f], y_pred[folds == f]) for f in np.unique(folds)]
        out["r2_fold_mean"] = float(np.mean(r2s))
        out["r2_fold_std"] = float(np.std(r2s))
    return out
