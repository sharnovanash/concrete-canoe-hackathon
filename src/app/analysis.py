"""Metric helpers for the app: targeting recall, model tables, leakage curves."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ targeting


def bottom_k_mask(x, q: float) -> np.ndarray:
    """Boolean mask of the round(q*n) lowest values (stable sort, same rule as the pipeline)."""
    x = np.asarray(x, float)
    m = int(round(q * len(x)))
    out = np.zeros(len(x), bool)
    out[np.argsort(x, kind="stable")[:m]] = True
    return out


def bottom_k_recall(y_true, y_pred, q: float) -> float:
    """|bottom-q of truth ∩ bottom-q of prediction| / |bottom-q of truth|."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    ok = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[ok], y_pred[ok]
    if len(y_true) == 0:
        return float("nan")
    t, p = bottom_k_mask(y_true, q), bottom_k_mask(y_pred, q)
    return float((t & p).sum() / max(t.sum(), 1))


def recall_curve(y_true, y_pred, ks) -> np.ndarray:
    return np.array([bottom_k_recall(y_true, y_pred, k / 100) for k in ks])


# ------------------------------------------------------------------ names

_PRETTY = {
    "baseline_simple_ridge": "Simple band features (ridge)",
    "baseline_ntl_ridge": "Nightlights only (ridge)",
    "resnet_imagenet_ridge": "ResNet ImageNet (ridge)",
    "resnet_imagenet_lgbm": "ResNet ImageNet (LightGBM)",
    "resnet_SENTINEL2_RGB_MOCO_ridge": "ResNet Sentinel-2 MoCo (ridge)",
    "resnet_SENTINEL2_RGB_MOCO_lgbm": "ResNet Sentinel-2 MoCo (LightGBM)",
    "combined_ridge": "MoCo + nightlights + bands (ridge)",
    "finetune_moco_l4": "MoCo fine-tuned (layer 4)",
}


def pretty(name: str) -> str:
    return _PRETTY.get(name, name)


def short_baseline_label(name: str) -> str:
    return "nightlights" if "ntl" in str(name).lower() else pretty(name)


# ------------------------------------------------------------------ model table


def model_table(metrics: dict) -> pd.DataFrame:
    """All models x {spatial, random} x {r2, spearman, bottom20_recall}, sorted by spatial R²."""
    main, base = metrics.get("main_model"), metrics.get("baseline_model")
    rows = []
    for name, mm in (metrics.get("models") or {}).items():
        if not isinstance(mm, dict):
            continue
        sp = mm.get("spatial") or {}
        rd = mm.get("random") or {}
        role = "main" if name == main else "baseline" if name == base else ""
        rows.append({
            "model": name, "name": pretty(name), "role": role,
            "R² spatial": sp.get("r2"), "R² random": rd.get("r2"),
            "Spearman spatial": sp.get("spearman"), "Spearman random": rd.get("spearman"),
            "Bottom-20% recall spatial": sp.get("bottom20_recall"),
            "Bottom-20% recall random": rd.get("bottom20_recall"),
            "n": sp.get("n", rd.get("n")),
        })
    cols = ["model", "name", "role", "R² spatial", "R² random", "Spearman spatial",
            "Spearman random", "Bottom-20% recall spatial", "Bottom-20% recall random", "n"]
    df = pd.DataFrame(rows, columns=cols)
    for c in cols[3:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values("R² spatial", ascending=False, na_position="last").reset_index(drop=True)


# ------------------------------------------------------------------ leakage

LEAKAGE_SERIES = [  # (metrics key suffix, label)
    ("leakage_moco_ridge", "Our image model (MoCo ridge)"),
    ("leakage_knn_coords", "Coordinates only (kNN on lat/lon)"),
    ("leakage_ridge_coords", "Coordinates only (ridge on lat/lon)"),
]


def _block_km(scheme: str):
    if scheme == "random":
        return 0
    m = re.fullmatch(r"spatial_(\d+(?:\.\d+)?)km", scheme)
    return float(m.group(1)) if m else None


def find_leakage_key(metrics: dict, suffix: str, iso3: str | None = None, subset: str | None = None):
    """Locate '<ISO3>/<subset>/<suffix>', preferring the app_meta iso3/subset."""
    pref = f"{iso3}/{subset}/{suffix}" if iso3 and subset else None
    if pref and isinstance(metrics.get(pref), dict):
        return pref
    for k, v in metrics.items():
        if isinstance(v, dict) and k.split("/")[-1] == suffix:
            return k
    return None


def leakage_curves(metrics: dict) -> pd.DataFrame:
    """Long table: series, label, scheme, block_km (random=0), r2. Empty if nothing found.
    The plain 'spatial' scheme is skipped because its block size is not stated."""
    meta = metrics.get("app_meta") or {}
    rows = []
    for suffix, label in LEAKAGE_SERIES:
        key = find_leakage_key(metrics, suffix, meta.get("iso3"), meta.get("subset"))
        if not key:
            continue
        for scheme, d in metrics[key].items():
            if scheme == "meta" or not isinstance(d, dict):
                continue
            km = _block_km(scheme)
            r2 = d.get("r2")
            if km is None or r2 is None:
                continue
            rows.append({"series": suffix, "label": label, "scheme": scheme,
                         "block_km": km, "r2": float(r2)})
    df = pd.DataFrame(rows, columns=["series", "label", "scheme", "block_km", "r2"])
    return df.sort_values(["series", "block_km"]).reset_index(drop=True)
