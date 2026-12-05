"""OOF diagnostic plots for any model.

.venv/bin/python -m src.eval.plots --model baseline_simple_ridge --subset smoke
Writes results/<ISO3>/figures/scatter_<subset>_<model>_<cv>.png and residual_map_<subset>_<model>.png.
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from src.baseline.io import oof_path, setup
from src.common.cv import evaluate

plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
                     "figure.dpi": 100, "savefig.dpi": 150})
CV_LABEL = {"spatial": "spatial-block CV", "random": "random CV"}


def scatter(df, model, cv, out):
    m = evaluate(df.rwi_true, df.rwi_pred)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(df.rwi_true, df.rwi_pred, s=14, alpha=0.6, color="#3b6ea8", edgecolors="none")
    lo = min(df.rwi_true.min(), df.rwi_pred.min()) - 0.1
    hi = max(df.rwi_true.max(), df.rwi_pred.max()) + 0.1
    ax.plot([lo, hi], [lo, hi], color="0.3", lw=1, ls="--", label="y = x")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("Actual RWI (Meta, unitless)")
    ax.set_ylabel("Predicted RWI (out-of-fold)")
    ax.set_title(f"{model} — {CV_LABEL.get(cv, cv)}\n"
                 f"R² = {m['r2']:.2f}   Spearman ρ = {m['spearman']:.2f}   n = {m['n']}")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def residual_map(df, model, out):
    r = df.rwi_pred - df.rwi_true
    v = float(np.nanpercentile(np.abs(r), 98)) or 1.0
    fig, ax = plt.subplots(figsize=(7, 6.5))
    sc = ax.scatter(df.lon, df.lat, c=r, cmap="RdBu_r", norm=TwoSlopeNorm(0, -v, v),
                    s=18, edgecolors="0.4", linewidths=0.2)
    ax.set_aspect(1 / np.cos(np.radians(df.lat.mean())))  # roughly equal-distance axes
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    ax.set_title(f"{model} — spatial-CV residuals (n = {len(df)})")
    cb = fig.colorbar(sc, ax=ax, shrink=0.8, extend="both")
    cb.set_label("Residual: predicted − actual RWI\n(red = over-predicted, blue = under-predicted)")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--subset", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--root", default=None, help="test override: alternative repo root")
    a = ap.parse_args()
    cfg, p, root = setup(a.root)
    figdir = p["figures"]; figdir.mkdir(parents=True, exist_ok=True)
    for cv in ("spatial", "random"):
        f = oof_path(cfg, a.model, cv, a.subset, root)
        if not f.exists():
            print(f"missing {f}, skipped"); continue
        df = pd.read_csv(f, dtype={"tile_id": str})
        scatter(df, a.model, cv, figdir / f"scatter_{a.subset}_{a.model}_{cv}.png")
        if cv == "spatial":
            residual_map(df, a.model, figdir / f"residual_map_{a.subset}_{a.model}.png")
    print(f"figures in {figdir}")


if __name__ == "__main__":
    main()
