"""Model-comparison summary figures from results/metrics.json + spatial OOF CSVs.

summary_models.png    : spatial vs random R², Spearman, bottom-20% recall per model.
summary_targeting.png : recall of truly-poorest k% when targeting by each model's spatial OOF
                        predictions, k = 5..50%, vs random targeting (= k).
Usage: .venv/bin/python -m src.eval.summary_figs [--subset full]
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import load_config, oof_path, paths
from src.common.cv import bottom_mask

# Okabe-Ito
OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#999999", "#882255"]
PRETTY = {
    "baseline_simple_ridge": "Simple image stats",
    "baseline_ntl_ridge": "Simple + nightlights",
    "resnet_imagenet_ridge": "ResNet ImageNet (ridge)",
    "resnet_imagenet_lgbm": "ResNet ImageNet (LGBM)",
    "resnet_SENTINEL2_RGB_MOCO_ridge": "ResNet S2-MoCo (ridge)",
    "resnet_SENTINEL2_RGB_MOCO_lgbm": "ResNet S2-MoCo (LGBM)",
    "combined_ridge": "Combined (ridge)",
}


def pretty(m):
    return PRETTY.get(m, m)


def load_models(iso, subset):
    data = json.loads(paths(load_config())["metrics"].read_text())
    pre = f"{iso}/{subset}/"
    rows = {}
    for k, v in data.items():
        if not k.startswith(pre):
            continue
        m = k[len(pre):]
        if m.startswith("leakage_") or "spatial" not in v or "random" not in v:
            continue
        rows[m] = v
    # order by spatial R²
    return dict(sorted(rows.items(), key=lambda kv: kv[1]["spatial"]["r2"]))


def fig_models(rows, out):
    plt.rcParams.update({"font.size": 13})
    names = list(rows)
    y = np.arange(len(names))
    h = 0.38
    panels = [("r2", "R²"), ("spearman", "Spearman ρ"), ("bottom20_recall", "Bottom-20% recall")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 0.6 * len(names) + 2.6), sharey=True)
    for ax, (key, lab) in zip(axes, panels):
        sp = [rows[n]["spatial"][key] for n in names]
        rd = [rows[n]["random"][key] for n in names]
        ax.barh(y + h / 2, rd, h, color=OI[5], label="Random CV")
        ax.barh(y - h / 2, sp, h, color=OI[0], label="Spatial CV (50 km blocks)")
        for yi, v in zip(y - h / 2, sp):
            ax.text(v + 0.005, yi, f"{v:.2f}", va="center", fontsize=10.5)
        if key == "bottom20_recall":
            ax.axvline(0.2, color="k", ls="--", lw=1.5, label="Random targeting (0.20)")
        ax.set_xlabel(lab)
        ax.set_xlim(0, max(max(sp), max(rd)) * 1.18)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(y, [pretty(n) for n in names])
    h1, l1 = axes[2].get_legend_handles_labels()
    fig.legend(h1[::-1], l1[::-1], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.55, 1.0))
    fig.suptitle("Model comparison, Nigeria (n = 3,000 tiles, out-of-fold)", fontweight="bold",
                 y=1.07, x=0.55)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


def fig_targeting(cfg, names, subset, out):
    ks = np.arange(5, 51, 1) / 100
    fig, ax = plt.subplots(figsize=(10, 6.5))
    plt.rcParams.update({"font.size": 13})
    ax.plot(ks * 100, ks, "k--", lw=1.8, label="Random targeting (recall = k)")
    lines = []
    for n in names:
        p = oof_path(cfg, n, "spatial", subset)
        if not p.exists():
            continue
        d = pd.read_csv(p)
        yt, yp = d["rwi_true"].to_numpy(), d["rwi_pred"].to_numpy()
        rec = []
        for k in ks:
            t, q = bottom_mask(yt, k), bottom_mask(yp, k)
            rec.append((t & q).sum() / max(t.sum(), 1))
        lines.append((n, rec))
    lines.sort(key=lambda x: -np.mean(x[1]))
    for i, (n, rec) in enumerate(lines):
        ax.plot(ks * 100, rec, lw=2.4, color=OI[i % len(OI)],
                label=f"{pretty(n)} (k=20%: {rec[15]:.2f})")
    ax.set_xlabel("Share of tiles targeted, k (%) — the poorest k% by prediction")
    ax.set_ylabel("Recall of the truly poorest k%")
    ax.set_title("Poverty targeting with spatial-CV predictions vs random targeting",
                 fontweight="bold")
    ax.set_xlim(5, 50)
    ax.set_ylim(0, max(max(r) for _, r in lines) * 1.1 if lines else 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="full")
    a = ap.parse_args()
    cfg = load_config()
    iso = cfg["country"]["iso3"]
    fd = paths(cfg)["figures"]
    fd.mkdir(parents=True, exist_ok=True)
    rows = load_models(iso, a.subset)
    for n, v in rows.items():
        print(f"{n:35s} spatial R2={v['spatial']['r2']:.3f} random R2={v['random']['r2']:.3f} "
              f"recall20 sp={v['spatial']['bottom20_recall']:.3f}")
    fig_models(rows, fd / "summary_models.png")
    fig_targeting(cfg, list(rows), a.subset, fd / "summary_targeting.png")


if __name__ == "__main__":
    main()
