"""Colour scales for the map and small matplotlib charts for the tabs."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402

# Fixed identity colours (same entity -> same colour everywhere in the app)
C_MAIN = "#257de0"      # our image model
C_BASE = "#f47230"      # nightlights baseline
C_THIRD = "#00b894"     # extra series (coords ridge)
C_RANDOM = "#9a9a9a"    # random targeting
C_OTHER = "#c8ccd2"     # other models
TEXT = "#333333"
MUTED = "#777777"

WEALTH_CMAP = "RdBu"    # red = poorer, blue = richer
RESID_CMAP = "PuOr"     # orange = under-predicts wealth, purple = over-predicts


def robust_symmetric_limit(*arrays, pct: float = 98.0) -> float:
    v = np.concatenate([np.abs(np.asarray(a, float)) for a in arrays])
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 1.0
    lim = float(np.percentile(v, pct))
    return lim if lim > 0 else 1.0


def to_hex(values, cmap_name: str, vmin: float, vmax: float, nan_color: str = "#bdbdbd") -> list:
    cmap = matplotlib.colormaps[cmap_name]
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    vals = np.asarray(values, float)
    out = [mcolors.to_hex(c) for c in cmap(norm(np.nan_to_num(vals)))]
    return [nan_color if not np.isfinite(v) else c for v, c in zip(vals, out)]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.label.set_color(MUTED)


def model_r2_bars(table, main: str | None, base: str | None):
    """Horizontal bars of spatial R² per model, main and baseline coloured."""
    t = table.dropna(subset=["R² spatial"]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.34 * len(t) + 0.8), dpi=150)
    cols = [C_MAIN if m == main else C_BASE if m == base else C_OTHER for m in t["model"]]
    ax.barh(t["name"], t["R² spatial"], color=cols, height=0.7, edgecolor="white", linewidth=2)
    for y, v in enumerate(t["R² spatial"]):
        ax.text(v + 0.006, y, f"{v:.2f}", va="center", fontsize=8.5, color=TEXT)
    ax.set_xlabel("R² under spatial CV")
    ax.set_xlim(0, max(0.05, float(t["R² spatial"].max()) * 1.15))
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    ax.tick_params(axis="y", colors=TEXT)
    fig.tight_layout()
    return fig


def leakage_plot(curves):
    """R² vs CV block size; x positions are categorical (random, then km in order)."""
    kms = sorted(curves["block_km"].unique())
    pos = {k: i for i, k in enumerate(kms)}
    labels = ["random" if k == 0 else f"{k:g} km" for k in kms]
    color = {"leakage_moco_ridge": C_MAIN, "leakage_knn_coords": C_BASE,
             "leakage_ridge_coords": C_THIRD}
    fig, ax = plt.subplots(figsize=(6.4, 3.3), dpi=150)
    order = [s for s in ("leakage_moco_ridge", "leakage_knn_coords", "leakage_ridge_coords")
             if s in set(curves["series"])] + sorted(set(curves["series"]) - set(color))
    for s in order:
        g = curves[curves["series"] == s].sort_values("block_km")
        x = [pos[k] for k in g["block_km"]]
        c = color.get(s, C_OTHER)
        ax.plot(x, g["r2"], "-o", color=c, lw=2, ms=5, label=g["label"].iloc[0],
                markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate(f"{g['r2'].iloc[-1]:.2f}", (x[-1], g["r2"].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(len(kms)), labels)
    ax.set_xlabel("Cross-validation hold-out block size")
    ax.set_ylabel("R²")
    ax.set_ylim(min(0, float(curves["r2"].min()) - 0.02), max(0.6, float(curves["r2"].max()) + 0.05))
    ax.set_xlim(-0.3, len(kms) - 0.4)
    ax.axhline(0, color="#dddddd", lw=0.8)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(0, 0.72))
    _style(ax)
    fig.tight_layout()
    return fig


def recall_bars(labels, values, colors, k_pct):
    fig, ax = plt.subplots(figsize=(5.2, 2.2), dpi=150)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, np.asarray(values) * 100, color=colors, height=0.62, edgecolor="white", linewidth=2)
    for yi, v in zip(y, values):
        ax.text(v * 100 + 1, yi, f"{v * 100:.0f}%", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"Share of the truly poorest {k_pct}% reached")
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    ax.tick_params(axis="y", colors=TEXT)
    fig.tight_layout()
    return fig


def recall_curve_plot(ks, series, k_now):
    """series: list of (label, recalls array 0..1, colour, linestyle)."""
    fig, ax = plt.subplots(figsize=(5.2, 2.9), dpi=150)
    for label, r, c, ls in series:
        ax.plot(ks, np.asarray(r) * 100, ls, color=c, lw=2, label=label)
    ax.axvline(k_now, color="#bbbbbb", lw=1, ls=":")
    ax.set_xlabel("Budget k (% of tiles targeted)")
    ax.set_ylabel("Recall of poorest k% (%)")
    ax.set_xlim(min(ks), max(ks))
    ax.set_ylim(0, 100)
    ax.grid(color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    _style(ax)
    fig.tight_layout()
    return fig


def legend_html(title: str, vmin: float, vmax: float, cmap_name: str, left: str, right: str) -> str:
    """Self-contained HTML for a horizontal gradient legend (no d3 / external JS)."""
    stops = to_hex(np.linspace(vmin, vmax, 11), cmap_name, vmin, vmax)
    grad = ", ".join(f"{c} {i * 10}%" for i, c in enumerate(stops))
    return (
        '<div style="background:rgba(255,255,255,0.92);padding:6px 9px;border-radius:5px;'
        'font:12px/1.3 sans-serif;color:#333;box-shadow:0 1px 4px rgba(0,0,0,.25);width:230px">'
        f'<div style="font-weight:600;margin-bottom:4px">{title}</div>'
        f'<div style="height:10px;border-radius:2px;background:linear-gradient(to right, {grad})"></div>'
        '<div style="display:flex;justify-content:space-between;margin-top:2px">'
        f'<span>{vmin:+.2f}</span><span>0</span><span>{vmax:+.2f}</span></div>'
        '<div style="display:flex;justify-content:space-between;color:#666">'
        f'<span>{left}</span><span>{right}</span></div></div>')
