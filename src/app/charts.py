"""Colour scales for the map and small matplotlib charts, in a quiet light style."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402

# Fixed identity colours (same entity -> same colour everywhere in the app)
C_MAIN = "#0071e3"      # our image model
C_BASE = "#f08a00"      # nightlights baseline
C_THIRD = "#2a9d8f"     # extra series (coords ridge)
C_RANDOM = "#a1a1a6"    # random targeting
C_OTHER = "#d2d2d7"     # other models
TEXT = "#1d1d1f"
MUTED = "#6e6e73"
GRID = "#ececf0"

# Diverging ramps with a warm-grey midpoint, registered by name.
WEALTH_CMAP = "rwi_wealth"   # red = poorer, blue = richer
RESID_CMAP = "rwi_resid"     # orange = under-predicts wealth, purple = over-predicts
for _name, _stops in {
    WEALTH_CMAP: ["#a3182d", "#d9534f", "#f2a58e", "#ebe7e1", "#93b8e3", "#3d7fd1", "#0b4aa2"],
    RESID_CMAP: ["#b25a00", "#e8923a", "#f5c992", "#ebe7e1", "#c3b2e3", "#8a6bd1", "#4f2f9e"],
}.items():
    if _name not in matplotlib.colormaps:
        matplotlib.colormaps.register(mcolors.LinearSegmentedColormap.from_list(_name, _stops))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["SF Pro Text", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlesize": 10,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def robust_symmetric_limit(*arrays, pct: float = 98.0) -> float:
    v = np.concatenate([np.abs(np.asarray(a, float)) for a in arrays])
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 1.0
    lim = float(np.percentile(v, pct))
    return lim if lim > 0 else 1.0


def to_hex(values, cmap_name: str, vmin: float, vmax: float, nan_color: str = "#c7c7cc") -> list:
    cmap = matplotlib.colormaps[cmap_name]
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    vals = np.asarray(values, float)
    out = [mcolors.to_hex(c) for c in cmap(norm(np.nan_to_num(vals)))]
    return [nan_color if not np.isfinite(v) else c for v, c in zip(vals, out)]


def gradient_css(cmap_name: str) -> str:
    stops = to_hex(np.linspace(0, 1, 11), cmap_name, 0, 1)
    return "linear-gradient(to right, " + ", ".join(f"{c} {i * 10}%" for i, c in enumerate(stops)) + ")"


def legend_html(title: str, vmin: float, vmax: float, cmap_name: str, left: str, right: str) -> str:
    """Self-contained HTML for the map legend (no d3 / external JS)."""
    return (
        '<div style="background:rgba(255,255,255,0.86);backdrop-filter:blur(12px);'
        '-webkit-backdrop-filter:blur(12px);padding:9px 11px 8px;border-radius:10px;'
        'font:11.5px/1.35 -apple-system,BlinkMacSystemFont,\'Helvetica Neue\',Arial,sans-serif;'
        'color:#1d1d1f;box-shadow:0 0 0 .5px rgba(0,0,0,.1),0 2px 10px rgba(0,0,0,.08);width:210px">'
        f'<div style="font-weight:600;margin-bottom:6px">{title}</div>'
        f'<div style="height:8px;border-radius:4px;background:{gradient_css(cmap_name)}"></div>'
        '<div style="display:flex;justify-content:space-between;margin-top:4px;color:#6e6e73;'
        'font-variant-numeric:tabular-nums">'
        f'<span>{vmin:+.2f} {left}</span><span>{right} {vmax:+.2f}</span></div></div>')


def _finish(ax, grid_axis="x"):
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def model_r2_bars(table, main: str | None, base: str | None):
    """Horizontal bars of spatial R² per model, main and baseline coloured."""
    t = table.dropna(subset=["R² spatial"]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.4, 0.36 * len(t) + 0.7), dpi=160)
    cols = [C_MAIN if m == main else C_BASE if m == base else C_OTHER for m in t["model"]]
    ax.barh(t["name"], t["R² spatial"], color=cols, height=0.62)
    for y, v in enumerate(t["R² spatial"]):
        ax.text(v + 0.008, y, f"{v:.2f}", va="center", fontsize=8.5, color=TEXT)
    ax.set_xlabel("R², spatial cross-validation")
    ax.set_xlim(0, max(0.05, float(t["R² spatial"].max()) * 1.15))
    ax.tick_params(axis="y", labelcolor=TEXT)
    _finish(ax)
    fig.tight_layout()
    return fig


def leakage_plot(curves):
    """R² vs CV block size; x positions are categorical (random, then km in order)."""
    kms = sorted(curves["block_km"].unique())
    pos = {k: i for i, k in enumerate(kms)}
    labels = ["Random" if k == 0 else f"{k:g} km" for k in kms]
    color = {"leakage_moco_ridge": C_MAIN, "leakage_knn_coords": C_BASE,
             "leakage_ridge_coords": C_THIRD}
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=160)
    order = [s for s in ("leakage_moco_ridge", "leakage_knn_coords", "leakage_ridge_coords")
             if s in set(curves["series"])] + sorted(set(curves["series"]) - set(color))
    for s in order:
        g = curves[curves["series"] == s].sort_values("block_km")
        x = [pos[k] for k in g["block_km"]]
        c = color.get(s, C_OTHER)
        ax.plot(x, g["r2"], "-o", color=c, lw=1.8, ms=4.5, markeredgecolor="white",
                markeredgewidth=1.0, label=g["label"].iloc[0])
        ax.annotate(f"{g['r2'].iloc[-1]:.2f}", (x[-1], g["r2"].iloc[-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(len(kms)), labels)
    ax.set_xlabel("Size of the held-out blocks in cross-validation")
    ax.set_ylabel("R²")
    ax.set_ylim(min(0, float(curves["r2"].min()) - 0.02), max(0.6, float(curves["r2"].max()) + 0.05))
    ax.set_xlim(-0.3, len(kms) - 0.45)
    _finish(ax, "y")
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(0, 0.72), labelcolor=TEXT)
    fig.tight_layout()
    return fig


def recall_bars(labels, values, colors, k_pct):
    fig, ax = plt.subplots(figsize=(5.2, 2.1), dpi=160)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, np.asarray(values) * 100, color=colors, height=0.58)
    for yi, v in zip(y, values):
        ax.text(v * 100 + 1.2, yi, f"{v * 100:.0f}%", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", labelcolor=TEXT)
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"Share of the truly poorest {k_pct}% reached")
    _finish(ax)
    fig.tight_layout()
    return fig


def recall_curve_plot(ks, series, k_now):
    """series: list of (label, recalls array 0..1, colour, linestyle)."""
    fig, ax = plt.subplots(figsize=(5.2, 2.7), dpi=160)
    for label, r, c, ls in series:
        ax.plot(ks, np.asarray(r) * 100, ls, color=c, lw=1.8, label=label)
    ax.axvline(k_now, color="#c7c7cc", lw=1)
    ax.set_xlabel("Budget: share of tiles targeted (%)")
    ax.set_ylabel("Poorest tiles reached (%)")
    ax.set_xlim(min(ks), max(ks))
    ax.set_ylim(0, 100)
    _finish(ax, "y")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=TEXT)
    fig.tight_layout()
    return fig
