"""Backup demo app: poverty (RWI) from Sentinel-2 imagery, Nigeria.

Run from the repo root:
    .venv/bin/streamlit run demo/app_backup.py
"""
import json
import sys
from pathlib import Path

import branca.colormap as bcm
import folium
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import colors as mcolors
from streamlit_folium import st_folium

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from helpers import bottom_k_recall, quadkey_bounds  # noqa: E402

PRED_CSV = ROOT / "results" / "predictions.csv"
METRICS_JSON = ROOT / "results" / "metrics.json"
FIG_DIR = ROOT / "results" / "NGA" / "figures"

st.set_page_config(page_title="Mapping poverty from space: Nigeria", layout="wide")


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_data(show_spinner=False)
def load_predictions(path: str, mtime: float) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"tile_id": str, "thumb_path": str})
    df = df.dropna(subset=["lat", "lon", "rwi_true", "rwi_pred"]).reset_index(drop=True)
    if "residual" not in df:
        df["residual"] = df["rwi_pred"] - df["rwi_true"]
    if "rwi_pred_baseline" not in df:
        df["rwi_pred_baseline"] = np.nan
    if "fold" not in df:
        df["fold"] = df.get("fold_spatial", -1)
    df["pct_true"] = df["rwi_true"].rank(pct=True) * 100
    return df


@st.cache_data(show_spinner=False)
def load_metrics(path: str, mtime: float) -> dict:
    if not Path(path).exists():
        return {}
    with open(path) as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def tile_features(tile_ids: tuple) -> list:
    feats = []
    for i, qk in enumerate(tile_ids):
        s, w, n, e = quadkey_bounds(qk)
        feats.append({
            "type": "Feature",
            "geometry": {"type": "Polygon",
                         "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
            "properties": {"i": i},
        })
    return feats


def to_hex(values: np.ndarray, cmap_name: str, vmin: float, vmax: float) -> list:
    cmap = matplotlib.colormaps[cmap_name]
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    return [mcolors.to_hex(c) for c in cmap(norm(values))]


@st.cache_data(show_spinner=False)
def build_map_html_data(tile_ids: tuple, values: tuple, cmap_name: str, vmin: float, vmax: float,
                        labels: tuple):
    feats = tile_features(tile_ids)
    cols = to_hex(np.asarray(values), cmap_name, vmin, vmax)
    out = []
    for f, c, lab in zip(feats, cols, labels):
        out.append({**f, "properties": {"i": f["properties"]["i"], "c": c, "lab": lab}})
    return {"type": "FeatureCollection", "features": out}


# ---------------------------------------------------------------- data
if not PRED_CSV.exists():
    st.error(f"Missing {PRED_CSV.relative_to(ROOT)}. Run the pipeline first.")
    st.stop()
df = load_predictions(str(PRED_CSV), _mtime(PRED_CSV))
metrics = load_metrics(str(METRICS_JSON), _mtime(METRICS_JSON))
main_model = metrics.get("main_model") or (df["model"].iloc[0] if "model" in df else "model")
base_model = metrics.get("baseline_model", "baseline")

st.title("Mapping poverty from space: Nigeria")
st.caption(f"{len(df):,} zoom-14 tiles (~2.4 km). Target: Meta Relative Wealth Index (RWI). "
           f"Main model: `{main_model}` · baseline: `{base_model}`. "
           "All predictions are out-of-fold under spatial cross-validation.")

# ---------------------------------------------------------------- map + tile panel
left, right = st.columns([3, 1.3])
with left:
    layer = st.radio("Colour tiles by", ["Predicted RWI", "True RWI", "Residual (pred − true)"],
                     horizontal=True)
    if layer.startswith("Residual"):
        vals = df["residual"].to_numpy()
        lim = float(np.nanpercentile(np.abs(vals), 98)) or 1.0
        cmap_name, vmin, vmax = "PuOr_r", -lim, lim
        legend_caption = "Residual: orange = model over-estimates wealth, purple = under-estimates"
    else:
        vals = (df["rwi_pred"] if layer.startswith("Predicted") else df["rwi_true"]).to_numpy()
        # one shared, symmetric scale for true and predicted so they are comparable
        lim = float(np.nanpercentile(np.abs(df["rwi_true"]), 98)) or 1.0
        cmap_name, vmin, vmax = "RdBu", -lim, lim
        legend_caption = f"{layer}: red = poorer, blue = richer"

    labels = tuple(f"{t}: true {a:+.2f}, pred {b:+.2f}"
                   for t, a, b in zip(df["tile_id"], df["rwi_true"], df["rwi_pred"]))
    gj = build_map_html_data(tuple(df["tile_id"]), tuple(np.nan_to_num(vals)), cmap_name,
                             vmin, vmax, labels)

    m = folium.Map(location=[9.08, 8.68], zoom_start=6, tiles="OpenStreetMap",
                   prefer_canvas=True)
    folium.GeoJson(
        gj,
        name=layer,
        style_function=lambda f: {"fillColor": f["properties"]["c"], "color": f["properties"]["c"],
                                  "weight": 0.5, "fillOpacity": 0.85},
        tooltip=folium.GeoJsonTooltip(fields=["lab"], labels=False),
    ).add_to(m)
    sel_id = st.session_state.get("sel_tile")
    if sel_id is not None and sel_id in set(df["tile_id"]):
        s, w, n, e = quadkey_bounds(sel_id)
        folium.Rectangle([[s, w], [n, e]], color="black", weight=3, fill=False).add_to(m)
    cm = bcm.LinearColormap(to_hex(np.linspace(vmin, vmax, 11), cmap_name, vmin, vmax),
                            vmin=vmin, vmax=vmax, caption=legend_caption)
    cm.add_to(m)

    out = st_folium(m, height=560, use_container_width=True, key="map",
                    returned_objects=["last_object_clicked", "last_clicked"])
    st.caption(legend_caption + ". Click a tile to inspect it.")

    click = None
    if out:
        click = out.get("last_object_clicked") or out.get("last_clicked")
    if click and "lat" in click and "lng" in click:
        key = (round(click["lat"], 6), round(click["lng"], 6))
        if st.session_state.get("last_click") != key:
            st.session_state["last_click"] = key
            d2 = (df["lat"] - click["lat"]) ** 2 + ((df["lon"] - click["lng"]) *
                                                     np.cos(np.radians(click["lat"]))) ** 2
            st.session_state["sel_tile"] = df.loc[int(d2.idxmin()), "tile_id"]
            st.rerun()

with right:
    st.subheader("Selected tile")
    sel_id = st.session_state.get("sel_tile")
    if sel_id is None or sel_id not in set(df["tile_id"]):
        sel_id = df.loc[df["rwi_true"].idxmin(), "tile_id"]
        st.caption("Showing the poorest tile by default. Click the map to pick another.")
    r = df.loc[df["tile_id"] == sel_id].iloc[0]
    tp = r.get("thumb_path")
    img = ROOT / str(tp) if isinstance(tp, str) and tp else None
    if img is not None and img.exists():
        st.image(str(img), caption=f"Sentinel-2 RGB · {sel_id}", width="stretch")
    else:
        st.info("No image for this tile.")
    st.markdown(f"**Tile** `{sel_id}`  \n({r['lat']:.4f}, {r['lon']:.4f})")
    c1, c2 = st.columns(2)
    c1.metric("True RWI", f"{r['rwi_true']:+.3f}")
    c2.metric("Predicted RWI", f"{r['rwi_pred']:+.3f}",
              delta=f"{r['rwi_pred'] - r['rwi_true']:+.3f} vs true", delta_color="off")
    c1.metric("Baseline pred.", "n/a" if pd.isna(r["rwi_pred_baseline"])
              else f"{r['rwi_pred_baseline']:+.3f}")
    pc = int(round(r["pct_true"]))
    suf = "th" if 10 <= pc % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(pc % 10, "th")
    c2.metric("Percentile (true)", f"{pc}{suf}")
    st.caption(f"Spatial CV fold: **{int(r['fold'])}** (this prediction came from a model that never "
               "saw this tile's ~50 km block).")

# ---------------------------------------------------------------- so what
st.header("So what: who do we reach with a fixed budget?")
k_pct = st.slider("Budget: target the poorest k% of tiles", 5, 50, 20, step=1)
k = k_pct / 100
rec_main = bottom_k_recall(df["rwi_true"], df["rwi_pred"], k)
has_base = df["rwi_pred_baseline"].notna().all()
rec_base = bottom_k_recall(df["rwi_true"], df["rwi_pred_baseline"], k) if has_base else np.nan
bars = pd.DataFrame({
    "targeting": [f"Our model ({main_model})", f"Baseline ({base_model})", "Random"],
    "recall (%)": [rec_main * 100, rec_base * 100, k * 100],
}).dropna()
sc1, sc2 = st.columns([2, 1])
with sc1:
    st.bar_chart(bars, x="targeting", y="recall (%)", horizontal=True, height=240)
with sc2:
    lift = rec_main / k if k else np.nan
    st.metric("Recall of truly poorest", f"{rec_main * 100:.0f}%", f"{lift:.1f}× random")
    st.metric("Extra poor tiles reached per 100 targeted", f"{(rec_main - k) * 100:+.0f}",
              help="Both sets have the same size, so per 100 tiles targeted the model hits "
                   "recall×100 truly-poor tiles vs k×100 at random.")
st.markdown(f"**Targeting the poorest {k_pct}% by our model reaches {rec_main * 100:.0f}% of the truly "
            f"poorest tiles vs {k_pct}% at random ({lift:.1f}× better).**"
            + (f" The baseline reaches {rec_base * 100:.0f}%." if has_base else ""))

# ---------------------------------------------------------------- metrics
st.header("Model metrics")
st.markdown("**Spatial CV is the honest number:** neighbouring tiles look alike, so random splits "
            "leak nearby training tiles into the test set and inflate scores; spatial CV holds out "
            "whole ~50 km blocks, like predicting for a region we have no survey data for.")
rows = []
for name, mm in (metrics.get("models") or {}).items():
    sp, rd = mm.get("spatial", {}) or {}, mm.get("random", {}) or {}
    rows.append({
        "model": name + (" (main)" if name == main_model else " (baseline)" if name == base_model else ""),
        "R² spatial": sp.get("r2"), "R² random": rd.get("r2"),
        "Spearman spatial": sp.get("spearman"), "Spearman random": rd.get("spearman"),
        "Bottom-20% recall spatial": sp.get("bottom20_recall"),
        "Bottom-20% recall random": rd.get("bottom20_recall"),
        "n": sp.get("n"),
    })
if rows:
    mdf = pd.DataFrame(rows).sort_values("R² spatial", ascending=False, na_position="last")
    st.dataframe(mdf.style.format(precision=3, na_rep="–"), hide_index=True, width="stretch")
else:
    st.info("No `models` block in results/metrics.json yet.")

# ---------------------------------------------------------------- figures
figs = [("Model comparison", FIG_DIR / "summary_models.png"),
        ("Targeting curve", FIG_DIR / "summary_targeting.png"),
        ("Leakage vs CV block size", FIG_DIR / "leakage_blocksize.png"),
        ("Residual map", FIG_DIR / f"residual_map_full_{main_model}.png")]
figs = [(t, p) for t, p in figs if p.exists()]
if figs:
    st.header("Figures")
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, (t, p) in zip(cols, figs[i:i + 2]):
            col.image(str(p), caption=t, width="stretch")
