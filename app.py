"""Mapping poverty from space: Nigeria. Streamlit demo on the pipeline's real outputs.

    streamlit run app.py -- --predictions results/predictions.csv --metrics results/metrics.json

Falls back to data/mock/ (with a MOCK DATA banner) when an input file is missing.
"""
import sys
from pathlib import Path

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.app import analysis as A  # noqa: E402
from src.app import charts as C  # noqa: E402
from src.app import data as D  # noqa: E402
from src.app.legend import HtmlLegend  # noqa: E402
from src.app.geo import nearest_tile, quadkey_bounds, tiles_geojson  # noqa: E402

st.set_page_config(page_title="Mapping poverty from space: Nigeria", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
h1 {font-size: 1.9rem !important; margin-bottom: 0 !important;}
[data-testid="stMetricValue"] {font-size: 1.6rem;}
.noimg {height: 150px; border: 1px dashed #bbb; border-radius: 6px; display: flex;
        align-items: center; justify-content: center; color: #888; font-size: 0.95rem;
        background: #fafafa;}
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ inputs (cached)
args = D.parse_args(sys.argv[1:])
inp = D.resolve_inputs(args.predictions, args.metrics)
if inp.any_mock:
    D.ensure_mock()


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_data(show_spinner=False)
def load_predictions(path: str, mtime: float) -> pd.DataFrame:
    return D.read_predictions(path)


@st.cache_data(show_spinner=False)
def load_metrics(path: str, mtime: float) -> dict:
    return D.read_metrics(path)


LAYERS = {
    "Predicted RWI": "rwi_pred",
    "True RWI": "rwi_true",
    "Baseline prediction": "rwi_pred_baseline",
    "Residual (pred − true)": "residual",
}


@st.cache_data(show_spinner=False)
def scales(path: str, mtime: float) -> dict:
    df = load_predictions(path, mtime)
    wealth = C.robust_symmetric_limit(df["rwi_true"], df["rwi_pred"], df["rwi_pred_baseline"])
    resid = C.robust_symmetric_limit(df["residual"])
    return {"wealth": wealth, "resid": resid}


@st.cache_data(show_spinner=False)
def layer_geojson(path: str, mtime: float, column: str) -> dict:
    df = load_predictions(path, mtime)
    sc = scales(path, mtime)
    if column == "residual":
        cols = C.to_hex(df[column], C.RESID_CMAP, -sc["resid"], sc["resid"])
    else:
        cols = C.to_hex(df[column], C.WEALTH_CMAP, -sc["wealth"], sc["wealth"])

    def f(v):
        return "n/a" if pd.isna(v) else f"{v:+.2f}"

    props = [{"c": c, "true": f(t), "pred": f(p), "base": f(b)}
             for c, t, p, b in zip(cols, df["rwi_true"], df["rwi_pred"], df["rwi_pred_baseline"])]
    return tiles_geojson(df["tile_id"].tolist(), props)


try:
    df = load_predictions(str(inp.pred_path), _mtime(inp.pred_path))
    metrics = load_metrics(str(inp.metrics_path), _mtime(inp.metrics_path))
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load inputs: {e}")
    st.stop()

PKEY = (str(inp.pred_path), _mtime(inp.pred_path))
main_model = metrics.get("main_model") or (str(df["model"].iloc[0]) if "model" in df else "model")
base_model = metrics.get("baseline_model") or "baseline"
base_label = A.short_baseline_label(base_model)
models = metrics.get("models") or {}
main_sp = (models.get(main_model) or {}).get("spatial") or {}
base_sp = (models.get(base_model) or {}).get("spatial") or {}
has_base = df["rwi_pred_baseline"].notna().any()

# ------------------------------------------------------------------ header
if inp.any_mock:
    st.warning("**MOCK DATA**: synthetic tiles and metrics for a dry run, not results. "
               + " ".join(inp.notes), icon="⚠️")

st.title("Mapping poverty from space: Nigeria")
st.markdown(
    "The **Relative Wealth Index (RWI)** scores each ~2.4 km area by how wealthy it is compared "
    "with the rest of the country (negative = poorer). We predict it from Sentinel-2 satellite "
    "images alone; every prediction shown is out-of-fold under spatial cross-validation.")

rec20_main = A.bottom_k_recall(df["rwi_true"], df["rwi_pred"], 0.20)
h1, h2, h3, h4 = st.columns(4)
h1.metric("Tiles", f"{len(df):,}")
r2_main = main_sp.get("r2")
r2_base = base_sp.get("r2")
h2.metric("Image model R² (spatial CV)", "n/a" if r2_main is None else f"{r2_main:.2f}",
          None if (r2_main is None or r2_base is None) else f"{r2_main - r2_base:+.2f} vs {base_label}")
h3.metric("Poorest 20% reached", f"{rec20_main * 100:.0f}%",
          f"{rec20_main / 0.2:.1f}× random targeting")
if has_base:
    rec20_base = A.bottom_k_recall(df["rwi_true"], df["rwi_pred_baseline"], 0.20)
    h4.metric(f"…with {base_label} alone", f"{rec20_base * 100:.0f}%",
              f"{rec20_base / 0.2:.1f}× random targeting", delta_color="off")

# ------------------------------------------------------------------ map + side panel
left, right = st.columns([2.6, 1], gap="medium")

with left:
    layer_opts = [k for k, c in LAYERS.items() if c != "rwi_pred_baseline" or has_base]
    layer = st.radio("Colour tiles by", layer_opts, horizontal=True, label_visibility="collapsed")
    col = LAYERS[layer]
    sc = scales(*PKEY)
    if col == "residual":
        lim, cmap = sc["resid"], C.RESID_CMAP
        caption = "Residual = predicted − true RWI · orange: model under-estimates wealth · purple: over-estimates"
    else:
        lim, cmap = sc["wealth"], C.WEALTH_CMAP
        caption = (f"{layer} · red: poorer · blue: richer · same scale (±{lim:.2f}, clipped at the 98th "
                   "percentile) for true, predicted and baseline")

    gj = layer_geojson(*PKEY, col)
    m = folium.Map(location=[9.1, 8.3], zoom_start=6, tiles="OpenStreetMap",
                   prefer_canvas=True, control_scale=True,
                   scroll_wheel_zoom=False)
    folium.GeoJson(
        gj, name=layer,
        style_function=lambda f: {"fillColor": f["properties"]["c"], "color": f["properties"]["c"],
                                  "weight": 2.5, "fillOpacity": 0.9},
        highlight_function=lambda f: {"weight": 3, "color": "#111111"},
        tooltip=folium.GeoJsonTooltip(fields=["tile_id", "true", "pred", "base"],
                                      aliases=["Tile", "True RWI", "Predicted", f"Baseline ({base_label})"]),
    ).add_to(m)
    if col == "residual":
        lg = C.legend_html("Residual (pred − true)", -lim, lim, cmap, "under-estimates", "over-estimates")
    else:
        lg = C.legend_html(layer + " (RWI)", -lim, lim, cmap, "poorer", "richer")
    HtmlLegend(lg).add_to(m)

    # selection outline is a separate feature group so the map does not re-render on click
    fg = folium.FeatureGroup(name="selection")
    sel = st.session_state.get("sel_tile")
    if sel is not None and sel in set(df["tile_id"]):
        s, w, n, e = quadkey_bounds(sel)
        folium.Rectangle([[s, w], [n, e]], color="#111111", weight=3, fill=False).add_to(fg)
        folium.CircleMarker([(s + n) / 2, (w + e) / 2], radius=14, color="#111111", weight=2.5,
                            fill=False).add_to(fg)

    out = st_folium(m, height=480, use_container_width=True, key="map", feature_group_to_add=fg,
                    returned_objects=["last_object_clicked", "last_clicked"])
    st.caption(caption + ". Click anywhere to inspect the nearest tile.")

    click = (out or {}).get("last_object_clicked") or (out or {}).get("last_clicked")
    if click and click.get("lat") is not None and click.get("lng") is not None:
        key = (round(click["lat"], 6), round(click["lng"], 6))
        if st.session_state.get("last_click") != key:
            st.session_state["last_click"] = key
            i, dist = nearest_tile(df["lat"], df["lon"], click["lat"], click["lng"])
            st.session_state["sel_tile"] = df.at[i, "tile_id"]
            st.session_state["sel_dist"] = dist
            st.rerun()


def ordinal(p: float) -> str:
    n = min(100, max(1, int(round(p))))
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


with right:
    sel = st.session_state.get("sel_tile")
    if sel is None or sel not in set(df["tile_id"]):
        sel = df.at[int(df["rwi_true"].idxmin()), "tile_id"]
        st.session_state["sel_dist"] = None
        hint = "Poorest tile shown by default; click the map to pick another."
    else:
        d = st.session_state.get("sel_dist")
        hint = f"Nearest tile to your click ({d:.1f} km away)." if d and d > 1.8 else None
    r = df.loc[df["tile_id"] == sel].iloc[0]

    st.markdown(f"**Selected tile** `{sel}`")
    img_path = D.thumb_file(r["thumb_path"])
    shown = False
    if img_path is not None:
        try:
            st.image(Image.open(img_path), caption="Sentinel-2 RGB", width="stretch")
            shown = True
        except Exception:  # noqa: BLE001
            shown = False
    if not shown:
        st.markdown('<div class="noimg">no image for this tile</div>', unsafe_allow_html=True)
    if hint:
        st.caption(hint)

    c1, c2 = st.columns(2)
    c1.metric("True RWI", f"{r['rwi_true']:+.2f}")
    c2.metric("Predicted RWI", f"{r['rwi_pred']:+.2f}",
              f"{r['rwi_pred'] - r['rwi_true']:+.2f} vs true", delta_color="off")
    c1.metric(f"Baseline ({base_label})",
              "n/a" if pd.isna(r["rwi_pred_baseline"]) else f"{r['rwi_pred_baseline']:+.2f}")
    fold = r["fold_spatial"]
    c2.metric("Spatial CV fold", "n/a" if pd.isna(fold) else f"{int(fold)}")
    c1.metric("Percentile (true)", ordinal(r["pct_true"]))
    c2.metric("Percentile (predicted)", ordinal(r["pct_pred"]))
    st.caption(f"Quadkey `{sel}` · centre {r['lat']:.4f}, {r['lon']:.4f}. Percentile = share of "
               f"the {len(df):,} tiles at or below this tile (low = poorer). The prediction comes "
               "from a model trained without this tile's fold.")

# ------------------------------------------------------------------ tabs
def hl_for(roles):
    def hl(row):
        role = roles[row.name]
        bg = "#dceafb" if role == "main" else "#fde6d8" if role == "baseline" else ""
        return [f"background-color: {bg}; font-weight: 600" if bg else ""] * len(row)
    return hl


t_sowhat, t_models, t_leak = st.tabs(["So what: targeting", "Model comparison", "Leakage test"])

with t_sowhat:
    k_pct = st.slider("Budget: target the poorest k% of tiles", 5, 50, 20, 1)
    k = k_pct / 100
    n_true = int(round(k * len(df)))
    rm = A.bottom_k_recall(df["rwi_true"], df["rwi_pred"], k)
    rb = A.bottom_k_recall(df["rwi_true"], df["rwi_pred_baseline"], k) if has_base else np.nan
    labels, vals, cols = ["Our image model"], [rm], [C.C_MAIN]
    if has_base:
        labels.append("Nightlights baseline" if base_label == "nightlights" else base_label)
        vals.append(rb)
        cols.append(C.C_BASE)
    labels.append("Random")
    vals.append(k)
    cols.append(C.C_RANDOM)

    sentence = (f"Targeting the poorest {k_pct}% by our predictions reaches **{rm * 100:.0f}%** of the "
                f"truly poorest tiles")
    sentence += (f", vs **{rb * 100:.0f}%** with {base_label}" if has_base else "")
    sentence += f" and **{k_pct}%** at random."
    st.markdown(sentence)
    st.caption(f"True set = the {n_true:,} tiles with the lowest true RWI; targeted set = the {n_true:,} "
               f"with the lowest prediction; recall = overlap ÷ {n_true:,}. That is "
               f"{int(round(rm * n_true)):,} poorest tiles reached by our model"
               + (f" vs {int(round(rb * n_true)):,} by {base_label}" if has_base else "")
               + f" and ~{int(round(k * n_true)):,} by chance. Computed live from the predictions file.")
    a, b = st.columns(2)
    with a:
        fig = C.recall_bars(labels, vals, cols, k_pct)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with b:
        ks = np.arange(5, 51)
        series = [("Our image model", A.recall_curve(df["rwi_true"], df["rwi_pred"], ks), C.C_MAIN, "-")]
        if has_base:
            series.append((base_label.capitalize(), A.recall_curve(df["rwi_true"], df["rwi_pred_baseline"], ks),
                           C.C_BASE, "-"))
        series.append(("Random", ks / 100, C.C_RANDOM, "--"))
        fig = C.recall_curve_plot(ks, series, k_pct)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

with t_models:
    tab = A.model_table(metrics)
    if tab.empty:
        st.info("No `models` block in the metrics file.")
    else:
        st.markdown("All models, scored on the same tiles. **Spatial CV** holds out whole geographic "
                    "blocks, like predicting a region with no survey data; **random CV** splits tiles at "
                    "random. Sorted by spatial R².")
        a, b = st.columns([2, 1])
        roles = tab["role"].tolist()
        show = pd.DataFrame({
            "Model": [n + (" · main" if r == "main" else " · baseline" if r == "baseline" else "")
                      for n, r in zip(tab["name"], roles)],
            "R² spatial": tab["R² spatial"], "R² random": tab["R² random"],
            "Spearman spatial": tab["Spearman spatial"], "Spearman random": tab["Spearman random"],
            "Recall@20 spatial": tab["Bottom-20% recall spatial"],
            "Recall@20 random": tab["Bottom-20% recall random"],
        })
        num = list(show.columns[1:])
        with a:
            st.dataframe(show.style.apply(hl_for(roles), axis=1).format({c: "{:.3f}" for c in num}, na_rep="–"),
                         hide_index=True, width="stretch", height=38 + 35 * len(show))
            st.caption("Blue: main model. Orange: nightlights baseline. Recall@20: share of the truly "
                       "poorest 20% found by targeting the predicted poorest 20% (random = 0.20).")
        with b:
            fig = C.model_r2_bars(tab, main_model, base_model)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

with t_leak:
    curves = A.leakage_curves(metrics)
    tab = A.model_table(metrics)
    if not curves.empty:
        a, b = st.columns([1.5, 1])
        with a:
            fig = C.leakage_plot(curves)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        with b:
            st.markdown("**Is the model just memorising location?**")
            parts = []
            knn = curves[curves["series"] == "leakage_knn_coords"]
            ours = curves[curves["series"] == "leakage_moco_ridge"]
            if not knn.empty and (knn["block_km"] == 0).any():
                r0 = float(knn.loc[knn["block_km"] == 0, "r2"].iloc[0])
                last = knn.loc[knn["block_km"].idxmax()]
                verb = "collapses" if r0 - last["r2"] > 0.5 * max(r0, 1e-9) else "falls"
                parts.append(
                    f"Under random CV, neighbouring tiles land on both sides of the split, so a model that "
                    f"only sees coordinates looks fine (kNN on lat/lon: R² {r0:.2f}). As the held-out "
                    f"blocks grow it {verb}, to {last['r2']:.2f} at {last['block_km']:g} km.")
            if not ours.empty and (ours["block_km"] == 0).any():
                o0 = float(ours.loc[ours["block_km"] == 0, "r2"].iloc[0])
                sp = ours[ours["block_km"] > 0]["r2"]
                if not sp.empty:
                    drop = o0 - float(sp.min())
                    how = "barely moves" if drop < 0.05 else f"drops by up to {drop:.2f}"
                    parts.append(
                        f"Our image model {how}: R² {o0:.2f} under random CV and {sp.min():.2f}–{sp.max():.2f} "
                        f"for blocks of {ours[ours['block_km'] > 0]['block_km'].min():g}–"
                        f"{ours['block_km'].max():g} km, so its accuracy does not come from leaking location.")
            st.markdown(" ".join(parts) if parts else "Leakage curves found, but without a random-CV point.")
    else:
        st.info("No leakage experiments in the metrics file; showing spatial vs random CV only.")

    if not tab.empty:
        g = tab[["name", "role", "R² random", "R² spatial"]].copy()
        g["Change (spatial − random)"] = g["R² spatial"] - g["R² random"]
        groles = g["role"].tolist()
        g["name"] = [n + (" · main" if r == "main" else " · baseline" if r == "baseline" else "")
                     for n, r in zip(g["name"], groles)]
        g = g.drop(columns=["role"]).rename(columns={"name": "Model"})
        st.markdown("**Spatial vs random CV, all models.** A small change means the score holds up "
                    "on unseen regions.")
        st.dataframe(g.style.apply(hl_for(groles), axis=1)
                     .format({c: "{:+.3f}" if c.startswith("Change") else "{:.3f}"
                              for c in g.columns[1:]}, na_rep="–"),
                     hide_index=True, width="stretch")

# ------------------------------------------------------------------ pipeline figures
fig_dir = D.figures_dir(metrics)
figs = sorted(fig_dir.glob("*.png")) if fig_dir.exists() and not inp.metrics_mock else []
if figs:
    with st.expander(f"Pipeline figures ({len(figs)})"):
        preferred = [p for name in ("summary_models.png", "summary_targeting.png", "leakage_blocksize.png")
                     for p in figs if p.name == name]
        cols = st.columns(max(1, len(preferred)))
        for c, p in zip(cols, preferred):
            c.image(str(p), caption=p.stem, width="stretch")
        others = [p for p in figs if p not in preferred]
        if others:
            pick = st.selectbox("More figures", [p.name for p in others])
            st.image(str(fig_dir / pick), width="stretch")

meta = metrics.get("app_meta") or {}
st.caption(f"Inputs: `{inp.pred_path.relative_to(D.ROOT) if inp.pred_path.is_relative_to(D.ROOT) else inp.pred_path}` · "
           f"`{inp.metrics_path.relative_to(D.ROOT) if inp.metrics_path.is_relative_to(D.ROOT) else inp.metrics_path}`"
           + (f" · {meta.get('iso3')}/{meta.get('subset')}, {meta.get('n_common_tiles')} common tiles" if meta else "")
           + f" · main model `{main_model}`, baseline `{base_model}`.")
