"""PovertyLens: seeing wealth from orbit (Nigeria). Streamlit demo on the pipeline's real outputs.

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
from streamlit import config as st_config
from streamlit_folium import st_folium

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.app import analysis as A  # noqa: E402
from src.app import charts as C  # noqa: E402
from src.app import data as D  # noqa: E402
from src.app import ui as U  # noqa: E402
from src.app.geo import nearest_tile, quadkey_bounds, tiles_geojson  # noqa: E402
from src.app.legend import HtmlLegend, ZoomControl  # noqa: E402

TITLE = "PovertyLens"
TAGLINE = "Seeing wealth from orbit: Nigeria"
st.set_page_config(page_title=f"{TITLE}: Nigeria", layout="wide", initial_sidebar_state="collapsed")

# Force the light theme from inside the app (no config file needed); one rerun on first load.
if any(st_config.get_option(k) != v for k, v in U.THEME.items()):
    for k, v in U.THEME.items():
        st_config.set_option(k, v)
    st.rerun()
st.markdown(U.CSS, unsafe_allow_html=True)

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
    "Predicted": "rwi_pred",
    "True": "rwi_true",
    "Nightlights baseline": "rwi_pred_baseline",
    "Error": "residual",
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

# ------------------------------------------------------------------ top bar
if inp.any_mock:
    st.markdown('<div class="mock"><b>MOCK DATA</b> · synthetic tiles and metrics for a dry run, '
                'not results. ' + U.esc(" ".join(inp.notes)).replace("`", "") + "</div>",
                unsafe_allow_html=True)

rec20_main = A.bottom_k_recall(df["rwi_true"], df["rwi_pred"], 0.20)
rec20_base = A.bottom_k_recall(df["rwi_true"], df["rwi_pred_baseline"], 0.20) if has_base else None
r2_main, r2_base = main_sp.get("r2"), base_sp.get("r2")
stats = [
    (f"{len(df):,}", "tiles of ~2.4 km", "predicted out-of-fold"),
    ("n/a" if r2_main is None else f"{r2_main:.2f}", "R², spatial cross-validation",
     "" if r2_base is None else f"{base_label} alone: {r2_base:.2f}"),
    (f"{rec20_main * 100:.0f}%", "of the poorest 20% reached",
     (f"{base_label}: {rec20_base * 100:.0f}% · " if rec20_base is not None else "") + "random: 20%"),
]
st.markdown(U.topbar(
    TITLE,
    f"<b>{TAGLINE}.</b> The Relative Wealth Index (RWI) ranks every ~2.4 km area by how wealthy it is compared with "
    "the rest of the country. We estimate it from Sentinel-2 satellite images alone.",
    stats), unsafe_allow_html=True)

# ------------------------------------------------------------------ inspector + map
panel, mapcol = st.columns([1, 2.9], gap="large")

with mapcol:
    layer_opts = [k for k, c in LAYERS.items() if c != "rwi_pred_baseline" or has_base]
    layer = st.radio("Colour tiles by", layer_opts, horizontal=True, label_visibility="collapsed")
    col = LAYERS[layer]
    sc = scales(*PKEY)
    if col == "residual":
        lim, cmap = sc["resid"], C.RESID_CMAP
        lg = C.legend_html("Error: predicted − true", -lim, lim, cmap, "too poor", "too rich")
        note = "Orange: the model thinks the area is poorer than it is. Purple: richer than it is."
    else:
        lim, cmap = sc["wealth"], C.WEALTH_CMAP
        lg = C.legend_html(f"{layer} wealth (RWI)", -lim, lim, cmap, "poorer", "richer")
        note = (f"True, predicted and baseline share one scale (±{lim:.2f}, clipped at the 98th "
                "percentile), so they can be compared directly.")

    gj = layer_geojson(*PKEY, col)
    m = folium.Map(location=[9.1, 8.3], zoom_start=6, tiles=None, prefer_canvas=True,
                   control_scale=True, scroll_wheel_zoom=False, zoom_control=False)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, HERE, Garmin, © OpenStreetMap contributors", name="Light gray", max_zoom=16).add_to(m)
    folium.GeoJson(
        gj, name=layer,
        style_function=lambda f: {"fillColor": f["properties"]["c"], "color": f["properties"]["c"],
                                  "weight": 2.5, "fillOpacity": 0.92},
        highlight_function=lambda f: {"weight": 4, "color": "#1d1d1f"},
        tooltip=folium.GeoJsonTooltip(fields=["true", "pred", "base"],
                                      aliases=["True", "Predicted", base_label.capitalize()],
                                      style="font-family:-apple-system,Helvetica Neue,Arial;font-size:12px;"
                                            "border:none;border-radius:8px;box-shadow:0 2px 10px rgba(0,0,0,.15);"),
    ).add_to(m)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
        attr="Esri", name="Labels", overlay=True, max_zoom=16).add_to(m)
    HtmlLegend(lg, position="bottomright").add_to(m)
    m.get_root().header.add_child(folium.Element(
        "<style>.leaflet-container{font-family:-apple-system,BlinkMacSystemFont,'Helvetica Neue',Arial,sans-serif;"
        "background:#f2f2f2}.leaflet-control-attribution{font-size:10px!important;color:#86868b}"
        ".leaflet-control-attribution a{color:#86868b}.leaflet-control-scale-line{font-size:10px;"
        "border-color:#86868b;color:#6e6e73;background:rgba(255,255,255,.7)}"
        ".leaflet-bar a{color:#1d1d1f}.leaflet-bar{border:none!important;"
        "box-shadow:0 0 0 .5px rgba(0,0,0,.12),0 2px 8px rgba(0,0,0,.08)!important;border-radius:8px!important}"
        ".leaflet-bar a:first-child{border-radius:8px 8px 0 0!important}"
        ".leaflet-bar a:last-child{border-radius:0 0 8px 8px!important}</style>"))
    ZoomControl("topright").add_to(m)

    # selection marker lives in its own feature group so the map does not re-render on click
    fg = folium.FeatureGroup(name="selection")
    sel = st.session_state.get("sel_tile")
    if sel is not None and sel in set(df["tile_id"]):
        s, w, n, e = quadkey_bounds(sel)
        folium.Rectangle([[s, w], [n, e]], color="#1d1d1f", weight=2.5, fill=False).add_to(fg)
        folium.CircleMarker([(s + n) / 2, (w + e) / 2], radius=13, color=U.ACCENT, weight=2.5,
                            fill=True, fill_color=U.ACCENT, fill_opacity=0.12).add_to(fg)

    out = st_folium(m, height=560, use_container_width=True, key="map", feature_group_to_add=fg,
                    returned_objects=["last_object_clicked", "last_clicked"])
    st.markdown(f'<div class="mapnote">{U.esc(note)} Click anywhere to inspect the nearest tile.</div>',
                unsafe_allow_html=True)

    # st_folium keeps returning the *previous* value of whichever click type did not just
    # happen (e.g. a stale last_object_clicked after you click empty map), so act on the
    # one that changed since the last run rather than always preferring object clicks.
    def _pt(v):
        if v and v.get("lat") is not None and v.get("lng") is not None:
            return (round(float(v["lat"]), 6), round(float(v["lng"]), 6))
        return None

    out = out or {}
    seen = st.session_state.setdefault("seen_clicks", {})
    new_pt = None
    for src in ("last_object_clicked", "last_clicked"):
        pt = _pt(out.get(src))
        if pt is not None and seen.get(src) != pt:
            seen[src] = pt
            new_pt = pt
    if new_pt is not None:
        i, dist = nearest_tile(df["lat"], df["lon"], new_pt[0], new_pt[1])
        if df.at[i, "tile_id"] != st.session_state.get("sel_tile"):
            st.session_state["sel_tile"] = df.at[i, "tile_id"]
            st.session_state["sel_dist"] = dist
            st.rerun()


def ordinal(p: float) -> str:
    n = min(100, max(1, int(round(p))))
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


with panel:
    sel = st.session_state.get("sel_tile")
    if sel is None or sel not in set(df["tile_id"]):
        sel = df.at[int(df["rwi_true"].idxmin()), "tile_id"]
        hint = "Showing the poorest tile. Click the map to choose another."
    else:
        d = st.session_state.get("sel_dist")
        hint = f"Nearest tile to where you clicked, {d:.1f} km away." if d and d > 1.8 else ""
    r = df.loc[df["tile_id"] == sel].iloc[0]

    st.markdown('<div class="insp-h">Selected tile</div>', unsafe_allow_html=True)
    img_path = D.thumb_file(r["thumb_path"])
    shown = False
    if img_path is not None:
        try:
            st.image(Image.open(img_path), width="stretch")
            shown = True
        except Exception:  # noqa: BLE001
            shown = False
    if not shown:
        st.markdown('<div class="noimg">No image for this tile</div>', unsafe_allow_html=True)

    ns = "N" if r["lat"] >= 0 else "S"
    ew = "E" if r["lon"] >= 0 else "W"
    poorer_than = 100 - r["pct_true"]
    st.markdown(
        f'<div class="insp-title">{abs(r["lat"]):.4f}° {ns}, {abs(r["lon"]):.4f}° {ew}</div>'
        f'<div class="insp-sub">Poorer than {poorer_than:.0f}% of the {len(df):,} tiles</div>',
        unsafe_allow_html=True)
    st.markdown(U.position_scale(C.gradient_css(C.WEALTH_CMAP), -sc["wealth"], sc["wealth"],
                                 r["rwi_true"], r["rwi_pred"]), unsafe_allow_html=True)
    fold = r["fold_spatial"]
    st.markdown(U.rows([
        ("True RWI", f"{r['rwi_true']:+.2f}"),
        ("Predicted RWI", f"{r['rwi_pred']:+.2f}"),
        (f"{base_label.capitalize()} baseline",
         "n/a" if pd.isna(r["rwi_pred_baseline"]) else f"{r['rwi_pred_baseline']:+.2f}"),
        ("Error (pred − true)", f"{r['rwi_pred'] - r['rwi_true']:+.2f}"),
        ("Percentile, true", ordinal(r["pct_true"])),
        ("Percentile, predicted", ordinal(r["pct_pred"])),
        ("Spatial CV fold", "n/a" if pd.isna(fold) else f"{int(fold)}"),
        ("Quadkey", sel),
    ], mono_keys=("Quadkey",)), unsafe_allow_html=True)
    st.markdown(f'<div class="hint">{U.esc(hint)} The prediction comes from a model that never saw '
                "this tile's fold. Percentile counts tiles at or below this one (low = poorer).</div>",
                unsafe_allow_html=True)

st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ sections
def show_fig(fig) -> None:
    """Render at a fixed ~100 px per figure-inch so every chart has the same text size."""
    st.pyplot(fig, width=int(fig.get_figwidth() * 100))
    plt.close(fig)


def hl_for(roles):
    def hl(row):
        role = roles[row.name]
        bg = "#eaf2fd" if role == "main" else "#fdf1e2" if role == "baseline" else ""
        return [f"background-color: {bg}; font-weight: 600" if bg else ""] * len(row)
    return hl


def tagged(names, roles):
    return [n + (" · main" if r == "main" else " · baseline" if r == "baseline" else "")
            for n, r in zip(names, roles)]


t_target, t_models, t_leak = st.tabs(["Targeting", "Models", "Leakage test"])

with t_target:
    k_pct = st.slider("Budget: share of tiles we can target", 5, 50, 20, 1, format="%d%%")
    k = k_pct / 100
    n_true = int(round(k * len(df)))
    rm = A.bottom_k_recall(df["rwi_true"], df["rwi_pred"], k)
    rb = A.bottom_k_recall(df["rwi_true"], df["rwi_pred_baseline"], k) if has_base else np.nan
    labels, vals, cols = ["Our image model"], [rm], [C.C_MAIN]
    if has_base:
        labels.append(f"{base_label.capitalize()} baseline")
        vals.append(rb)
        cols.append(C.C_BASE)
    labels.append("Random")
    vals.append(k)
    cols.append(C.C_RANDOM)

    lead = (f"Targeting the poorest {k_pct}% by our predictions reaches <b>{rm * 100:.0f}%</b> of the "
            "truly poorest tiles")
    lead += f", vs <b>{rb * 100:.0f}%</b> with {base_label}" if has_base else ""
    lead += f" and <b>{k_pct}%</b> at random."
    st.markdown(f'<div class="lead">{lead}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="fine">Of the {n_true:,} truly poorest tiles, our targeting finds '
        f"{int(round(rm * n_true)):,}"
        + (f", {base_label} finds {int(round(rb * n_true)):,}" if has_base else "")
        + f" and chance finds about {int(round(k * n_true)):,}. Recall = overlap between the true and "
          "targeted sets ÷ size of the true set, computed live from the predictions.</div>",
        unsafe_allow_html=True)
    a, b = st.columns(2, gap="large")
    with a:
        fig = C.recall_bars(labels, vals, cols, k_pct)
        show_fig(fig)
    with b:
        ks = np.arange(5, 51)
        series = [("Our image model", A.recall_curve(df["rwi_true"], df["rwi_pred"], ks), C.C_MAIN, "-")]
        if has_base:
            series.append((f"{base_label.capitalize()} baseline",
                           A.recall_curve(df["rwi_true"], df["rwi_pred_baseline"], ks), C.C_BASE, "-"))
        series.append(("Random", ks / 100, C.C_RANDOM, "--"))
        fig = C.recall_curve_plot(ks, series, k_pct)
        show_fig(fig)

with t_models:
    tab = A.model_table(metrics)
    if tab.empty:
        st.info("No `models` block in the metrics file.")
    else:
        st.markdown('<div class="fine" style="margin:12px 0 10px 0">Every model scored on the same tiles. '
                    "<b>Spatial</b> cross-validation holds out whole geographic blocks, like predicting a "
                    "region with no survey data; <b>random</b> splits tiles at random. Sorted by spatial R².</div>",
                    unsafe_allow_html=True)
        a, b = st.columns([2, 1], gap="large")
        roles = tab["role"].tolist()
        show = pd.DataFrame({
            "Model": tagged(tab["name"], roles),
            "R² spatial": tab["R² spatial"], "R² random": tab["R² random"],
            "Spearman spatial": tab["Spearman spatial"], "Spearman random": tab["Spearman random"],
            "Recall@20 spatial": tab["Bottom-20% recall spatial"],
            "Recall@20 random": tab["Bottom-20% recall random"],
        })
        num = list(show.columns[1:])
        with a:
            st.dataframe(show.style.apply(hl_for(roles), axis=1).format({c: "{:.3f}" for c in num}, na_rep="–"),
                         hide_index=True, width="stretch", height=38 + 35 * len(show))
            st.markdown('<div class="fine">Recall@20: share of the truly poorest 20% found by targeting the '
                        "predicted poorest 20% (random = 0.20).</div>", unsafe_allow_html=True)
        with b:
            fig = C.model_r2_bars(tab, main_model, base_model)
            show_fig(fig)

with t_leak:
    curves = A.leakage_curves(metrics)
    tab = A.model_table(metrics)
    if not curves.empty:
        a, b = st.columns([1.5, 1], gap="large")
        with a:
            fig = C.leakage_plot(curves)
            show_fig(fig)
        with b:
            parts = []
            knn = curves[curves["series"] == "leakage_knn_coords"]
            ours = curves[curves["series"] == "leakage_moco_ridge"]
            if not knn.empty and (knn["block_km"] == 0).any():
                r0 = float(knn.loc[knn["block_km"] == 0, "r2"].iloc[0])
                last = knn.loc[knn["block_km"].idxmax()]
                verb = "collapses" if r0 - last["r2"] > 0.5 * max(r0, 1e-9) else "falls"
                parts.append(
                    f"Under random cross-validation, neighbouring tiles land on both sides of the split, so "
                    f"a model that only sees coordinates looks fine: kNN on lat/lon scores R² {r0:.2f}. As the "
                    f"held-out blocks grow it {verb}, to {last['r2']:.2f} at {last['block_km']:g} km.")
            if not ours.empty and (ours["block_km"] == 0).any():
                o0 = float(ours.loc[ours["block_km"] == 0, "r2"].iloc[0])
                spv = ours[ours["block_km"] > 0]
                if not spv.empty:
                    drop = o0 - float(spv["r2"].min())
                    how = "barely moves" if drop < 0.05 else f"drops by up to {drop:.2f}"
                    parts.append(
                        f"Our image model {how}: R² {o0:.2f} under random splits and "
                        f"{spv['r2'].min():.2f}–{spv['r2'].max():.2f} for blocks of "
                        f"{spv['block_km'].min():g}–{spv['block_km'].max():g} km. Its accuracy does not come "
                        "from leaking location.")
            body = "".join(f"<p>{p}</p>" for p in parts) or "<p>Leakage curves found, but without a random-split point.</p>"
            st.markdown('<div class="sec-h">Is the model just memorising location?</div>'
                        f'<div class="fine" style="font-size:14px;color:#1d1d1f">{body}</div>',
                        unsafe_allow_html=True)
    else:
        st.markdown('<div class="fine" style="margin-top:12px">No leakage experiments in the metrics file; '
                    "showing spatial vs random cross-validation only.</div>", unsafe_allow_html=True)

    if not tab.empty:
        groles = tab["role"].tolist()
        g = pd.DataFrame({"Model": tagged(tab["name"], groles), "R² random": tab["R² random"],
                          "R² spatial": tab["R² spatial"]})
        g["Change"] = g["R² spatial"] - g["R² random"]
        st.markdown('<div class="sec-h">Spatial vs random cross-validation, all models</div>'
                    '<div class="fine" style="margin-bottom:8px">A small change means the score holds up on '
                    "regions the model has never seen.</div>", unsafe_allow_html=True)
        st.dataframe(g.style.apply(hl_for(groles), axis=1)
                     .format({"R² random": "{:.3f}", "R² spatial": "{:.3f}", "Change": "{:+.3f}"}, na_rep="–"),
                     hide_index=True, width="stretch")

# ------------------------------------------------------------------ pipeline figures
fig_dir = D.figures_dir(metrics)
figs = sorted(fig_dir.glob("*.png")) if fig_dir.exists() and not inp.metrics_mock else []
if figs:
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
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


def _rel(p: Path) -> str:
    return str(p.relative_to(D.ROOT)) if p.is_relative_to(D.ROOT) else str(p)


meta = metrics.get("app_meta") or {}
st.markdown(
    f'<div class="fine" style="margin-top:20px;color:#86868b">Data: {U.esc(_rel(inp.pred_path))}, '
    f"{U.esc(_rel(inp.metrics_path))}"
    + (f" · {U.esc(meta.get('iso3'))}/{U.esc(meta.get('subset'))}, {U.esc(meta.get('n_common_tiles'))} common tiles"
       if meta else "")
    + f" · main model {U.esc(main_model)}, baseline {U.esc(base_model)}.</div>",
    unsafe_allow_html=True)
