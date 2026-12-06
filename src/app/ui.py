"""Light, map-first visual layer: page CSS and small HTML fragments (no streamlit import)."""
from __future__ import annotations

import html

FONT = ('-apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Helvetica Neue", '
        'Helvetica, Arial, sans-serif')
INK = "#1d1d1f"
INK2 = "#6e6e73"
INK3 = "#86868b"
HAIR = "#e5e5ea"
BG = "#f5f5f7"
ACCENT = "#0071e3"

THEME = {  # applied with streamlit.config.set_option before the first paint
    "theme.base": "light",
    "theme.primaryColor": ACCENT,
    "theme.backgroundColor": "#ffffff",
    "theme.secondaryBackgroundColor": BG,
    "theme.textColor": INK,
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@500;600&display=swap');
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp summary, .stApp h1, .stApp h2,
.stApp h3, .stMarkdown {{ font-family: {FONT}; }}
[data-testid="stIconMaterial"], .material-symbols-rounded {{ font-family: "Material Symbols Rounded" !important; }}
.stApp {{ background: #ffffff; color: {INK}; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {{ display: none !important; }}
.block-container {{ padding: 1.1rem 2rem 3rem 2rem; max-width: 100%; }}
* {{ transition: none !important; animation: none !important; }}

/* top bar */
.topbar {{ display: flex; align-items: flex-end; justify-content: space-between; gap: 2rem;
          padding: 0 0 14px 0; border-bottom: 1px solid {HAIR}; margin-bottom: 14px; }}
.stApp .topbar h1 {{ font-family: "IBM Plex Sans", "Helvetica Neue", Arial, {FONT} !important;
             font-size: 38px; font-weight: 600; letter-spacing: -0.015em; margin: 0; padding: 0;
             line-height: 1.1; color: #0b2545; }}
.topbar .sub {{ font-size: 13px; color: {INK2}; margin-top: 3px; max-width: 640px; line-height: 1.4; }}
.stats {{ display: flex; gap: 0; }}
.stat {{ padding: 0 22px; border-left: 1px solid {HAIR}; }}
.stat:first-child {{ border-left: none; }}
.stat .v {{ font-size: 24px; font-weight: 600; letter-spacing: -0.02em; color: {INK};
           font-variant-numeric: tabular-nums; line-height: 1.1; }}
.stat .l {{ font-size: 12px; color: {INK2}; margin-top: 3px; white-space: nowrap; }}
.stat .c {{ font-size: 11.5px; color: {INK3}; white-space: nowrap; }}
.mock {{ background: #fff8e6; border: 1px solid #f3dfa8; color: #7a5b00; font-size: 13px;
        padding: 8px 12px; border-radius: 8px; margin-bottom: 12px; }}

/* inspector (left panel) */
.insp-h {{ font-size: 11px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
          color: {INK3}; margin: 2px 0 6px 0; }}
.insp-title {{ font-size: 17px; font-weight: 600; color: {INK}; margin: 10px 0 0 0;
              font-variant-numeric: tabular-nums; }}
.insp-sub {{ font-size: 12.5px; color: {INK2}; margin: 2px 0 10px 0; }}
.noimg {{ aspect-ratio: 1.6; background: {BG}; border-radius: 10px; display: flex;
         align-items: center; justify-content: center; color: {INK3}; font-size: 13px; }}
[data-testid="stImage"] img {{ border-radius: 10px; }}
.rows {{ border-top: 1px solid {HAIR}; }}
.row {{ display: flex; justify-content: space-between; align-items: baseline; padding: 7px 0;
       border-bottom: 1px solid {HAIR}; font-size: 13.5px; }}
.row .k {{ color: {INK2}; }}
.row .val {{ color: {INK}; font-weight: 500; font-variant-numeric: tabular-nums; }}
.row .val.mono {{ font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: 12.5px; font-weight: 400; }}
.scale {{ margin: 12px 0 4px 0; }}
.scale .bar {{ position: relative; height: 8px; border-radius: 4px; }}
.scale .mk {{ position: absolute; top: -5px; width: 2px; height: 18px; background: {INK}; }}
.scale .mk.p {{ background: {ACCENT}; }}
.scale .ends {{ display: flex; justify-content: space-between; font-size: 11px; color: {INK3}; margin-top: 4px; }}
.keyline {{ font-size: 11.5px; color: {INK2}; margin-top: 2px; }}
.keyline i {{ display: inline-block; width: 10px; height: 2px; vertical-align: middle; margin: 0 4px 0 0; }}
.hint {{ font-size: 12px; color: {INK3}; margin-top: 8px; line-height: 1.45; }}

/* layer switch: a plain segmented control (Streamlit radio restyled) */
div[role="radiogroup"] {{ gap: 0 !important; background: {BG}; border-radius: 8px; padding: 2px;
                         display: inline-flex !important; flex-wrap: nowrap; }}
div[role="radiogroup"] > div {{ margin: 0 !important; }}
[data-testid="stRadioOption"] {{ margin: 0 !important; padding: 4px 13px !important; border-radius: 6px;
                                 cursor: pointer; }}
[data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {{ display: none !important; }}
[data-testid="stRadioOption"] p {{ font-size: 12.5px !important; color: {INK2}; white-space: nowrap; }}
[data-testid="stRadioOption"][data-selected="true"] {{ background: #fff;
    box-shadow: 0 0 0 .5px rgba(0,0,0,.08), 0 1px 2px rgba(0,0,0,.10); }}
[data-testid="stRadioOption"][data-selected="true"] p {{ color: {INK}; font-weight: 500; }}
.mapnote {{ font-size: 12px; color: {INK3}; margin-top: 6px; }}
iframe {{ border-radius: 12px; border: 1px solid {HAIR} !important; }}

/* sections */
.stTabs [data-baseweb="tab-list"] {{ gap: 26px; border-bottom: 1px solid {HAIR}; }}
.stTabs [data-baseweb="tab"] {{ padding: 10px 0; background: transparent; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 14px; color: {INK2}; }}
.stTabs [aria-selected="true"] p {{ color: {INK}; font-weight: 600; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {INK}; height: 2px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}
.lead {{ font-size: 17px; line-height: 1.45; color: {INK}; margin: 10px 0 4px 0; max-width: 900px; }}
.lead b {{ font-weight: 600; }}
.fine {{ font-size: 12.5px; color: {INK2}; line-height: 1.5; max-width: 900px; }}
.sec-h {{ font-size: 13px; font-weight: 600; color: {INK}; margin: 18px 0 6px 0; }}
[data-testid="stDataFrame"] {{ border: 1px solid {HAIR}; border-radius: 10px; }}
[data-testid="stExpander"] details {{ border: 1px solid {HAIR}; border-radius: 10px; }}
[data-testid="stSlider"] label p {{ font-size: 13px; color: {INK2}; }}
</style>
"""


def esc(s) -> str:
    return html.escape(str(s))


def topbar(title: str, subtitle: str, stats: list[tuple[str, str, str]]) -> str:
    """stats: (value, label, comparison line)."""
    cells = "".join(
        f'<div class="stat"><div class="v">{esc(v)}</div><div class="l">{esc(lab)}</div>'
        f'<div class="c">{esc(c)}</div></div>' for v, lab, c in stats)
    return (f'<div class="topbar"><div><h1>{esc(title)}</h1><div class="sub">{subtitle}</div></div>'
            f'<div class="stats">{cells}</div></div>')


def rows(items: list[tuple[str, str]], mono_keys=()) -> str:
    out = "".join(
        f'<div class="row"><span class="k">{esc(k)}</span>'
        f'<span class="val{" mono" if k in mono_keys else ""}">{esc(v)}</span></div>' for k, v in items)
    return f'<div class="rows">{out}</div>'


def position_scale(gradient_css: str, lo: float, hi: float, true_v: float, pred_v: float) -> str:
    """Where this tile sits on the shared colour scale: black tick = true, blue tick = predicted."""
    def pos(v):
        return max(0.0, min(100.0, (v - lo) / (hi - lo) * 100)) if hi > lo else 50.0
    return (f'<div class="scale"><div class="bar" style="background:{gradient_css}">'
            f'<div class="mk" style="left:calc({pos(true_v):.1f}% - 1px)"></div>'
            f'<div class="mk p" style="left:calc({pos(pred_v):.1f}% - 1px)"></div></div>'
            f'<div class="ends"><span>poorer {lo:+.2f}</span><span>richer {hi:+.2f}</span></div>'
            f'<div class="keyline"><i style="background:{INK}"></i>true&nbsp;&nbsp;&nbsp;'
            f'<i style="background:{ACCENT}"></i>predicted</div></div>')
