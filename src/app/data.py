"""Input resolution and loading (no streamlit here; app.py adds caching)."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRED = "results/predictions.csv"
DEFAULT_METRICS = "results/metrics.json"
MOCK_DIR = ROOT / "data" / "mock"
MOCK_PRED = MOCK_DIR / "predictions_mock.csv"
MOCK_METRICS = MOCK_DIR / "metrics_mock.json"

REQUIRED = ["tile_id", "lat", "lon", "rwi_true", "rwi_pred"]


def parse_args(argv) -> argparse.Namespace:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--predictions", default=DEFAULT_PRED)
    p.add_argument("--metrics", default=DEFAULT_METRICS)
    args, _ = p.parse_known_args(argv)
    return args


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


@dataclass
class Inputs:
    pred_path: Path
    metrics_path: Path
    pred_mock: bool = False
    metrics_mock: bool = False
    notes: list = field(default_factory=list)

    @property
    def any_mock(self) -> bool:
        return self.pred_mock or self.metrics_mock


def resolve_inputs(pred: str, metrics: str) -> Inputs:
    pp, mp = _abs(pred), _abs(metrics)
    inp = Inputs(pp, mp)
    if not pp.exists():
        inp.notes.append(f"`{pred}` not found, using `{MOCK_PRED.relative_to(ROOT)}`.")
        inp.pred_path, inp.pred_mock = MOCK_PRED, True
    if not mp.exists():
        inp.notes.append(f"`{metrics}` not found, using `{MOCK_METRICS.relative_to(ROOT)}`.")
        inp.metrics_path, inp.metrics_mock = MOCK_METRICS, True
    return inp


def ensure_mock() -> None:
    """Regenerate the mock files if they are missing (deterministic)."""
    if not (MOCK_PRED.exists() and MOCK_METRICS.exists()):
        from src.app import make_mock
        make_mock.main()


def read_predictions(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"tile_id": str, "thumb_path": str})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    df["tile_id"] = df["tile_id"].astype(str).str.strip()
    for c in ["lat", "lon", "rwi_true", "rwi_pred"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["lat", "lon", "rwi_true", "rwi_pred"])
    df = df.drop_duplicates("tile_id").reset_index(drop=True)
    if "rwi_pred_baseline" not in df:
        df["rwi_pred_baseline"] = np.nan
    df["rwi_pred_baseline"] = pd.to_numeric(df["rwi_pred_baseline"], errors="coerce")
    if "residual" not in df:
        df["residual"] = df["rwi_pred"] - df["rwi_true"]
    if "fold_spatial" not in df:
        df["fold_spatial"] = df["fold"] if "fold" in df else -1
    if "thumb_path" not in df:
        df["thumb_path"] = ""
    df["thumb_path"] = df["thumb_path"].fillna("").astype(str)
    # percentile = share of tiles at or below this value (low = poor)
    df["pct_true"] = df["rwi_true"].rank(pct=True) * 100
    df["pct_pred"] = df["rwi_pred"].rank(pct=True) * 100
    return df


def read_metrics(path: str | Path) -> dict:
    with open(path) as f:
        m = json.load(f)
    return m if isinstance(m, dict) else {}


def thumb_file(thumb_path: str) -> Path | None:
    if not thumb_path or thumb_path.lower() in ("nan", "none"):
        return None
    p = _abs(thumb_path)
    return p if p.is_file() else None


def figures_dir(metrics: dict) -> Path:
    iso3 = (metrics.get("app_meta") or {}).get("iso3") or "NGA"
    return ROOT / "results" / str(iso3) / "figures"
