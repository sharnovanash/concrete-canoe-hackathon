"""Config loading and canonical paths. Owned by the main agent."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def paths(cfg: dict) -> dict[str, Path]:
    """All shared file locations. See docs/interfaces.md for schemas."""
    iso = cfg["country"]["iso3"]
    d = ROOT / "data" / iso
    r = ROOT / "results" / iso
    p = {
        "data": d,
        "rwi_raw": d / "raw" / "rwi.csv",
        "tiles": d / "tiles.csv",
        "imagery_dir": d / "imagery",
        "manifest": d / "imagery" / "manifest.csv",
        "thumbs_dir": d / "thumbs",
        "features_dir": d / "features",
        "simple_features": d / "features" / "simple_features.csv",
        "nightlights": d / "features" / "nightlights.csv",
        "results": r,
        "figures": r / "figures",
        "predictions": r / "predictions.csv",
        "metrics": ROOT / "results" / "metrics.json",
        "mock_predictions": ROOT / "data" / "mock" / "predictions.csv",
    }
    return p


def image_path(cfg: dict, tile_id: str) -> Path:
    return paths(cfg)["imagery_dir"] / f"{tile_id}.npy"


def thumb_path(cfg: dict, tile_id: str) -> Path:
    return paths(cfg)["thumbs_dir"] / f"{tile_id}.png"


def embeddings_path(cfg: dict, backbone: str) -> Path:
    return paths(cfg)["features_dir"] / f"embeddings_{backbone}.npz"


def oof_path(cfg: dict, model: str, cv_scheme: str, subset: str) -> Path:
    return paths(cfg)["results"] / "oof" / f"{subset}_{model}_{cv_scheme}.csv"
