"""Path resolution + tile/embedding loading for the model agent.

Default paths come from src.common.config (docs/interfaces.md). `--root DIR` redirects
everything to a test fixture with the same layout (DIR/tiles.csv, DIR/imagery/,
DIR/features/, DIR/oof/) and disables results/metrics.json logging.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import embeddings_path, load_config, oof_path, paths


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--subset", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--backbone", default=None, help="default: config model.backbone")
    ap.add_argument("--root", default=None,
                    help="fixture dir with tiles.csv, imagery/, features/; disables metrics.json")
    ap.add_argument("--tiles", default=None, help="override tiles.csv path")


def resolve(args) -> dict:
    cfg = load_config()
    backbone = args.backbone or cfg["model"]["backbone"]
    if args.root:
        r = Path(args.root)
        p = {
            "tiles": r / "tiles.csv",
            "imagery_dir": r / "imagery",
            "manifest": r / "imagery" / "manifest.csv",
            "emb": r / "features" / f"embeddings_{backbone}.npz",
            "emb_of": lambda bb: r / "features" / f"embeddings_{bb}.npz",
            "simple_features": r / "features" / "simple_features.csv",
            "nightlights": r / "features" / "nightlights.csv",
            "oof": lambda model, cv: r / "oof" / f"{args.subset}_{model}_{cv}.csv",
            "log_metrics": False,
        }
    else:
        cp = paths(cfg)
        p = {
            "tiles": cp["tiles"],
            "imagery_dir": cp["imagery_dir"],
            "manifest": cp["manifest"],
            "emb": embeddings_path(cfg, backbone),
            "emb_of": lambda bb: embeddings_path(cfg, bb),
            "simple_features": cp["simple_features"],
            "nightlights": cp["nightlights"],
            "oof": lambda model, cv: oof_path(cfg, model, cv, args.subset),
            "log_metrics": True,
        }
    if args.tiles:
        p["tiles"] = Path(args.tiles)
    p["cfg"], p["backbone"] = cfg, backbone
    return p


def load_tiles(p: dict, subset: str) -> pd.DataFrame:
    """Tiles in the subset whose manifest has an `ok` row and whose .npy exists."""
    df = pd.read_csv(p["tiles"], dtype={"tile_id": str, "block_id": str})
    if subset == "smoke":
        df = df[df["in_smoke"].astype(str).str.lower().isin(["true", "1"])]
    man = pd.read_csv(p["manifest"], dtype={"tile_id": str})
    ok = set(man.loc[man["status"] == "ok", "tile_id"])
    df = df[df["tile_id"].isin(ok)]
    exists = df["tile_id"].map(lambda t: (p["imagery_dir"] / f"{t}.npy").exists())
    if (~exists).any():
        print(f"[warn] {(~exists).sum()} ok-manifest tiles have no .npy; skipped")
    return df[exists].reset_index(drop=True)


def load_embeddings(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    z = np.load(path, allow_pickle=False)
    extra = {k: str(z[k]) for k in z.files if k not in ("tile_id", "emb")}
    return z["tile_id"].astype(str), z["emb"].astype(np.float32), extra
