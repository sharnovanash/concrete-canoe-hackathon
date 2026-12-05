"""Path helpers for baseline/eval scripts, with an optional --root override for testing.

All paths come from src.common.config; with --root they are rebased from the repo ROOT onto
an alternative directory (e.g. a synthetic fixture), and metrics.json is redirected there too,
so tests never touch the real data/ or results/metrics.json.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.common import config as C
from src.common import metrics as M


def _rebase(p: Path, root: Path | None) -> Path:
    return p if root is None else Path(root) / p.relative_to(C.ROOT)


def setup(root: str | None, config: str | None = None):
    """Returns (cfg, paths, root). Redirects metrics.json if root is given."""
    cfg = C.load_config(config) if config else C.load_config()
    root = Path(root).resolve() if root else None
    if root is not None:
        M.METRICS = _rebase(M.METRICS, root)
    p = {k: _rebase(v, root) for k, v in C.paths(cfg).items()}
    return cfg, p, root


def image_path(cfg, tile_id, root):
    return _rebase(C.image_path(cfg, tile_id), root)


def oof_path(cfg, model, cv, subset, root):
    return _rebase(C.oof_path(cfg, model, cv, subset), root)


def load_tiles(p: dict, subset: str, require_imagery: bool = True) -> pd.DataFrame:
    """tiles.csv restricted to subset and (if require_imagery) to tiles with a manifest 'ok' row."""
    tiles = pd.read_csv(p["tiles"], dtype={"tile_id": str, "block_id": str})
    if subset == "smoke":
        tiles = tiles[tiles["in_smoke"].astype(str).str.lower() == "true"]
    if not require_imagery:
        return tiles.reset_index(drop=True)
    man = pd.read_csv(p["manifest"], dtype={"tile_id": str})
    ok = set(man.loc[man["status"] == "ok", "tile_id"])
    return tiles[tiles["tile_id"].isin(ok)].reset_index(drop=True)
