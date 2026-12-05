"""Download progress from the imagery manifest.

Usage: .venv/bin/python -m src.data.status [--subset full|smoke] [--window-min 10]
"""
from __future__ import annotations

import argparse
import os
import time

import pandas as pd

from src.common.config import load_config, paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["smoke", "full"], default="full")
    ap.add_argument("--window-min", type=float, default=10.0, help="rate window (minutes of manifest mtime history)")
    args = ap.parse_args()
    cfg = load_config()
    p = paths(cfg)
    tiles = pd.read_csv(p["tiles"], dtype={"tile_id": str})
    if args.subset == "smoke":
        tiles = tiles[tiles["in_smoke"].astype(bool)]
    target = set(tiles["tile_id"])
    if not p["manifest"].exists():
        print(f"no manifest yet ({p['manifest']}); 0/{len(target)}")
        return
    m = pd.read_csv(p["manifest"], dtype={"tile_id": str})
    m = m[m["tile_id"].isin(target)]
    ok = set(m.loc[m.status == "ok", "tile_id"])
    last = m.drop_duplicates("tile_id", keep="last").set_index("tile_id")
    # final status per tile: ok if any ok row, else last row's status
    status = last["status"].where(~last.index.isin(ok), "ok")
    counts = status.value_counts().to_dict()
    n_ok = len(ok)
    remaining = len(target) - n_ok
    print(f"subset={args.subset} target={len(target)} ok={n_ok} failed={counts.get('failed', 0)} "
          f"no_scenes={counts.get('no_scenes', 0)} remaining={remaining} ({100*n_ok/len(target):.1f}% ok)")

    okrows = m[m.status == "ok"]
    if len(okrows):
        mb = okrows["bytes_downloaded"].astype(float)
        print(f"bytes/tile mean={mb.mean()/1e6:.2f} MB  total={mb.sum()/1e9:.2f} GB  "
              f"projected full={mb.mean()*len(target)/1e9:.2f} GB  "
              f"valid_frac median={okrows.valid_frac.median():.3f} (<0.9: {(okrows.valid_frac < 0.9).mean():.1%})")

    # throughput: rows appended during the run; estimate from file timestamps of written .npy files
    npys = [p["imagery_dir"] / f"{t}.npy" for t in ok]
    mt = sorted(os.path.getmtime(f) for f in npys if f.exists())
    now = time.time()
    if len(mt) >= 2:
        recent = [t for t in mt if t >= now - args.window_min * 60]
        if len(recent) >= 2:
            rate = (len(recent) - 1) / max((recent[-1] - recent[0]) / 60, 1e-6)
        else:
            rate = (len(mt) - 1) / max((mt[-1] - mt[0]) / 60, 1e-6)
        eta = remaining / rate if rate > 0 else float("inf")
        print(f"rate={rate:.1f} tiles/min (last {args.window_min:g} min)  ETA={eta:.0f} min ({eta/60:.1f} h)  "
              f"last write {(now - mt[-1]):.0f}s ago")
    errs = m.loc[(m.status == "failed") & ~m.tile_id.isin(ok), "error"].astype(str).str[:80]
    if len(errs):
        print("top errors:")
        print(errs.value_counts().head(5).to_string())


if __name__ == "__main__":
    main()
