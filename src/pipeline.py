"""Integration: pick the best model, write predictions.csv for the app, add app-facing metrics.

    .venv/bin/python -m src.pipeline --subset full

Reads every OOF CSV in results/<ISO3>/oof/<subset>_*_spatial.csv, picks the main model by
spatial-CV R² (image models only) and the baseline (NTL ridge if present, else simple ridge),
then writes results/<ISO3>/predictions.csv (+ a copy at results/predictions.csv) and adds
main_model / baseline_model / models to results/metrics.json. All on a common tile set.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import shutil

import pandas as pd

from .common.config import ROOT, load_config, paths, thumb_path
from .common.cv import bottom_mask, evaluate

BASELINE_PREF = ["baseline_ntl_ridge", "baseline_simple_ridge"]


def load_oof(res_dir, subset: str) -> dict[str, dict[str, pd.DataFrame]]:
    out: dict[str, dict[str, pd.DataFrame]] = {}
    for f in sorted((res_dir / "oof").glob(f"{subset}_*.csv")):
        df = pd.read_csv(f, dtype={"tile_id": str})
        if df.empty:
            continue
        out.setdefault(df["model"].iloc[0], {})[df["cv_scheme"].iloc[0]] = df
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="full", choices=["smoke", "full"])
    ap.add_argument("--main", default=None, help="force the main model (default: best spatial R2)")
    args = ap.parse_args()
    cfg = load_config()
    P = paths(cfg)
    iso = cfg["country"]["iso3"]
    oof = load_oof(P["results"], args.subset)
    spatial = {m: d["spatial"] for m, d in oof.items() if "spatial" in d}
    if not spatial:
        raise SystemExit(f"no spatial OOF files for subset={args.subset}")

    # Common tile set across all models so comparisons are apples to apples.
    common = set.intersection(*(set(d.tile_id) for d in spatial.values()))
    print(f"models: {sorted(spatial)}; common tiles: {len(common)}")

    models = {}
    for m, d in oof.items():
        models[m] = {}
        for cv, df in d.items():
            df = df[df.tile_id.isin(common)]
            models[m][cv] = evaluate(df.rwi_true, df.rwi_pred, df.fold)

    image_models = [m for m in spatial if not m.startswith("baseline_")] or list(spatial)
    main_model = args.main or max(image_models, key=lambda m: models[m]["spatial"]["r2"])
    baseline = next((b for b in BASELINE_PREF if b in spatial), None)
    print(f"main_model={main_model} baseline_model={baseline}")

    tiles = pd.read_csv(P["tiles"], dtype={"tile_id": str})[["tile_id", "fold_spatial"]]
    pred = spatial[main_model][spatial[main_model].tile_id.isin(common)]
    pred = pred[["tile_id", "lat", "lon", "rwi_true", "rwi_pred"]].merge(tiles, on="tile_id")
    if baseline:
        b = spatial[baseline][["tile_id", "rwi_pred"]].rename(columns={"rwi_pred": "rwi_pred_baseline"})
        pred = pred.merge(b, on="tile_id", how="left")
    else:
        pred["rwi_pred_baseline"] = float("nan")
    pred["residual"] = pred.rwi_pred - pred.rwi_true
    pred["fold"] = pred.fold_spatial
    pred["is_bottom20_true"] = bottom_mask(pred.rwi_true.values)
    pred["is_bottom20_pred"] = bottom_mask(pred.rwi_pred.values)
    pred["thumb_path"] = [str(thumb_path(cfg, t).relative_to(ROOT)) for t in pred.tile_id]
    pred["model"] = main_model
    cols = ["tile_id", "lat", "lon", "rwi_true", "rwi_pred", "rwi_pred_baseline", "residual",
            "fold", "fold_spatial", "is_bottom20_true", "is_bottom20_pred", "thumb_path", "model"]
    P["predictions"].parent.mkdir(parents=True, exist_ok=True)
    pred[cols].to_csv(P["predictions"], index=False)
    shutil.copy(P["predictions"], ROOT / "results" / "predictions.csv")
    print(f"wrote {P['predictions'].relative_to(ROOT)} and results/predictions.csv ({len(pred)} rows)")

    # App-facing keys, merged into metrics.json under the same lock log_metrics uses.
    mpath = P["metrics"]
    with open(mpath.with_suffix(".lock"), "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        data = json.loads(mpath.read_text()) if mpath.exists() else {}
        data["main_model"] = main_model
        data["baseline_model"] = baseline
        data["models"] = models
        data["app_meta"] = {"iso3": iso, "subset": args.subset, "n_common_tiles": len(common),
                            "note": "metrics recomputed on the tile set common to all models"}
        mpath.write_text(json.dumps(data, indent=2, sort_keys=True))
        fcntl.flock(lf, fcntl.LOCK_UN)

    print(f"\n{'model':34s} {'cv':8s} {'R2':>6s} {'rho':>6s} {'bot20':>6s}")
    for m in sorted(models):
        for cv in ("spatial", "random"):
            if cv in models[m]:
                r = models[m][cv]
                print(f"{m:34s} {cv:8s} {r['r2']:6.3f} {r['spearman']:6.3f} {r['bottom20_recall']:6.3f}")


if __name__ == "__main__":
    main()
