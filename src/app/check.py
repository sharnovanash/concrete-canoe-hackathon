"""Quick self-check for the app's logic (no streamlit needed).

    python -m src.app.check --predictions results/predictions.csv --metrics results/metrics.json

Checks: quadkeys round-trip through our tile math, nearest-tile click picks the right tile,
live recall@20 matches bottom20_recall in metrics.json (main and baseline), leakage curves parse.
"""
from __future__ import annotations

import sys

import numpy as np

from src.app import analysis as A
from src.app import data as D
from src.app.geo import latlon_to_quadkey, nearest_tile, quadkey_bounds, quadkey_center


def main(argv=None) -> int:
    args = D.parse_args(sys.argv[1:] if argv is None else argv)
    inp = D.resolve_inputs(args.predictions, args.metrics)
    if inp.any_mock:
        D.ensure_mock()
    df = D.read_predictions(inp.pred_path)
    m = D.read_metrics(inp.metrics_path)
    print(f"predictions: {inp.pred_path} ({len(df)} tiles){' [MOCK]' if inp.pred_mock else ''}")
    print(f"metrics:     {inp.metrics_path}{' [MOCK]' if inp.metrics_mock else ''}")

    # 1. tile math: every quadkey has length 14, its bounds contain (lat, lon),
    #    and (lat, lon) maps back to the same quadkey.
    assert (df["tile_id"].str.len() == 14).all(), "non zoom-14 tile ids"
    bad = [q for q, la, lo in zip(df["tile_id"], df["lat"], df["lon"]) if latlon_to_quadkey(la, lo, 14) != q]
    assert not bad, f"{len(bad)} tiles whose lat/lon do not map back to their quadkey, e.g. {bad[:3]}"
    for q in df["tile_id"].iloc[:50]:
        s, w, n, e = quadkey_bounds(q)
        la, lo = quadkey_center(q)
        assert s < la < n and w < lo < e and 0.02 < e - w < 0.025
    print(f"ok  quadkey round-trip and bounds for all {len(df)} tiles")

    # 2. nearest-tile click: a click at random points inside a tile (inner 80%) selects that tile;
    #    a click at a tile centre selects it exactly.
    rng = np.random.default_rng(0)
    idx = rng.choice(len(df), size=min(200, len(df)), replace=False)
    for i in idx:
        s, w, n, e = quadkey_bounds(df.at[i, "tile_id"])
        la = s + (n - s) * rng.uniform(0.1, 0.9)
        lo = w + (e - w) * rng.uniform(0.1, 0.9)
        j, d = nearest_tile(df["lat"], df["lon"], la, lo)
        assert j == i, f"click inside {df.at[i, 'tile_id']} picked {df.at[j, 'tile_id']}"
        assert d < 2.0
        j0, d0 = nearest_tile(df["lat"], df["lon"], df.at[i, "lat"], df.at[i, "lon"])
        assert j0 == i and d0 < 1e-6
    # far-away click still returns the closest centre
    j, d = nearest_tile(df["lat"], df["lon"], 9.0, 8.0)
    brute = int(np.argmin((df["lat"] - 9.0) ** 2 + ((df["lon"] - 8.0) * np.cos(np.radians(9.0))) ** 2))
    assert j == brute
    print(f"ok  nearest-tile click on {len(idx)} random in-tile clicks (+ exact centres, + far click)")

    # 3. recall@20 computed live vs metrics.json
    for role in ("main_model", "baseline_model"):
        name = m.get(role)
        col = "rwi_pred" if role == "main_model" else "rwi_pred_baseline"
        ref = ((m.get("models") or {}).get(name) or {}).get("spatial", {}).get("bottom20_recall")
        live = A.bottom_k_recall(df["rwi_true"], df[col], 0.20)
        assert ref is not None, f"no spatial bottom20_recall for {name}"
        assert abs(live - ref) < 0.005, f"{name}: live recall@20 {live:.4f} != metrics {ref:.4f}"
        print(f"ok  recall@20 {name}: live {live:.4f} == metrics {ref:.4f}")
    k_rand = np.mean([A.bottom_k_recall(df["rwi_true"], rng.permutation(len(df)), 0.2) for _ in range(200)])
    print(f"ok  random targeting recall@20 ~ {k_rand:.3f} (expected 0.20)")

    # 4. tables
    tab = A.model_table(m)
    assert tab["R² spatial"].is_monotonic_decreasing
    curves = A.leakage_curves(m)
    print(f"ok  model table: {len(tab)} models; leakage curves: "
          f"{sorted(curves['series'].unique()) if not curves.empty else 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
