# Shared interfaces — AUTHORITATIVE (owned by the main agent; nobody else edits this file,
# config.yaml, requirements.txt, README.md or src/common/*)

Python: always `.venv/bin/python`, from the repo root, modules as `python -m src.<pkg>.<mod>`.
Config: `config.yaml` (nested: `country.*`, `sampling.*`, `imagery.*`, `cv.*`, `model.*`), loaded via
`src.common.config.load_config()`. Paths come **only** from `src.common.config.paths(cfg)` /
`image_path` / `thumb_path` / `embeddings_path` / `oof_path`. Everything is namespaced under
`data/<ISO3>/` and `results/<ISO3>/` so another country never clobbers Nigeria.
Seeds: `cfg["seed"]` (=42) via `src.common.config.set_seed`.
Every pipeline script takes `--subset {smoke,full}` (smoke = rows with `in_smoke == True`) and only
uses tiles whose manifest `status == "ok"`.

## Ownership
| Owner | Files |
|---|---|
| main | `config.yaml`, `src/common/*`, `docs/*`, `README.md`, `requirements.txt`, `src/pipeline.py`, `results/predictions.csv`, `results/<ISO3>/predictions.csv`; `results/metrics.json` is written only via `src.common.metrics.log_metrics` |
| data agent | `src/data/*`, `data/<ISO3>/raw/`, `data/<ISO3>/tiles.csv`, `data/<ISO3>/imagery/`, `data/<ISO3>/thumbs/` |
| baseline agent | `src/baseline/*`, `src/nightlights/*`, `src/eval/*` (plots), `data/<ISO3>/features/simple_features.csv`, `data/<ISO3>/features/nightlights.csv` |
| model agent | `src/model/*`, `data/<ISO3>/features/embeddings_*.npz` |
| friend's Claude (branch `friend/app-ntl`) | `app.py`, `src/app/**`, `data/mock/**` only (the app). Nightlights is NOT theirs. |
OOF CSVs and figures under `results/<ISO3>/` are written by whichever agent trains/plots that model.

## IDs and geometry
- `tile_id`: Bing quadkey string, zoom 14. Meta's per-country CSV has **no** quadkey column, so the
  data agent derives it from lat/lon (points are exact tile centres). **Always read as `str`**.
- `lat`, `lon`: tile centre (WGS84). Tile bounds: standard Bing tile math from the quadkey (~2.4 km).

## `data/<ISO3>/raw/rwi.csv` — raw HDX download, untouched (`latitude, longitude, rwi, error`).

## `data/<ISO3>/tiles.csv` (data agent)
`tile_id, lat, lon, rwi, rwi_error, rwi_stratum, in_smoke, block_id, fold_spatial, fold_random`
- `rwi_stratum`: RWI quantile bin used for stratified sampling; `in_smoke`: bool, stratified 200-tile subset of the sample.
- Folds computed **once** by `src.common.cv.assign_folds(df, n_folds, block_km, seed)` on the full
  sample: `fold_spatial` puts whole ~50 km blocks in one fold (size-balanced); `fold_random` is random.
  Models use these columns and never re-split.

## Imagery (data agent)
- `data/<ISO3>/imagery/<tile_id>.npy`: `uint16`, `(5, 224, 224)`, bands `B02,B03,B04,B08,B11`
  (`src.common.imagery.BANDS`), surface reflectance × 10000 with the BOA offset removed for
  processing baseline ≥ 04.00, 10 m, centred on the tile. Per-pixel median over SCL-clear
  observations from ≤ `max_scenes` least-cloudy scenes with `eo:cloud_cover < max_cloud` in `year`.
  B11 (20 m) is resampled to 10 m. Pixels with no clear observation are 0 in every band.
- `data/<ISO3>/thumbs/<tile_id>.png`: `src.common.imagery.to_rgb_uint8(arr)`, 224×224 RGB.
- `data/<ISO3>/imagery/manifest.csv` (append-only, resumable):
  `tile_id, status(ok|no_scenes|failed), n_scenes, valid_frac, bytes_downloaded, seconds, error`

## Features
- `data/<ISO3>/features/simple_features.csv` (baseline): `tile_id` + numeric columns (band means/stds, NDVI, NDBI, NDWI, texture, valid_frac).
- `data/<ISO3>/features/nightlights.csv` (baseline, only if obtainable without an account):
  `tile_id, ntl_mean, ntl_max, ntl_std, ntl_sum, ntl_log_mean (=log1p(ntl_mean)), source, year`.
- `data/<ISO3>/features/embeddings_<backbone>.npz` (model): `tile_id` str array (N,), `emb` float32 (N, D), `backbone` str.

## `results/<ISO3>/oof/<subset>_<model>_<cv>.csv` — out-of-fold predictions per model
`tile_id, lat, lon, rwi_true, rwi_pred, fold, model, cv_scheme` (cv_scheme ∈ `spatial`, `random`).
Model names: `baseline_simple_ridge`, `baseline_ntl_ridge`, `resnet_<backbone>_ridge`, `resnet_<backbone>_lgbm`.

## `results/<ISO3>/predictions.csv` — final; main copies it to `results/predictions.csv` for the app
| column | type | meaning |
|---|---|---|
| tile_id | str | quadkey |
| lat, lon | float | tile centre |
| rwi_true | float | RWI label |
| rwi_pred | float | best model, spatial-CV out-of-fold |
| rwi_pred_baseline | float | baseline model, spatial-CV out-of-fold |
| residual | float | `rwi_pred - rwi_true` |
| fold, fold_spatial | int | spatial CV fold 0-4 (both names written, identical) |
| thumb_path | str | repo-relative PNG path, e.g. `data/NGA/thumbs/<id>.png`; may be missing → show "no image" |
| is_bottom20_true, is_bottom20_pred | bool | extras (the app may ignore them) |
| model | str | name of the best model (extra) |
App mock (friend's): under `data/mock/`, same schema.

## `results/metrics.json`
Written only through `src.common.metrics.log_metrics(iso3, subset, model, cv_scheme, metrics, meta)`
under keys `"<ISO3>/<subset>/<model>" → {"spatial": {...}, "random": {...}, "meta": {...}}`.
`metrics` = `src.common.cv.evaluate(y_true, y_pred, folds)`:
`n, r2, spearman, pearson_r2, bottom20_recall, bottom20_accuracy, bottom20_random_recall, r2_fold_mean, r2_fold_std`.
At integration main also adds the app-facing top-level keys for the final full run (the app must ignore other keys):
```json
{"main_model": "<name>", "baseline_model": "<name>",
 "models": {"<name>": {"spatial": {"r2": 0, "spearman": 0, "bottom20_recall": 0, "n": 0}, "random": {...}}}}
```

## Bottom-k% targeting (metrics + the app's "so what" panel)
true set = the k% of tiles with the lowest `rwi_true`; targeted set = the k% with the lowest prediction;
recall = |true ∩ targeted| / |true set|; random targeting's expected recall = k. `bottom20_recall` is k = 20%.

## Figures: `results/<ISO3>/figures/scatter_<subset>_<model>_<cv>.png`, `residual_map_<subset>_<model>.png`.

## App invocation (friend's)
`streamlit run app.py` (reads `results/predictions.csv` + `results/metrics.json`; mock mode uses `data/mock/`).
