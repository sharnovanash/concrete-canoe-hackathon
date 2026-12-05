# Poverty from space: Nigeria's Relative Wealth Index from Sentinel-2

UN SDG 1 (no poverty) & SDG 10 (reduced inequalities). Inspired by Jean et al. 2016 (*Science*)
and Yeh et al. 2020 (*Nature Communications*): a frozen CNN turns daytime satellite imagery into
embeddings, and a linear model maps them to wealth. We compare against a nighttime-lights baseline
and evaluate with **spatial** cross-validation.

- **Labels:** Meta Relative Wealth Index (HDX, no account), ~2.4 km tiles. Stratified sample of 3,000 Nigerian tiles.
- **Imagery:** Sentinel-2 L2A from Microsoft Planetary Computer (no account). Per tile, a per-pixel median of
  the least-cloudy 2019 scenes (cloud < 20%, SCL cloud/shadow masked), 224×224 px at 10 m, bands B02/B03/B04/B08/B11.
- **Baselines:** VIIRS VNL v2.1 2019 annual nightlights (public COG on Zenodo record 17294744, no account) → ridge;
  simple image features (band stats, NDVI/NDBI/NDWI, texture) → ridge.
- **Main model:** frozen ResNet-50 (torchgeo `SENTINEL2_RGB_MOCO`, SSL4EO-S12 self-supervised on Sentinel-2;
  ImageNet for comparison) → 2048-d embeddings → ridge / LightGBM. Runs on CPU.
- **Evaluation:** 5-fold spatial CV (whole ~50 km blocks per fold) vs random CV. Metrics: R², Spearman, and recall of the
  bottom 20% of tiles. All metrics are in `results/metrics.json`.

Shared schemas and file ownership: `docs/interfaces.md`. Settings (country, sample size, year, ...): `config.yaml`.

## Setup
```bash
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python -r requirements.txt
# Apple Silicon only, if `import lightgbm` fails with "libomp.dylib not loaded": point it at torch's arm64 libomp
L=.venv/lib/python3.10/site-packages/lightgbm/lib/lib_lightgbm.dylib
install_name_tool -add_rpath "$PWD/.venv/lib/python3.10/site-packages/torch/lib" $L && codesign -f -s - $L
```

## Run (from the repo root)
Run the smoke test first with `S=smoke` (200 tiles), then the full run with `S=full`.
```bash
S=smoke
.venv/bin/python -m src.data.fetch_rwi                        # RWI CSV from HDX
.venv/bin/python -m src.data.sample_tiles                     # stratified sample + spatial/random folds -> tiles.csv
.venv/bin/python -m src.data.fetch_s2 --subset $S             # Sentinel-2 composites (resumable, parallel)
.venv/bin/python -m src.data.status --subset $S               # download progress
.venv/bin/python -m src.nightlights.fetch_ntl --subset $S     # VIIRS nightlights per tile
.venv/bin/python -m src.baseline.train --features ntl --subset $S
.venv/bin/python -m src.baseline.simple_features --subset $S
.venv/bin/python -m src.baseline.train --features simple --subset $S
.venv/bin/python -m src.model.embed --subset $S --backbone SENTINEL2_RGB_MOCO   # add --device mps on Apple Silicon
.venv/bin/python -m src.model.train --subset $S --backbone SENTINEL2_RGB_MOCO --head both
.venv/bin/python -m src.eval.plots --model resnet_SENTINEL2_RGB_MOCO_ridge --subset $S
.venv/bin/python -m src.pipeline --subset $S --main resnet_SENTINEL2_RGB_MOCO_ridge  # main model -> results/predictions.csv + app metrics
.venv/bin/streamlit run app.py                                # demo (built on branch friend/app-ntl)
.venv/bin/streamlit run demo/app_backup.py                    # backup demo, same inputs
```
Optional extras:
`.venv/bin/python -m src.model.train --subset full --combine` (combined model), `.venv/bin/python -m src.eval.leakage`,
`.venv/bin/python -m src.eval.summary_figs`, and `src/finetune/` (fine-tunes layer4 on the Apple GPU (MPS) if one is present).
To run on another country, change `country.name` / `country.iso3` / `country.bbox` in `config.yaml` and rerun.
Outputs go to `data/<ISO3>/` and `results/<ISO3>/`.

## Results (Nigeria, 3,000 tiles, 5-fold CV, out-of-fold)
| Model | R² spatial / random | Spearman spatial / random | Bottom-20% recall spatial / random |
|---|---|---|---|
| **ResNet-50 SSL4EO-S12 MoCo (Sentinel-2) + ridge** | **0.528** / 0.535 | 0.522 / 0.536 | **0.413** / 0.428 |
| Fine-tuned layer4 (MoCo, MPS, stretch goal) | 0.534 / 0.533 | 0.529 / 0.530 | 0.412 / 0.420 |
| Combined (both embeddings + simple + NTL) + ridge | 0.522 / 0.528 | 0.525 / 0.541 | 0.405 / 0.415 |
| ResNet-50 MoCo + LightGBM | 0.501 / 0.511 | 0.496 / 0.514 | 0.392 / 0.412 |
| ResNet-50 ImageNet + ridge | 0.459 / 0.462 | 0.478 / 0.483 | 0.383 / 0.397 |
| ResNet-50 ImageNet + LightGBM | 0.411 / 0.424 | 0.450 / 0.457 | 0.373 / 0.387 |
| Simple image features + ridge | 0.244 / 0.253 | 0.339 / 0.347 | 0.333 / 0.345 |
| VIIRS nightlights + ridge | 0.255 / 0.256 | 0.166 / 0.159 | 0.233 / 0.210 |
| Random targeting | – | – | 0.200 |

**So what:** with a budget to reach 20% of tiles, targeting by the model's predictions reaches 41% of the
truly poorest tiles: 2.1× random targeting and 1.8× targeting by nightlights.
- **Nightlights can't rank the poor:** 90% of sampled tiles are unlit, so they all get the same prediction.
- **Fine-tuning the last block ties frozen + ridge** (+0.006 R², within the ±0.045 fold spread), so the simpler CPU model is the main one.
- **Satellite pretraining helps:** Sentinel-2 self-supervised weights beat ImageNet weights on every metric.
- **Predictions are compressed toward the mean** (see the scatter plot). Rich tiles are under-predicted, so ranking is more reliable than absolute values.
- **Spatial vs random CV:** the gap is small here (≈0.01 R²) because 3,000 tiles spread over Nigeria rarely
  have neighbours in other folds. `src/eval/leakage.py` (figure `leakage_blocksize.png`) makes this explicit.
  A **coordinates-only** kNN, which can only memorise neighbours, scores R² 0.31 under random CV on a dense
  sample (3,000 adjacent tiles near Kano) but only 0.07 with 50 km spatial blocks. The image model barely
  moves (0.533 random → 0.517 even with 200 km blocks), so it reads wealth from pixels rather than memorising places.

Figures: `results/NGA/figures/` (scatter, residual map, model summary, targeting curve, leakage).
Every metric is logged in `results/metrics.json`.

## Limitations
- RWI is itself a model estimate (built from phone and connectivity data and calibrated on DHS surveys), not ground truth.
- The 2019 imagery only roughly matches the label period. Southern Nigeria is cloudy, so some composites have gaps.
- Predictions are per ~2.4 km tile, not per household (ecological fallacy). Poverty maps can be misused, so use them to target aid, not to make decisions about individuals.
