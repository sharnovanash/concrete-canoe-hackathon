# Poverty from space: Nigeria RWI from Sentinel-2

Shared schemas and file ownership: `docs/interfaces.md`. Run settings: `config.yaml`.

## Setup
```bash
uv venv .venv --python 3.10 && uv pip install --python .venv/bin/python -r requirements.txt
```
On Apple Silicon, if `import lightgbm` fails with `libomp.dylib` missing: `brew install libomp`
(arm64 Homebrew). Alternatively, add torch's bundled libomp to LightGBM's rpath.

## Demo (mock data)
```bash
.venv/bin/python -m src.app.make_mock
.venv/bin/streamlit run app.py -- --mock
```
