"""Download Meta's Relative Wealth Index CSV for cfg country from HDX (no account needed).

Resolution order:
  1. cfg country.rwi_url, if set.
  2. HDX CKAN package_show("relative-wealth-index") -> resource named "<Country>_relative_wealth_index.csv".
  3. HDX package_search fallback over all CSV resources mentioning the country name.
The file is saved untouched to paths(cfg)["rwi_raw"].

Usage: .venv/bin/python -m src.data.fetch_rwi [--force]
"""
from __future__ import annotations

import argparse
import re
import time

import pandas as pd
import requests

from src.common.config import paths
from src.data._cfg import get_config as load_config

HDX = "https://data.humdata.org/api/3/action"
UA = {"User-Agent": "rwi-hackathon-data-fetch/0.1"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _get(url: str, **kw) -> requests.Response:
    for attempt in range(5):
        try:
            r = requests.get(url, headers=UA, timeout=120, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def _match(resources: list[dict], name: str, iso3: str) -> dict | None:
    want = _norm(name)
    for r in resources:
        rn = _norm(r.get("name", ""))
        if rn.startswith(want) and "relativewealthindex" in rn and r.get("format", "").upper() == "CSV":
            return r
    for r in resources:  # iso3-named resources, just in case
        rn = r.get("name", "").lower()
        if rn.startswith(iso3.lower() + "_") and "wealth" in rn:
            return r
    return None


def resolve_url(cfg: dict) -> str:
    c = cfg["country"]
    if c.get("rwi_url"):
        return c["rwi_url"]
    name, iso3 = c["name"], c["iso3"]
    try:
        pkg = _get(f"{HDX}/package_show", params={"id": "relative-wealth-index"}).json()["result"]
        r = _match(pkg["resources"], name, iso3)
        if r:
            return r["url"]
    except Exception as e:  # fall through to search
        print(f"package_show failed ({e}); falling back to package_search")
    res = _get(f"{HDX}/package_search",
               params={"q": f"relative wealth index {name}", "rows": 50}).json()["result"]["results"]
    for pkg in res:
        r = _match(pkg["resources"], name, iso3)
        if r:
            return r["url"]
    raise SystemExit(f"Could not find an RWI CSV for {name} ({iso3}) on HDX; set country.rwi_url in config.yaml")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if the file exists")
    args = ap.parse_args()
    cfg = load_config()
    out = paths(cfg)["rwi_raw"]
    if out.exists() and not args.force:
        print(f"exists: {out} (use --force to re-download)")
    else:
        url = resolve_url(cfg)
        print(f"downloading {url}")
        r = _get(url)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(r.content)
        print(f"saved {len(r.content)/1e6:.2f} MB -> {out}")
    df = pd.read_csv(out, dtype={"quadkey": str})
    print(f"rows={len(df)} cols={list(df.columns)}")
    print(f"rwi range [{df['rwi'].min():.3f}, {df['rwi'].max():.3f}] mean={df['rwi'].mean():.3f}")
    print(f"lat [{df['latitude'].min():.2f}, {df['latitude'].max():.2f}] "
          f"lon [{df['longitude'].min():.2f}, {df['longitude'].max():.2f}]")


if __name__ == "__main__":
    main()
