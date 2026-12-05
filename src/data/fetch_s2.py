"""Per-tile cloud-masked Sentinel-2 L2A median composites from Microsoft Planetary Computer.

For each tile in tiles.csv (subset smoke|full):
  * STAC search (collection, point = tile centre, datetime = year, eo:cloud_cover < max_cloud),
    sorted by (cloud_cover, id); keep only items in the least-cloudy item's EPSG.
  * Items with the same acquisition time (overlapping MGRS granules) are one "scene": they are
    mosaicked (first valid granule wins) so a date is never double-counted in the median.
    Up to max_scenes scenes are used (CLI --max-scenes, default 3, overrides cfg).
  * 224x224 @ 10 m window in that UTM CRS, centred on the tile centre and snapped to the 20 m
    grid so B11/SCL (20 m) map exactly 2x2 -> nearest-neighbour upsampling.
  * Clear = SCL in {2,4,5,6,7,11}. Per-pixel median over clear obs; no clear obs -> 0 everywhere.
  * BOA offset: for s2:processing_baseline >= 04.00 subtract 1000 (valid pixels clipped >= 1).
Output: uint16 (5,224,224) .npy + thumbnail PNG + appended manifest row. Resumable.

Two read methods (both deterministic and producing the same grid):
  cog : rasterio windowed reads of the COG assets (GDAL /vsicurl range requests).
        bytes_downloaded = sum of compressed TIFF blocks touched (+ header ingest estimate).
  api : Planetary Computer data API /item/bbox endpoint (server-side crop; exact bytes). DEFAULT:
        ~0.45 MB per scene vs ~3 MB per scene for COG windowed reads (1024px internal blocks).

Usage:
  .venv/bin/python -m src.data.fetch_s2 --subset smoke [--limit N] [--workers W] [--method cog|api]
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import random
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("VSI_CACHE", "FALSE")

import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
import requests
from PIL import Image
from rasterio.io import MemoryFile
from rasterio.warp import transform as warp_transform
from rasterio.windows import from_bounds

from src.common.config import image_path, load_config, paths, thumb_path
from src.common.imagery import to_rgb_uint8

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
BBOX_URL = "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox"
CLEAR_SCL = np.array([2, 4, 5, 6, 7, 11])
BANDS_10M = ["B02", "B03", "B04", "B08"]
MANIFEST_COLS = ["tile_id", "status", "n_scenes", "valid_frac", "bytes_downloaded", "seconds", "error"]
HEADER_BYTES_EST = 16384  # GDAL's initial ingest of a COG header per opened asset

_manifest_lock = threading.Lock()
_local = threading.local()


class NoScenes(Exception):
    pass


# --------------------------------------------------------------------------- helpers

def catalog() -> pystac_client.Client:
    if not hasattr(_local, "cat"):
        _local.cat = pystac_client.Client.open(STAC_URL)
    return _local.cat


def session() -> requests.Session:
    if not hasattr(_local, "sess"):
        _local.sess = requests.Session()
    return _local.sess


def with_retries(fn, tries: int = 6, base: float = 2.0):
    for attempt in range(tries):
        try:
            return fn()
        except NoScenes:
            raise
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(base ** attempt + random.Random(attempt).random())  # deterministic jitter


def baseline_offset(item) -> int:
    pb = item.properties.get("s2:processing_baseline")
    try:
        if pb is not None and float(pb) >= 4.0:
            return 1000
    except ValueError:
        pass
    rb = (item.assets["B04"].extra_fields.get("raster:bands") or [{}])[0]
    off = rb.get("offset")
    if off is not None and off < 0:  # e.g. scale 1e-4, offset -0.1  -> 1000 DN
        return int(round(-off / rb.get("scale", 1e-4)))
    return 0


def item_epsg(item) -> int:
    e = item.properties.get("proj:epsg")
    if e is None:
        e = int(str(item.properties["proj:code"]).split(":")[1])
    return int(e)


def search_scenes(cfg: dict, lat: float, lon: float):
    im = cfg["imagery"]
    year = im["year"]

    def _do():
        s = catalog().search(
            collections=[im["collection"]],
            intersects={"type": "Point", "coordinates": [lon, lat]},
            datetime=f"{year}-01-01/{year}-12-31",
            query={"eo:cloud_cover": {"lt": im["max_cloud"]}},
            max_items=500,
        )
        return list(s.items())

    items = with_retries(_do)
    if not items:
        raise NoScenes("no items")
    items.sort(key=lambda i: (i.properties["eo:cloud_cover"], i.id))
    epsg = item_epsg(items[0])
    items = [i for i in items if item_epsg(i) == epsg]
    groups: dict[str, list] = {}
    order: list[str] = []
    for it in items:
        key = it.properties["datetime"][:19]  # acquisition time (to the second)
        if key not in groups:
            if len(order) == cfg.get("_max_scenes", im["max_scenes"]):
                continue
            groups[key] = []
            order.append(key)
        groups[key].append(it)
    return epsg, [groups[k] for k in order]


def target_bounds(lat: float, lon: float, epsg: int, size_px: int, res: float):
    xs, ys = warp_transform("EPSG:4326", f"EPSG:{epsg}", [lon], [lat])
    half = size_px * res / 2
    snap = 2 * res  # align to the 20 m grid
    x0 = round((xs[0] - half) / snap) * snap
    y0 = round((ys[0] - half) / snap) * snap
    return x0, y0, x0 + size_px * res, y0 + size_px * res


# --------------------------------------------------------------------------- readers
# Each returns (stack uint16 (5,H,W) in BANDS order, scl uint8 (H,W), bytes)

def read_item_cog(item, bounds, size_px: int):
    nbytes = 0
    out = np.zeros((5, size_px, size_px), np.uint16)
    scl = None
    for name in BANDS_10M + ["B11", "SCL"]:
        href = item.assets[name].href

        def _read():
            with rasterio.open(href) as ds:
                win = from_bounds(*bounds, transform=ds.transform)
                win = win.round_offsets().round_lengths()
                arr = ds.read(1, window=win, boundless=True, fill_value=0)
                # bytes of compressed blocks intersecting the window
                b = HEADER_BYTES_EST
                bh, bw = ds.block_shapes[0]
                r0, c0 = max(int(win.row_off), 0), max(int(win.col_off), 0)
                r1 = min(int(win.row_off + win.height), ds.height) - 1
                c1 = min(int(win.col_off + win.width), ds.width) - 1
                for br in range(r0 // bh, r1 // bh + 1):
                    for bc in range(c0 // bw, c1 // bw + 1):
                        sz = ds.get_tag_item(f"BLOCK_SIZE_{bc}_{br}", "TIFF", bidx=1)
                        b += int(sz) if sz else 0
                return arr, b

        arr, b = with_retries(_read)
        nbytes += b
        if arr.shape[0] != size_px:  # 20 m asset -> nearest 2x upsample
            f = size_px // arr.shape[0]
            arr = np.repeat(np.repeat(arr, f, axis=0), f, axis=1)
        if name == "SCL":
            scl = arr.astype(np.uint8)
        else:
            out[(BANDS_10M + ["B11"]).index(name)] = arr
    return out, scl, nbytes


def read_item_api(item, bounds, size_px: int, epsg: int):
    """Two server-side crops: 10 m bands at size_px, B11+SCL at native 20 m (size_px/2) -> 2x nearest."""
    minx, miny, maxx, maxy = bounds

    def _get(assets, n):
        url = f"{BBOX_URL}/{minx},{miny},{maxx},{maxy}/{n}x{n}.tif"
        params = [("collection", item.collection_id), ("item", item.id),
                  ("coord_crs", f"epsg:{epsg}"), ("dst_crs", f"epsg:{epsg}"),
                  ("resampling", "nearest"), ("return_mask", "false")]
        params += [("assets", a) for a in assets]

        def _do():
            r = session().get(url, params=params, timeout=120)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.content

        content = with_retries(_do)
        with MemoryFile(content) as mf, mf.open() as ds:
            return ds.read().astype(np.uint16), len(content)

    a10, b1 = _get(BANDS_10M, size_px)
    a20, b2 = _get(["B11", "SCL"], size_px // 2)
    a20 = np.repeat(np.repeat(a20, 2, axis=1), 2, axis=2)
    out = np.concatenate([a10[:4], a20[:1]], axis=0)
    return out, a20[1].astype(np.uint8), b1 + b2


# --------------------------------------------------------------------------- per tile

def composite_tile(cfg: dict, tile_id: str, lat: float, lon: float, method: str) -> dict:
    im = cfg["imagery"]
    size = im["size_px"]
    epsg, scenes = search_scenes(cfg, lat, lon)
    bounds = target_bounds(lat, lon, epsg, size, im["resolution_m"])
    nbytes = 0
    stacks, clears = [], []
    for group in scenes:
        stack = np.zeros((5, size, size), np.uint16)
        scl = np.zeros((size, size), np.uint8)
        for it in group:  # mosaic duplicate granules of the same acquisition
            pc.sign_inplace(it)  # fresh SAS token per tile
            if method == "cog":
                s, c, b = read_item_cog(it, bounds, size)
            else:
                s, c, b = read_item_api(it, bounds, size, epsg)
            nbytes += b
            off = baseline_offset(it)
            if off:
                valid = s > 0
                s = np.where(valid, np.clip(s.astype(np.int32) - off, 1, 65535), 0).astype(np.uint16)
            fill = (scl == 0) & (c != 0)
            stack[:, fill] = s[:, fill]
            scl[fill] = c[fill]
            if not (scl == 0).any():
                break
        clear = np.isin(scl, CLEAR_SCL) & (stack > 0).all(axis=0)
        stacks.append(stack)
        clears.append(clear)
    st = np.stack(stacks).astype(np.float32)  # (S,5,H,W)
    cl = np.stack(clears)  # (S,H,W)
    st[~np.broadcast_to(cl[:, None], st.shape)] = np.nan
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(st, axis=0)
    anyclear = cl.any(axis=0)
    med = np.where(anyclear[None], np.clip(np.round(med), 1, 65535), 0)
    med = np.nan_to_num(med, nan=0).astype(np.uint16)
    return {"arr": med, "n_scenes": len(scenes), "valid_frac": float(anyclear.mean()),
            "bytes": nbytes, "offset": [baseline_offset(g[0]) for g in scenes]}


def append_manifest(path: Path, row: dict) -> None:
    with _manifest_lock:
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in MANIFEST_COLS})


def process(cfg: dict, row, method: str, manifest: Path) -> dict:
    t0 = time.time()
    tid = row.tile_id
    rec = {"tile_id": tid, "n_scenes": 0, "valid_frac": 0.0, "bytes_downloaded": 0, "error": ""}
    try:
        res = composite_tile(cfg, tid, row.lat, row.lon, method)
        ip, tp = image_path(cfg, tid), thumb_path(cfg, tid)
        tmp = ip.with_suffix(".tmp.npy")
        np.save(tmp, res["arr"])
        os.replace(tmp, ip)
        Image.fromarray(to_rgb_uint8(res["arr"])).save(tp)
        rec.update(status="ok", n_scenes=res["n_scenes"], valid_frac=round(res["valid_frac"], 4),
                   bytes_downloaded=res["bytes"])
    except NoScenes as e:
        rec.update(status="no_scenes", error=str(e))
    except Exception as e:
        rec.update(status="failed", error=f"{type(e).__name__}: {e}"[:300].replace("\n", " "))
        if os.environ.get("FETCH_DEBUG"):
            traceback.print_exc()
    rec["seconds"] = round(time.time() - t0, 2)
    append_manifest(manifest, rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--method", choices=["cog", "api"], default="api")
    ap.add_argument("--max-scenes", type=int, default=3,
                    help="override cfg imagery.max_scenes (default 3 to keep full-run transfer < 4.5 GB)")
    ap.add_argument("--manifest", type=str, default=None, help="override manifest path (benchmarks)")
    args = ap.parse_args()

    cfg = load_config()
    p = paths(cfg)
    p["imagery_dir"].mkdir(parents=True, exist_ok=True)
    p["thumbs_dir"].mkdir(parents=True, exist_ok=True)
    manifest = Path(args.manifest) if args.manifest else p["manifest"]

    tiles = pd.read_csv(p["tiles"], dtype={"tile_id": str})
    if args.subset == "smoke":
        tiles = tiles[tiles["in_smoke"].astype(bool)]
    done = set()
    if manifest.exists():
        m = pd.read_csv(manifest, dtype={"tile_id": str})
        done = set(m.loc[m["status"] == "ok", "tile_id"])
    if args.max_scenes:
        cfg["_max_scenes"] = args.max_scenes
    # seeded, stratum-interleaved order: any prefix of the run is a representative sample
    rng = np.random.default_rng(cfg["seed"])
    tiles = tiles.iloc[rng.permutation(len(tiles))].copy()
    tiles["_rank"] = tiles.groupby("rwi_stratum").cumcount()
    tiles = tiles.sort_values(["_rank", "rwi_stratum"], kind="stable")
    todo = tiles[~tiles["tile_id"].isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    workers = args.workers or cfg["imagery"]["workers"]
    print(f"subset={args.subset} tiles={len(tiles)} already_ok={len(tiles) - len(todo) if not args.limit else len(done & set(tiles.tile_id))} "
          f"todo={len(todo)} workers={workers} method={args.method}", flush=True)

    t0 = time.time()
    n = {"ok": 0, "failed": 0, "no_scenes": 0}
    tot_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(process, cfg, r, args.method, manifest) for r in todo.itertuples()]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            n[r["status"]] += 1
            tot_bytes += int(r["bytes_downloaded"] or 0)
            if r["status"] != "ok" or i % 25 == 0 or i == len(futs):
                el = time.time() - t0
                print(f"[{i}/{len(futs)}] {r['tile_id']} {r['status']} scenes={r['n_scenes']} "
                      f"valid={r['valid_frac']} {r['seconds']}s {r['error'][:120]} | {n} "
                      f"{tot_bytes/1e6:.0f} MB {el/60:.1f} min", flush=True)
    print(f"done {n} bytes={tot_bytes/1e6:.1f} MB wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
