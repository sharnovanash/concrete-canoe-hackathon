"""Frozen ResNet-50 embeddings (2048-d, global-average-pooled) for every ok tile.

    .venv/bin/python -m src.model.embed --subset smoke --backbone SENTINEL2_RGB_MOCO
    .venv/bin/python -m src.model.embed --subset full  --backbone imagenet [--device mps] [--tta]

Input preprocessing (verified against torchgeo 0.6.2 models/resnet.py *and* against the
checkpoints' own bn1 running statistics, see PREP below):
  SENTINEL2_RGB_MOCO (SSL4EO-S12): bands B04,B03,B02 as raw reflectance*1e4 / 10000
      (no mean/std), Resize(256, bilinear, align_corners) + CenterCrop(224).
      bn1.running_mean implies a mean input of ~0.13/channel == reflectance scale, NOT uint8/255.
  SENTINEL2_RGB_SECO (best effort): refl/10000*255 -> (x-min)/(max-min) with SeCo min/max
      [3,2,0]/[88,103,129] -> ImageNet mean/std. torchgeo's transform also multiplies by 255
      after the min/max step, which contradicts the checkpoint's bn1 stats (implied input
      ~0.28 in [0,1] space), so that x255 step is deliberately omitted.
  imagenet (torchvision IMAGENET1K_V2): to_rgb_uint8()/255 -> ImageNet mean/std, 224 as-is.
Nodata (all-band 0) pixels are filled with the tile's per-band median of valid pixels first.

Output: features/embeddings_<backbone>.npz (tile_id, emb float32 (N,2048), backbone, prep).
Incremental: tiles already in the file (same prep) are reused; only missing ones are computed.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.common.imagery import IDX, to_rgb_uint8, valid_mask
from src.model.io import add_common_args, load_embeddings, load_tiles, resolve

IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)
SECO_MIN = np.array([3, 2, 0], np.float32)
SECO_MAX = np.array([88, 103, 129], np.float32)
RGB = [IDX["B04"], IDX["B03"], IDX["B02"]]
FALLBACK_REFL = 1000  # only used if a tile has zero valid pixels in a band

# backbone -> (prep id, resize-256-centercrop-224 like torchgeo's transforms)
PREP = {
    "SENTINEL2_RGB_MOCO": ("s2_10k", True),
    "SENTINEL2_RGB_SECO": ("seco_minmax_imagenet", True),
    "imagenet": ("imagenet_rgb_uint8", False),
}


def fill_nodata(arr: np.ndarray) -> np.ndarray:
    """(5,H,W) uint16 -> same, invalid pixels replaced by per-band median of valid pixels."""
    m = valid_mask(arr)
    if m.all():
        return arr
    out = arr.copy()
    for b in range(arr.shape[0]):
        med = np.median(arr[b][m]) if m.any() else FALLBACK_REFL
        out[b][~m] = np.uint16(round(float(med)))
    return out


def preprocess(arr: np.ndarray, prep: str) -> np.ndarray:
    """(5,H,W) uint16 -> (3,H,W) float32 network input (before optional resize/crop)."""
    arr = fill_nodata(arr)
    if prep == "s2_10k":
        x = arr[RGB].astype(np.float32) / 10000.0
    elif prep == "seco_minmax_imagenet":
        x = arr[RGB].astype(np.float32) / 10000.0 * 255.0
        x = (x - SECO_MIN[:, None, None]) / (SECO_MAX - SECO_MIN)[:, None, None]
        x = (x - IMNET_MEAN[:, None, None]) / IMNET_STD[:, None, None]
    elif prep == "imagenet_rgb_uint8":
        x = to_rgb_uint8(arr).transpose(2, 0, 1).astype(np.float32) / 255.0
        x = (x - IMNET_MEAN[:, None, None]) / IMNET_STD[:, None, None]
    else:
        raise ValueError(prep)
    return np.ascontiguousarray(x, dtype=np.float32)


class TileDataset(Dataset):
    def __init__(self, paths, prep):
        self.paths, self.prep = list(paths), prep

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        arr = np.load(self.paths[i])
        assert arr.shape[0] == 5, f"{self.paths[i]}: shape {arr.shape}"
        return torch.from_numpy(preprocess(arr, self.prep))


def build_model(backbone: str):
    if backbone == "imagenet":
        import torchvision
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = torch.nn.Identity()
        feat = m
    else:
        from torchgeo.models import ResNet50_Weights, resnet50
        m = resnet50(weights=ResNet50_Weights[backbone])  # timm ResNet
        feat = lambda x: m.forward_features(x).mean(dim=(2, 3))  # noqa: E731
    m.eval()
    for prm in m.parameters():
        prm.requires_grad_(False)
    return m, feat


def resize_crop(x: torch.Tensor) -> torch.Tensor:
    """torchgeo: K.Resize(256, bilinear, align_corners=True) + K.CenterCrop(224)."""
    x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=True, antialias=False)
    o = (256 - 224) // 2
    return x[:, :, o:o + 224, o:o + 224]


def views(x: torch.Tensor, tta: bool):
    if not tta:
        return [x]
    return [x, x.flip(-1), x.flip(-2), x.rot90(1, dims=(-2, -1))]


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=0,
                    help="macOS spawn costs ~10 s per worker start; loading is cheap")
    ap.add_argument("--tta", action="store_true", help="average over id/hflip/vflip/rot90")
    ap.add_argument("--limit", type=int, default=None, help="debug: only first N tiles")
    ap.add_argument("--force", action="store_true", help="ignore cached embeddings")
    args = ap.parse_args()

    # python.org framework builds lack a CA bundle -> weight downloads fail without this
    try:
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    except ImportError:
        pass

    p = resolve(args)
    cfg, backbone = p["cfg"], p["backbone"]
    if backbone not in PREP:
        raise SystemExit(f"unsupported backbone {backbone}; choose from {list(PREP)}")
    prep_id, do_rc = PREP[backbone]
    prep_tag = f"{prep_id}|resizecrop={int(do_rc)}|tta={int(args.tta)}|nodata=median"
    bs = args.batch_size or cfg["model"]["batch_size"]

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.use_deterministic_algorithms(True, warn_only=True)

    tiles = load_tiles(p, args.subset)
    if args.limit:
        tiles = tiles.head(args.limit)
    want = tiles["tile_id"].tolist()
    print(f"{len(want)} ok tiles in subset={args.subset}; backbone={backbone}; prep={prep_tag}")

    old_ids, old_emb = np.array([], str), np.zeros((0, 2048), np.float32)
    if p["emb"].exists() and not args.force:
        ids, emb, extra = load_embeddings(p["emb"])
        if extra.get("prep") == prep_tag and extra.get("backbone") == backbone:
            old_ids, old_emb = ids, emb
        else:
            print(f"[info] cached file has prep={extra.get('prep')!r}; recomputing all")
    have = set(old_ids)
    todo = [t for t in want if t not in have]
    print(f"cached: {len(want) - len(todo)}  to compute: {len(todo)}")
    if not todo:
        print("nothing to do")
        return

    dev = torch.device(args.device)
    model, feat = build_model(backbone)
    model.to(dev)
    ds = TileDataset([p["imagery_dir"] / f"{t}.npy" for t in todo], prep_id)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=args.num_workers,
                    persistent_workers=False)
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda it, **k: it  # noqa: E731

    out = []
    t0 = time.time()
    with torch.no_grad():
        for x in tqdm(dl, total=len(dl), desc=f"embed {backbone}", unit="batch"):
            x = x.to(dev)
            if do_rc:
                x = resize_crop(x)
            f = torch.stack([feat(v) for v in views(x, args.tta)]).mean(0)
            out.append(f.float().cpu().numpy())
    dt = time.time() - t0
    new = np.concatenate(out).astype(np.float32)
    assert new.shape == (len(todo), 2048) and np.isfinite(new).all()
    ips = len(todo) / dt
    print(f"embedded {len(todo)} tiles in {dt:.1f}s = {ips:.2f} img/s on {args.device} "
          f"(incl. loading); projected 3000 tiles: {3000 / ips / 60:.1f} min")

    ids = np.concatenate([old_ids, np.array(todo, dtype=str)])
    emb = np.concatenate([old_emb, new])
    p["emb"].parent.mkdir(parents=True, exist_ok=True)
    tmp = p["emb"].with_name(p["emb"].stem + ".tmp.npz")
    np.savez(tmp, tile_id=ids.astype(str), emb=emb, backbone=np.array(backbone),
             prep=np.array(prep_tag))
    os.replace(tmp, p["emb"])
    print(f"wrote {p['emb']}  ({len(ids)} tiles x {emb.shape[1]})")


if __name__ == "__main__":
    main()
