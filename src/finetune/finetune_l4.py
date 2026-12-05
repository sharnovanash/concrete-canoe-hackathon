"""Fine-tune layer4 + linear head of torchgeo ResNet50 (SENTINEL2_RGB_MOCO) to regress RWI.

    .venv/bin/python -m src.finetune.finetune_l4 --subset full --device mps [--cv spatial random]

conv1..layer3 are frozen (BN in eval mode); their layer3 output (1024,14,14) is precomputed
once per tile (fp16, cached in --cache) and shared across folds. Per outer fold: train on the
other 4 folds minus one inner-val fold (early stopping on val MSE, <= --epochs), predict the
held-out fold -> OOF. Augmentation: random flips / rot90 of the layer3 feature maps.
All BN layers (incl. layer4) stay in eval mode; layer4 weights + BN affine are trained.
Input preprocessing copied from src.model.embed (s2_10k, resize 256 + centre-crop 224).
"""
from __future__ import annotations

import argparse
import copy
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.common.cv import evaluate
from src.common.metrics import log_metrics
from src.model.embed import preprocess, resize_crop
from src.model.io import load_tiles, resolve

MODEL = "finetune_moco_l4"
BACKBONE = "SENTINEL2_RGB_MOCO"


def build():
    from torchgeo.models import ResNet50_Weights, resnet50
    return resnet50(weights=ResNet50_Weights[BACKBONE]).eval()


def stem_to_l3(m, x):
    x = m.maxpool(m.act1(m.bn1(m.conv1(x))))
    return m.layer3(m.layer2(m.layer1(x)))


def precompute(m, paths, dev, cache: Path, bs=32):
    n = len(paths)
    if cache.exists():
        arr = np.load(cache, mmap_mode="r")
        if arr.shape[0] == n:
            print(f"using cached layer3 features {cache}")
            return np.asarray(arr)
    out = np.zeros((n, 1024, 14, 14), np.float16)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, n, bs):
            x = np.stack([preprocess(np.load(p), "s2_10k") for p in paths[i:i + bs]])
            x = resize_crop(torch.from_numpy(x).to(dev))
            out[i:i + bs] = stem_to_l3(m, x).half().cpu().numpy()
            if i % (bs * 20) == 0:
                print(f"  l3 {i}/{n} {time.time() - t0:.0f}s", flush=True)
    print(f"precomputed {n} in {time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(out).all()
    np.save(cache, out)
    return out


def augment(x):
    if torch.rand(1).item() < 0.5:
        x = x.flip(-1)
    if torch.rand(1).item() < 0.5:
        x = x.flip(-2)
    k = int(torch.randint(0, 4, (1,)).item())
    return x.rot90(k, dims=(-2, -1)) if k else x


class L4Head(nn.Module):
    def __init__(self, layer4, bias):
        super().__init__()
        self.layer4 = layer4
        self.head = nn.Linear(2048, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, bias)

    def forward(self, x):
        return self.head(self.layer4(x).mean(dim=(2, 3))).squeeze(1)

    def train(self, mode=True):  # keep every BN frozen in eval mode
        super().train(mode)
        for mod in self.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()
        return self


def predict(net, F, idx, dev, bs=128):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            x = torch.from_numpy(F[idx[i:i + bs]]).to(dev).float()
            out.append(net(x).cpu().numpy())
    return np.concatenate(out)


def run_fold(base_l4, F, y, tr, va, te, args, dev, seed):
    torch.manual_seed(seed)
    mu, sd = y[tr].mean(), y[tr].std()
    yz = (y - mu) / sd
    net = L4Head(copy.deepcopy(base_l4), 0.0).to(dev)
    opt = torch.optim.AdamW([{"params": net.layer4.parameters(), "lr": args.lr_l4},
                             {"params": net.head.parameters(), "lr": args.lr_head}],
                            weight_decay=args.wd)
    steps = args.epochs * int(np.ceil(len(tr) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr_l4, args.lr_head],
                                                total_steps=steps, pct_start=0.15)
    g = np.random.default_rng(seed)
    best, best_state, hist = np.inf, None, []
    for ep in range(args.epochs):
        net.train()
        perm = g.permutation(tr)
        tl = 0.0
        for i in range(0, len(perm), args.bs):
            b = np.sort(perm[i:i + args.bs])
            x = augment(torch.from_numpy(F[b]).to(dev).float())
            t = torch.from_numpy(yz[b]).float().to(dev)
            loss = nn.functional.mse_loss(net(x), t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(b)
        vm = float(np.mean((predict(net, F, va, dev) - yz[va]) ** 2))
        hist.append((round(tl / len(tr), 4), round(vm, 4)))
        print(f"    ep{ep} train_mse={tl / len(tr):.4f} val_mse={vm:.4f}", flush=True)
        if vm < best:
            best, best_ep = vm, ep
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return predict(net, F, te, dev) * sd + mu, best_ep, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--device", choices=["cpu", "mps"], default="mps")
    ap.add_argument("--cv", nargs="+", default=["spatial"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr-l4", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--cache", default="/private/tmp/claude-501/s/476582452336/scratchpad")
    args = ap.parse_args()
    args.root, args.tiles, args.backbone = None, None, BACKBONE
    try:
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    except ImportError:
        pass

    p = resolve(args)
    seed = p["cfg"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    dev = torch.device(args.device)
    t_all = time.time()

    tiles = load_tiles(p, args.subset)
    print(f"{len(tiles)} tiles subset={args.subset}", flush=True)
    m = build().to(dev)
    for prm in m.parameters():
        prm.requires_grad_(False)
    cache = Path(args.cache) / f"l3_{args.subset}_{len(tiles)}.npy"
    F = precompute(m, [p["imagery_dir"] / f"{t}.npy" for t in tiles["tile_id"]], dev, cache)
    base_l4 = copy.deepcopy(m.layer4).cpu()
    for prm in base_l4.parameters():
        prm.requires_grad_(True)
    del m
    y = tiles["rwi"].to_numpy(np.float64)

    for cv in args.cv:
        t0 = time.time()
        folds = tiles[f"fold_{cv}"].to_numpy()
        K = int(folds.max()) + 1
        pred = np.full(len(y), np.nan)
        best_eps, hists = [], []
        for k in range(K):
            vf = (k + 1) % K
            te = np.where(folds == k)[0]
            va = np.where(folds == vf)[0]
            tr = np.where((folds != k) & (folds != vf))[0]
            print(f"[{cv}] fold {k}: train {len(tr)} val {len(va)} (fold {vf}) test {len(te)}",
                  flush=True)
            pred[te], be, h = run_fold(base_l4, F, y, tr, va, te, args, dev, seed + k)
            best_eps.append(be)
            hists.append(h)
        assert np.isfinite(pred).all()
        met = evaluate(y, pred, folds)
        dt = time.time() - t0
        print(f"[{cv}] {met}  ({dt:.0f}s)", flush=True)
        oof = pd.DataFrame({"tile_id": tiles["tile_id"], "lat": tiles["lat"], "lon": tiles["lon"],
                            "rwi_true": y, "rwi_pred": pred, "fold": folds, "model": MODEL,
                            "cv_scheme": cv})
        out = p["oof"](MODEL, cv)
        out.parent.mkdir(parents=True, exist_ok=True)
        oof.to_csv(out, index=False)
        print(f"wrote {out}")
        log_metrics(p["cfg"]["country"]["iso3"], args.subset, MODEL, cv, met, {
            "backbone": BACKBONE, "trainable": "layer4+linear head (BN frozen, eval)",
            "epochs_max": args.epochs, "bs": args.bs, "lr_l4": args.lr_l4,
            "lr_head": args.lr_head, "wd": args.wd, "sched": "onecycle",
            "aug": "flip/rot90 on layer3 maps", "early_stop": "inner val = fold (k+1)%5",
            f"best_epoch_per_fold_{cv}": best_eps, f"seconds_{cv}": round(dt),
            "device": args.device, "seed": seed})
    print(f"total {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
