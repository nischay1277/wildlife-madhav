import argparse
import time
from pathlib import Path

import torch
from torch import nn

from data import classes, encoder, images, labels, normalize, seeds, split
from model import Modulator


def fit(seed, kind, features, full=False, *, cohort=None, **options):
    if cohort is None:
        train, val, _test = split(seed)
        targets = labels
    else:
        if full:
            raise ValueError("Alternate cohorts use cached features")
        train, val, targets = cohort
    net = Modulator(kind, len(classes), **options)
    base = encoder().to(memory_format=torch.channels_last).eval() if full else None
    loss = nn.CrossEntropyLoss(
        weight=1 / targets[train].bincount().float(), label_smoothing=0.05
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    best = float("inf")
    for epoch in range(25):
        if epoch == 3:
            for group in opt.param_groups:
                group["lr"] = 0.0005
            if full:
                opt.add_param_group({"params": base.parameters(), "lr": 0.0001})
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 22)
        tune = full and epoch >= 3
        net.train()
        if tune:
            base.train()
        if cohort is not None:
            torch.manual_seed(1000 * seed + epoch)
        for idx in train[torch.randperm(len(train))].split(24):
            opt.zero_grad()
            f = (
                base(
                    normalize(images(idx)).contiguous(memory_format=torch.channels_last)
                )
                if tune
                else features[idx]
            )
            error = loss(net(f), targets[idx])
            error.backward()
            nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]], 1.0
            )
            opt.step()
        if epoch >= 3:
            scheduler.step()
        net.eval()
        with torch.no_grad():
            f = base.eval()(normalize(images(val))) if tune else features[val]
            score = loss(net(f), targets[val]).item()
            if full:
                with open("cache/full_progress.csv", "a") as log:
                    print(seed, kind, epoch + 1, score, time.time(), sep=",", file=log)
            if score < best:
                best = score
                checkpoint = {
                    "weights": {k: v.clone() for k, v in net.state_dict().items()},
                    "epoch": epoch + 1,
                    "options": options,
                    "kind": kind,
                    "validation": score,
                }
                if full:
                    checkpoint["encoder"] = {
                        k: v.clone() for k, v in base.state_dict().items()
                    }
    return checkpoint


variants = {
    "plain": {},
    "classical": {},
    "mps": {},
    "quantum": {},
    "member2": {},
    "member3": {},
    "linear": {"topology": "linear"},
    "none": {"topology": "none"},
    "rx": {"encoding": "X"},
    "channel": {"branch": "channel"},
    "spatial": {"branch": "spatial"},
    "nonzero": {"init": 0.1},
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    features = torch.load("cache/clean.pt", weights_only=True)[1]
    root = Path("cache/full" if args.full else "cache/pilot")
    root.mkdir(exist_ok=True)
    for seed in seeds:
        for name, options in variants.items():
            if seed != 41 and name not in list(variants)[:6]:
                continue
            dest = root / f"{seed}-{name}.pt"
            if dest.exists():
                continue
            torch.manual_seed(seed + {"member2": 100, "member3": 200}.get(name, 0))
            start = time.perf_counter()
            result = fit(
                seed,
                name
                if name in list(variants)[:4]
                else ("classical" if name.startswith("member") else "quantum"),
                features,
                args.full,
                **options,
            )
            result["seconds"] = time.perf_counter() - start
            torch.save(result, dest)
            print(seed, name, result["epoch"], round(result["seconds"], 2), flush=True)
