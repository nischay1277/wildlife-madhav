import sys
import time
from pathlib import Path

import pandas as pd
import torch

from data import classes, day, encoder, images, labels, normalize, seeds, split, stress
from metrics import ood, score, uncertainty
from model import Modulator
from train import variants

full = "--full" in sys.argv
folder = "full" if full else "pilot"
root = Path("cache", folder)
out = Path("results", folder)
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(3)
torch.set_grad_enabled(False)
records, predictions, resources, folds = [], [], [], []
cache = {
    p.stem: torch.load(p, weights_only=True)
    for p in Path("cache").glob("*.pt")
    if p.name != "md5a.pt"
}


def run(models, ids, condition, m, shots, seed):
    idx, f = cache[condition]
    x = (
        dict(stress(images(ids)))[condition]
        if full
        else f[torch.searchsorted(idx, ids)]
    )
    torch.manual_seed(seed)
    start = time.perf_counter()
    draws = []
    for j in range(m):
        base, model = models[j % len(models)]
        inputs = base(normalize(x)) if full else x
        draws.append(model(inputs, shots).softmax(1))
    elapsed = (time.perf_counter() - start) * 1000 / len(ids)
    return (*uncertainty(torch.stack(draws)), elapsed)


for seed in seeds:
    tr, val, test = split(seed)
    for part, indices in zip(("train", "validation", "test"), (tr, val, test)):
        folds.extend({"seed": seed, "index": int(i), "split": part} for i in indices)
    empty = torch.where(labels < 0)[0]
    ids = torch.cat([test, empty])
    n = len(test)
    models = {}
    for name in variants:
        path = root / f"{seed}-{name}.pt"
        if seed != 41 and name not in list(variants)[:6]:
            continue
        chk = torch.load(path, weights_only=True)
        model = Modulator(chk["kind"], len(classes), **chk["options"])
        model.load_state_dict(chk["weights"])
        model.eval()
        model.head[1].train()
        base = None
        if full:
            base = encoder().eval()
            base.load_state_dict(chk["encoder"])
        models[name] = [(base, model)]
        resources.append(
            {
                "seed": seed,
                "model": name,
                "params": sum(p.numel() for p in model.parameters()),
                "epoch": chk["epoch"],
                "seconds": chk["seconds"],
                "val_loss": chk["validation"],
                "alpha_c": float(model.alpha[0]) if name != "plain" else 0,
                "alpha_s": float(model.alpha[1]) if name != "plain" else 0,
            }
        )
    models["ensemble"] = models["classical"] + models["member2"] + models["member3"]
    for name, nets in models.items():
        if name.startswith("member"):
            continue
        main = name in ["plain", "quantum", "classical", "mps", "ensemble"]
        for shots in [0, 64, 256, 1024] if name == "quantum" else [0]:
            for m in [1, 3, 6, 10] if main and name != "ensemble" else [6]:
                p, h, mi, u, ms = run(nets, ids, "clean", m, shots, seed + 900)
                v = run(nets, val, "clean", m, shots, seed + 800)[3]
                tau = float(v.quantile(0.9))
                keep = u[:n] <= tau
                meta = {"seed": seed, "model": name, "shots": shots, "passes": m}
                records.append(
                    dict(
                        **meta,
                        slice="all",
                        count=n,
                        ms_image=ms,
                        threshold=tau,
                        coverage=float(keep.float().mean()),
                        retained_accuracy=float(
                            (p[:n].argmax(1) == labels[test])[keep].float().mean()
                        ),
                        **score(labels[test], p[:n], u[:n]),
                        **ood(u[:n], u[n:]),
                    )
                )
                if m != 6 or shots or not main:
                    continue
                for i, j in enumerate(ids):
                    predictions.append(
                        dict(
                            **meta,
                            index=int(j),
                            target=int(labels[j]),
                            entropy=float(h[i]),
                            mi=float(mi[i]),
                            uncertainty=float(u[i]),
                            abstain=bool(u[i] > tau),
                            **dict(zip(classes, p[i].tolist())),
                        )
                    )
                for key, mask in {
                    "day": day,
                    "night": ~day,
                    "head": labels == labels[tr].bincount().argmax(),
                    "tail": labels == labels[tr].bincount().argmin(),
                }.items():
                    sel = mask[test]
                    records.append(
                        dict(
                            **meta,
                            slice=key,
                            count=int(sel.sum()),
                            **score(labels[test][sel], p[:n][sel], u[:n][sel]),
                        )
                    )
                for key in sorted(cache):
                    if key != "clean":
                        a, _, _, b, _ = run(nets, test, key, m, shots, seed + 900)
                        records.append(
                            dict(
                                **meta, slice=key, count=n, **score(labels[test], a, b)
                            )
                        )
    print(seed, flush=True)
for file, values in [
    ("splits", folds),
    ("scores", records),
    ("predictions", predictions),
    ("training", resources),
]:
    pd.DataFrame(values).to_csv(out / (file + ".csv"), index=False)
