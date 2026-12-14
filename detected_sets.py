"""One-pass DINOv2-Base with a detector before the decision rule."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from backbones import dino
from data import day, labels, normalize, seeds
from sets import cutoff, train_only

torch.set_num_threads(1)
root = Path("results/extension")
det = json.loads((root / "md5a.json").read_bytes())
passed = torch.tensor([d["confidence"] >= 0.60 for d in det])
path = Path("cache/cls_md.pth")
if not path.exists():
    weights = torch.load("cache/vitb14.pth", map_location="cpu", weights_only=True)
    vectors = []
    for j in range(0, len(det), 8):
        batch = torch.stack(
            [
                to_tensor(Image.open(f"cache/mdcrop/{i}.png"))
                for i in range(j, min(j + 8, len(det)))
            ]
        )
        vectors.append(dino(normalize(batch), weights))
    torch.save(torch.cat(vectors), path)
x = torch.nn.functional.normalize(torch.load(path, weights_only=True))
records = []
for seed in seeds:
    rng = np.random.default_rng(seed)
    parts = [[], [], []]
    for c in range(3):
        for light in (day, ~day):
            ids = rng.permutation(
                torch.where((labels == c) & light & passed)[0].numpy()
            )
            for fold, items in zip(
                parts, np.split(ids, [round(len(ids) * q) for q in (0.7, 0.85)])
            ):
                fold.extend(items)
    tr, v, test = [torch.tensor(a) for a in parts]
    p = train_only(x[tr], labels[tr])(x).detach().softmax(1)
    for alpha in [0.05, 0.10, 0.20]:
        q = cutoff(1 - p[v, labels[v]], alpha)
        sets = 1 - p <= q
        accept = (sets.sum(1) == 1) & passed
        for i in torch.cat([test, torch.where(~passed | (labels < 0))[0]]).tolist():
            records.append(
                dict(
                    seed=seed,
                    index=i,
                    alpha=alpha,
                    threshold=q,
                    target=int(labels[i]),
                    detected=bool(passed[i]),
                    accepted=bool(accept[i]),
                    candidates=int(sets[i].sum()) if passed[i] else 0,
                    prediction=int(p[i].argmax()) if passed[i] else -1,
                )
            )
pd.DataFrame(records).to_csv(root / "detected_sets.csv", index=False)
