import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models
from torchvision import transforms as T

rows = json.loads(Path("manifest.json").read_bytes())
classes = sorted({r["label"] for r in rows} - {"empty"})
labels = torch.tensor([classes.index(r["label"]) if r["box"] else -1 for r in rows])
day = torch.tensor([r["light"] == "day" for r in rows])
seeds = range(41, 46)


def split(seed):
    rng = np.random.default_rng(seed)
    folds = [[], [], []]
    for c in range(len(classes)):
        for light in (day, ~day):
            ids = rng.permutation(torch.where((labels == c) & light)[0].numpy())
            for fold, part in zip(
                folds, np.split(ids, [round(len(ids) * p) for p in (0.7, 0.85)])
            ):
                fold.extend(part)
    return [torch.tensor(f) for f in folds]


def encoder():
    return nn.Sequential(*list(models.resnet50(weights="DEFAULT").children())[:-2])


normalize = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def images(ids):
    return torch.stack([T.ToTensor()(Image.open(f"cache/{i}.png")) for i in ids])


def stress(x):
    yield "clean", x
    for s in [1, 2]:
        k = 4 * s + 1
        yield (
            f"blur{s}",
            nn.functional.avg_pool2d(
                x, (1, k), 1, (0, k // 2), count_include_pad=False
            ),
        )
        yield f"gamma{s}", x ** (1 + 0.5 * s)
        yield f"haze{s}", x * (1 - 0.2 * s) + 0.2 * s
        y = x.clone()
        d = 32 + 16 * s
        y[:, :, 112 - d : 112 + d, 112 - d : 112 + d] = torch.tensor(
            [0.18, 0.32, 0.12]
        )[:, None, None]
        yield f"occlusion{s}", y


@torch.no_grad()
def extract():
    torch.set_num_threads(4)
    net = encoder().eval()
    test = torch.unique(torch.cat([split(seed)[2] for seed in seeds]))
    for name, x in stress(images(range(len(rows)))):
        ids = torch.arange(len(rows)) if name == "clean" else test
        f = torch.cat([net(normalize(batch)) for batch in x[ids].split(12)])
        torch.save((ids, f), f"cache/{name}.pt")
        print(name, f.shape, flush=True)


if __name__ == "__main__":
    extract()
