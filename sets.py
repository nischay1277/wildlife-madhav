"""Single-pass review alternative. Fit the classifier without seeing calibration images."""

import math
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from backbones import dino
from data import images, labels, normalize, seeds, split


def cutoff(cal, alpha):
    if not 0 < alpha < 1:
        raise ValueError("Choose a miscoverage level strictly between zero and one")
    k = math.ceil((len(cal) + 1) * (1 - alpha))
    return cal.sort().values[k - 1].item() if k <= len(cal) else 1.0


def train_only(x, y):
    # Fixed 100 epochs. No checkpoint selection or temperature fitting on calibration examples.
    head = torch.nn.Linear(x.size(1), 3)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW(head.parameters(), lr=0.05)
    for _ in range(100):
        opt.zero_grad()
        F.cross_entropy(head(x), y, weight=1 / y.bincount().float()).backward()
        opt.step()
    return head


def assess(x, name):
    rows = []
    x = F.normalize(x)
    for seed in seeds:
        tr, val, test = split(seed)
        empty = torch.where(labels < 0)[0]
        net = train_only(x[tr], labels[tr])
        p = net(x).detach().softmax(1)
        loss = 1 - p[val, labels[val]]
        for alpha in [0.05, 0.1, 0.2]:
            q = cutoff(loss, alpha)
            sets = (1 - p) <= q
            accept = sets.sum(1) == 1
            ok = p.argmax(1) == labels
            rows.append(
                dict(
                    seed=seed,
                    encoder=name,
                    alpha=alpha,
                    cutoff=q,
                    correct_all=int(ok[test].sum()),
                    accepted=int(accept[test].sum()),
                    auto_errors=int((~ok[test] & accept[test]).sum()),
                    empty_accepted=int(accept[empty].sum()),
                    missing_true_label=int((~sets[test, labels[test]]).sum()),
                    no_candidates=int((sets[test].sum(1) == 0).sum()),
                    multiple_candidates=int((sets[test].sum(1) > 1).sum()),
                )
            )
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    path = Path("cache/cls_b.pth")
    if not path.exists():
        weights = torch.load("cache/vitb14.pth", map_location="cpu", weights_only=True)
        x = normalize(images(range(len(labels))))
        torch.save(torch.cat([dino(b, weights) for b in x.split(8)]), path)
    files = {"DINOv2-B14": path, "DINOv2-S14": "cache/dino_features.pth"}
    results = assess(
        torch.load("cache/clean.pt", weights_only=True)[1].mean((2, 3)), "ResNet50"
    )
    for name, file in files.items():
        results.extend(assess(torch.load(file, weights_only=True), name))
    pd.DataFrame(results).to_csv("results/extension/sets.csv", index=False)
