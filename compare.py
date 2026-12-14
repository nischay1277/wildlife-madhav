"""Paired six-pass models and validation-fitted selective policies on four feature sets."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from adaptive import BUDGETS, fit_policy, probabilities, route
from data import day, encoder, labels, normalize, seeds, split
from metrics import ood, score, uncertainty
from model import Modulator
from train import fit

out = Path("results/extension")
out.mkdir(exist_ok=True, parents=True)
torch.set_num_threads(1)


def cohort(key):
    if key in ("resnet", "s", "b"):
        x = (
            torch.load("cache/clean.pt", weights_only=True)[1]
            if key == "resnet"
            else torch.load(f"cache/maps_{key}.pth", weights_only=True)
        )
        return x, labels, day, split
    if key == "iwild":
        rows = json.loads(Path("results/iwildcam/sample.json").read_bytes())
        names = sorted({i["label"] for i in rows} - {"empty", "ambiguous"})
        y = torch.tensor(
            [
                names.index(i["label"])
                if i["label"] in names
                else -1
                if i["label"] == "empty"
                else -2
                for i in rows
            ]
        )
        light = torch.tensor([i["light"] == "day" for i in rows])
        folder = "iwild"
    elif key == "md":
        rows = json.loads((out / "md5a.json").read_bytes())
        assert len(rows) == len(labels)
        y = labels.clone()
        y[(y >= 0) & torch.tensor([i["confidence"] < 0.60 for i in rows])] = -2
        light = day
        folder = "mdcrop"
    else:
        raise ValueError(key)

    def partitions(seed):
        rng = np.random.default_rng(seed)
        parts = [[], [], []]
        for c in range(3):
            for d in [light, ~light]:
                ids = rng.permutation(torch.where((y == c) & d)[0].numpy())
                for part, idx in zip(
                    parts, np.split(ids, [round(len(ids) * q) for q in [0.7, 0.85]])
                ):
                    assert len(idx) > 0
                    part.extend(idx)
        return [torch.tensor(idx) for idx in parts]

    path = Path("cache", key + "_features.pth")
    if not path.exists():
        with torch.no_grad():
            net = encoder().eval().to(memory_format=torch.channels_last)
            maps = []
            for i in range(0, len(rows), 8):
                imgs = torch.stack(
                    [
                        to_tensor(Image.open(f"cache/{folder}/{j}.png"))
                        for j in range(i, min(i + 8, len(rows)))
                    ]
                )
                maps.append(
                    net(normalize(imgs).contiguous(memory_format=torch.channels_last))
                )
            torch.save(torch.cat(maps), path)
    return torch.load(path, weights_only=True), y, light, partitions


@torch.no_grad()
def draw(model, f, seed):
    # In the noiseless protocol only head dropout changes. Cache the deterministic representation.
    captured = []
    hook = model.head[0].register_forward_pre_hook(
        lambda _, args: captured.append(args[0])
    )
    model.eval()
    model(f)
    hook.remove()
    model.head[1].train()
    torch.manual_seed(seed)
    return torch.stack([model.head(captured[0]).softmax(1) for _ in range(10)])


def measure(key):
    x, y, light, parts = cohort(key)
    table, settings, decisions, assignments = [], [], [], []
    root = Path("cache", key + "_heads")
    root.mkdir(exist_ok=True)
    for seed in seeds:
        tr, v, test = parts(seed)
        n = len(test)
        ids = torch.cat([test, torch.where(y < 0)[0]])
        for role, indices in zip(["train", "val", "test"], [tr, v, test]):
            assignments.extend(
                dict(
                    seed=seed,
                    split=role,
                    index=int(i),
                    target=int(y[i]),
                    day=bool(light[i]),
                )
                for i in indices
            )
        for kind in ["plain", "classical", "quantum"]:
            torch.manual_seed(seed)
            ck = root / f"{seed}-{kind}.pth"
            if not ck.exists():
                chk = fit(seed, kind, x, c=x.size(1), cohort=(tr, v, y))
                torch.save(chk, ck)
            chk = torch.load(ck, weights_only=True)
            net = Modulator(kind, 3, c=x.size(1))
            net.load_state_dict(chk["weights"])
            val = draw(net, x[v], seed + 800)
            draws = draw(net, x[ids], seed + 900)
            meta = dict(seed=seed, model=kind, selected_epoch=chk["epoch"])
            target = y[test].numpy()

            def record(name, p, counts, review, u, cost=0.10):
                correct = p[:n].argmax(1) == target
                keep = ~review[:n]
                errors = int((~correct & keep).sum())
                budget = max(1, round(0.9 * n))
                top = np.argsort(u[:n], kind="stable")[:budget]
                result = dict(
                    **meta,
                    policy=name,
                    n=n,
                    passes=counts[:n].mean(),
                    coverage=keep.mean(),
                    auto_errors=errors,
                    accepted=int(keep.sum()),
                    review_count=int((~keep).sum()),
                    accepted_acc=correct[keep].mean() if keep.any() else np.nan,
                    cost=(errors + cost * (~keep).sum() + 0.001 * counts[:n].sum()) / n,
                    fixed_n=budget,
                    fixed_errors=int((~correct[top]).sum()),
                    **score(y[test], torch.tensor(p[:n]), torch.tensor(u[:n])),
                )
                for code, tag in [(-1, "empty"), (-2, "ambiguous")]:
                    mask = y[ids].numpy() == code
                    if mask.any():
                        result[tag + "_review"] = review[mask].mean()
                        result[tag + "_auc"] = ood(
                            torch.tensor(u[:n]), torch.tensor(u[mask])
                        )["auroc"]
                table.append(result)
                if name in ["fixed6", "adaptive"]:
                    for j, idx in enumerate(ids):
                        decisions.append(
                            dict(
                                **meta,
                                policy=name,
                                index=int(idx),
                                target=int(y[idx]),
                                passes=int(counts[j]),
                                review=bool(review[j]),
                                prediction=int(p[j].argmax()),
                                score=u[j],
                                p0=p[j, 0],
                                p1=p[j, 1],
                                p2=p[j, 2],
                            )
                        )

            for m in BUDGETS:
                p, _, _, u = uncertainty(draws[:m])
                tau = uncertainty(val[:m])[3].quantile(0.9)
                record(
                    "fixed" + str(m),
                    p.numpy(),
                    np.full(len(ids), m),
                    (u > tau).numpy(),
                    u.numpy(),
                )
            for cost in [0.05, 0.10, 0.20]:
                policy = fit_policy(val.numpy(), y[v].numpy(), cost)
                for j, m in enumerate(BUDGETS):
                    settings.append(
                        dict(
                            **meta,
                            review_cost=cost,
                            m=m,
                            temperature=policy[0][j],
                            cutoff=policy[1][j],
                        )
                    )
                p, counts, review = route(
                    lambda m, active: draws[m - 1].numpy()[active], len(ids), 3, policy
                )
                record(
                    "adaptive" if cost == 0.1 else "adaptive" + str(cost),
                    p,
                    counts,
                    review,
                    1 - p.max(1),
                    cost,
                )
                if cost == 0.1:
                    calibrated = probabilities(draws.numpy(), policy[0])
                    for j, m in enumerate(BUDGETS):
                        risk = 1 - calibrated[j].max(1)
                        record(
                            "calibrated" + str(m),
                            calibrated[j],
                            np.full(len(ids), m),
                            risk > cost,
                            risk,
                        )
            for tag, records in [
                ("scores", table),
                ("settings", settings),
                ("decisions", decisions),
                ("splits", assignments),
            ]:
                pd.DataFrame(records).to_csv(out / f"{key}_{tag}.csv", index=False)


if __name__ == "__main__":
    for key in sys.argv[1:] or ["s", "b", "resnet", "iwild", "md"]:
        measure(key)
