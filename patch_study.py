"""Paired frozen-encoder patch attention and validation-fitted routing."""

import sys
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from metrics import score

OUT = Path("results/patch")
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
bits = torch.arange(16)
sign = 1.0 - 2 * ((bits[:, None] >> torch.arange(3, -1, -1)) % 2)
perm = bits.clone()
for i in range(4):
    perm ^= ((perm >> (3 - i)) & 1) << (3 - ((i + 1) % 4))
inverse = perm.argsort()


def expectations(z, theta):
    # Exact four-qubit state vector. Wire zero is most significant.
    local = torch.stack([(z / 2).cos(), (z / 2).sin()], -1)
    vec = local[:, 0]
    for i in range(1, 4):
        vec = (vec[:, :, None] * local[:, None, i]).flatten(1)
    vec = vec.to(torch.complex128 if z.dtype == torch.float64 else torch.complex64)
    for layer in theta:
        a, b = layer.T / 2
        ry = torch.stack([a.cos(), -a.sin(), a.sin(), a.cos()], 1).reshape(4, 2, 2)
        gates = ry * torch.exp(1j * torch.stack([-b, b], 1))[:, :, None]
        op = gates[0]
        for g in gates[1:]:
            op = torch.kron(op, g)
        vec = (vec @ op.T)[:, inverse]
    # Fixed basis change exposes final phases.
    t = z.new_tensor(torch.pi / 8)
    h = torch.stack([t.cos(), -t.sin(), t.sin(), t.cos()]).reshape(2, 2)
    hh = torch.kron(h, h)
    vec = vec @ torch.kron(hh, hh).T.to(vec.dtype)
    return vec.abs().square() @ sign.to(z)


class Local(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        self.reduce = nn.Linear(width, 4)
        self.weight = nn.Linear(4, 1, bias=False)
        self.read = nn.Linear(width, 3, bias=False)
        nn.init.zeros_(self.read.weight)
        self.theta = nn.Parameter(torch.randn(2, 4, 2) * 0.15)

    def forward(self, x):
        angles = torch.pi * self.reduce(x).sigmoid().reshape(-1, 4)
        if self.kind == "quantum":
            code = expectations(angles, self.theta)
        else:
            a, b = self.theta
            code = (F.silu(angles @ a) @ b.T).tanh()
        weights = self.weight(code).reshape(x.size(0), -1).softmax(1)
        return self.read(F.normalize((x * weights[:, :, None]).sum(1)))


def fit(tr, v, y, x, head, base, epochs, lr, *, return_head=False):
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    weights = 1 / y[tr].bincount().float()
    best = 1e9
    for j in range(epochs):
        opt.zero_grad()
        logits = base[tr] + head(x[tr])
        loss = F.cross_entropy(logits, y[tr], weight=weights)
        loss.backward()
        opt.step()
        with torch.no_grad():
            val = F.cross_entropy(base[v] + head(x[v]), y[v]).item()
            if val < best:
                best = val
                state = {k: p.clone() for k, p in head.state_dict().items()}
    head.load_state_dict(state)
    if return_head:
        return head
    with torch.no_grad():
        return base + head(x)


def probe(x, tr, v, y):
    head = nn.Linear(x.size(1), 3)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return fit(tr, v, y, F.normalize(x), head, torch.zeros(len(x), 3), 200, 0.05)


def route(base, refined, v, y):
    # Fit the maximum probability cutoff from validation NLL; allow no refinement.
    confidence = base.softmax(1).amax(1)
    candidates = [-1.0] + [
        float(confidence[v].quantile(q)) for q in [0.1, 0.25, 0.5, 0.75, 1.0]
    ]

    def loss(c):
        return float(
            F.cross_entropy(
                torch.where((confidence[v] <= c)[:, None], refined[v], base[v]), y[v]
            )
        )

    threshold = min(candidates, key=loss)
    active = confidence <= threshold
    return torch.where(active[:, None], refined, base), active, threshold


def load(name, key):
    if name == "fusion":
        bio_grid, bio_global = load("bioclip", key)
        dino_grid, dino_global = load("dino3b", key)
        return torch.cat(
            [F.normalize(bio_grid, dim=1), F.normalize(dino_grid, dim=1)], 1
        ), torch.cat([F.normalize(bio_global), F.normalize(dino_global)], 1)
    if name == "dino2" and key == "serengeti":
        return tuple(
            torch.load(f"cache/{file}.pth", weights_only=True)
            for file in ["maps_b", "cls_b"]
        )
    return torch.load(f"cache/{name}_{key}.pth", weights_only=True)


def study(name, key):
    grid, cls = load(name, key)

    # Preserve the whole-image descriptor; score 3x3 regional summaries.
    def regions(sizes):
        x = torch.cat(
            [F.adaptive_avg_pool2d(grid, (n, n)).flatten(2) for n in sizes], dim=2
        ).transpose(1, 2)
        return F.layer_norm(x, (x.size(2),))

    single = regions([3])
    multiscale = regions([1, 2, 3])
    folds = pd.read_csv(
        "results/extension/"
        + ("resnet" if key == "serengeti" else "iwild")
        + "_splits.csv"
    )
    rows, details = [], []
    for seed, fold in folds.groupby("seed"):
        y = torch.full((len(cls),), -1, dtype=torch.long)
        y[fold["index"].to_numpy()] = torch.tensor(fold.target.to_numpy())
        tr, v, t = [
            torch.tensor(fold.loc[fold.split == s, "index"].values)
            for s in ["train", "val", "test"]
        ]
        assert len(tr) == 168 and len(v) == len(t) == 36
        base = probe(cls, tr, v, y)

        def save(tag, z, active=None, cut=None):
            p = z[t].softmax(1)
            row = dict(
                seed=seed,
                method=tag,
                cutoff=cut,
                routed=int(active[t].sum()) if active is not None else 0,
            )
            rows.append({**row, **score(y[t], p, 1 - p.amax(1))})
            for j, i in enumerate(t.tolist()):
                details.append(
                    dict(
                        seed=seed,
                        method=tag,
                        index=i,
                        target=int(y[i]),
                        pred=int(p[j].argmax()),
                        active=int(active[i]) if active is not None else 0,
                        **dict(zip(["p0", "p1", "p2"], p[j].tolist())),
                    )
                )

        save("global", base)
        save(
            "global_mean",
            probe(
                torch.cat([F.normalize(cls), F.normalize(grid.mean((2, 3)))], 1),
                tr,
                v,
                y,
            ),
        )

        def refine(kind, x, tag):
            torch.manual_seed(seed)
            model = Local(x.size(2), kind)
            fit(tr, v, y, x, model, base, 35, 0.008, return_head=True)
            with torch.no_grad():
                refined = base + model(x)
                replay, active, cutoff = route(base, refined, v, y)
                # Recompute through the actual conditional path for routed examples.
                conditional = base.clone()
                if active.any():
                    conditional[active] += model(x[active])
                torch.testing.assert_close(conditional, replay, rtol=1e-5, atol=1e-6)
            save(tag, refined, torch.ones(len(y), dtype=torch.bool))
            save(tag + "_route", conditional, active, cutoff)

        for kind in ["classical", "quantum"]:
            refine(kind, single, kind)
            refine(kind, multiscale, kind + "_multiscale")
        pd.DataFrame(rows).to_csv(OUT / f"{name}_{key}.csv", index=False)
        pd.DataFrame(details).to_csv(OUT / f"{name}_{key}_pred.csv", index=False)
    print(name, key, pd.DataFrame(rows).groupby("method").accuracy.mean(), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        for key in ("serengeti", "iwild"):
            study(name, key)
