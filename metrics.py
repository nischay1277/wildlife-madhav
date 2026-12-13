import numpy as np
import torch
from scipy.stats import rankdata


def uncertainty(p):
    def h(v):
        return -(v * v.clamp_min(1e-12).log()).sum(-1)

    mean = p.mean(0)
    entropy = h(mean)
    mi = entropy - h(p).mean(0)
    return mean, entropy, mi, (entropy + mi) / 2


def score(y, p, u):
    conf, pred = p.max(1)
    ok = (pred == y).float()
    f1, recall = [], []
    for c in y.unique():
        tp = ((pred == c) & (y == c)).sum()
        f1.append(2 * tp / ((pred == c).sum() + (y == c).sum()))
        recall.append(tp / (y == c).sum())
    risk = (1 - ok[u.argsort()]).cumsum(0) / torch.arange(1, len(y) + 1)
    ece = sum(
        (conf[m] - ok[m]).sum().abs()
        for m in [(conf * 10).long().clamp_max(9) == j for j in range(10)]
    ) / len(y)
    metrics = {
        "accuracy": ok.mean(),
        "macro_f1": torch.stack(f1).mean(),
        "balanced": torch.stack(recall).mean(),
        "ece": ece,
        "brier": ((p - torch.nn.functional.one_hot(y, p.shape[1])) ** 2).sum(1).mean(),
        "nll": -p[range(len(y)), y].clamp_min(1e-12).log().mean(),
        "aurc": risk.mean(),
    }
    for pct in [80, 90]:
        n = round(len(y) * pct / 100)
        metrics[f"risk{pct}"] = risk[n - 1]
        metrics[f"aurc{pct}"] = risk[:n].mean()
    return {k: float(v) for k, v in metrics.items()}


def ood(known, empty):
    n, m = len(known), len(empty)
    vals = torch.cat([known, empty]).numpy()
    auc = (rankdata(vals)[n:].sum() - m * (m + 1) / 2) / (n * m)
    hits = np.argsort(-vals) >= n
    return {
        "auroc": auc,
        "aupr": (hits.cumsum() / np.arange(1, n + m + 1))[hits].mean(),
    }
