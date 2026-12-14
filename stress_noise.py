"""Repeat perturbation evaluation under unit noise on the first split."""

from pathlib import Path

import pandas as pd
import torch

from data import classes, labels, split
from metrics import score, uncertainty
from model import Modulator, mixed

torch.set_grad_enabled(False)
torch.set_num_threads(2)
seed = 41
m = Modulator("quantum", len(classes))
m.load_state_dict(torch.load("cache/pilot/41-quantum.pt", weights_only=True)["weights"])
m.eval()
m.head[1].train()
test = split(seed)[2]
results = []
for path in sorted(Path("cache").glob("*.pt")):
    if path.name == "md5a.pt":
        continue
    idx, features = torch.load(path, weights_only=True)
    f = features[torch.searchsorted(idx, test)]
    e = (
        torch.stack(
            [
                mixed(x.double(), m.theta.double(), noise=1.0, readout=0.02)
                for x in m.angles(f)
            ]
        ).float()
        @ m.sign
    )
    for mode, value in [("ideal", None), ("noisy", e), ("corrected", e / 0.96)]:
        torch.manual_seed(seed + 900)
        draws = torch.stack([m(f, override=value).softmax(1) for _ in range(6)])
        p, _, _, u = uncertainty(draws)
        results.append(dict(slice=path.stem, mode=mode, **score(labels[test], p, u)))
pd.DataFrame(results).to_csv("results/pilot/noisy_slices.csv", index=False)
