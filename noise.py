from pathlib import Path

import pandas as pd
import torch

from data import classes, labels, split
from metrics import score, uncertainty
from model import Modulator, exact, mixed

torch.set_grad_enabled(False)
torch.set_num_threads(2)
out = Path("results/pilot")
out.mkdir(exist_ok=True, parents=True)
seed = 41
m = Modulator("quantum", len(classes))
m.load_state_dict(torch.load("cache/pilot/41-quantum.pt", weights_only=True)["weights"])
m.eval()
m.head[1].train()
test = split(seed)[2]
f = torch.load("cache/clean.pt", weights_only=True)[1][test]
z = m.angles(f)
ref = exact(z, m.theta).float() @ m.sign
results = []
for factor in [0.0, 0.5, 1.0, 2.0, 4.0]:
    read = 0.02 if factor else 0.0
    e = (
        torch.stack(
            [mixed(x.double(), m.theta.double(), noise=factor, readout=read) for x in z]
        ).float()
        @ m.sign
    )
    if not factor:
        torch.testing.assert_close(ref, e, atol=1e-5, rtol=1e-5)
    for method, values in [("raw", e), ("corrected", e / (1 - 2 * read))]:
        torch.manual_seed(seed + 900)
        draws = torch.stack([m(f, override=values).softmax(1) for _ in range(6)])
        p, _, _, u = uncertainty(draws)
        results.append(
            dict(
                scale=factor,
                method=method,
                readout=read,
                mean_abs_drift=float((values - ref).abs().mean()),
                **score(labels[test], p, u),
            )
        )
    print(factor, flush=True)
pd.DataFrame(results).to_csv(out / "noise.csv", index=False)
