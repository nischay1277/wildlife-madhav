"""Five-seed component ablations on frozen DINOv2-B spatial features."""

from pathlib import Path

import pandas as pd
import torch

from compare import draw
from data import labels, seeds, split
from metrics import score, uncertainty
from model import Modulator, exact
from train import fit, variants

torch.set_num_threads(1)
out = Path("results/extension")
x = torch.load("cache/maps_b.pth", weights_only=True)
torch.manual_seed(52)
t = torch.randn((2, 4, 2), dtype=torch.float64)
z = torch.rand((32, 4), dtype=torch.float64) * torch.pi
sign = Modulator("quantum", 3, c=8).sign.double()
rows = []
for rotated in (False, True):
    jac = torch.autograd.functional.jacobian(
        lambda w: exact(z, w, rotate_basis=rotated) @ sign, t, vectorize=True
    ).reshape(-1, 16)
    for j, value in enumerate(jac.norm(dim=0)):
        rows.append(
            dict(
                rotated=rotated,
                layer=j // 8 + 1,
                wire=(j // 2) % 4,
                gate="RZ" if j % 2 else "RY",
                sensitivity=float(value),
            )
        )
pd.DataFrame(rows).to_csv(out / "sensitivity.csv", index=False)
settings = {
    k: variants[k]
    for k in ["quantum", "linear", "none", "rx", "channel", "spatial", "nonzero"]
}
settings["rotated"] = {"rotate_basis": True}
settings["rotated_no_cnot"] = {"rotate_basis": True, "topology": "none"}
results = []
for name, opt in settings.items():
    for seed in seeds:
        tr, v, test = split(seed)
        torch.manual_seed(seed)
        path = Path("cache/b_heads", f"{seed}-quantum.pth")
        if name == "quantum" and path.exists():
            chk = torch.load(path, weights_only=True)
        else:
            chk = fit(seed, "quantum", x, cohort=(tr, v, labels), c=x.size(1), **opt)
        net = Modulator("quantum", 3, c=x.size(1), **opt)
        net.load_state_dict(chk["weights"])
        ids = torch.cat([test, torch.where(labels < 0)[0]])
        p, _, _, u = uncertainty(draw(net, x[ids], seed + 900)[:6])
        n = len(test)
        results.append(
            dict(
                model=name,
                seed=seed,
                epoch=chk["epoch"],
                **score(labels[test], p[:n], u[:n]),
            )
        )
        pd.DataFrame(results).to_csv(out / "components.csv", index=False)
