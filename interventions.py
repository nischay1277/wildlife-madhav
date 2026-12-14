"""Frozen checkpoint interventions with identical head dropout across conditions."""

from pathlib import Path

import pandas as pd
import torch

from data import labels, seeds, split
from metrics import score, uncertainty
from model import Modulator, exact, mixed

out = Path("results/extension")
out.mkdir(exist_ok=True, parents=True)
torch.set_num_threads(1)
torch.set_grad_enabled(False)
features = torch.load("cache/clean.pt", weights_only=True)[1]
effects = []
noise = []
for seed in seeds:
    m = Modulator("quantum", 3)
    m.load_state_dict(
        torch.load(f"cache/pilot/{seed}-quantum.pt", weights_only=True)["weights"]
    )
    m.eval()
    m.head[1].train()
    train, _, test = split(seed)
    f = features[test]
    theta = m.theta.double()
    z = m.angles(f).double()
    ref = exact(z, theta).float() @ m.sign
    avg = (
        (exact(m.angles(features[train]), m.theta).float() @ m.sign)
        .mean(0)
        .expand_as(ref)
    )
    shifted = theta.clone()
    shifted[-1, :, 1] += torch.tensor([1.0, 2.0, 3.0, 4.0])
    delta = (exact(z, theta) - exact(z, shifted)).abs().max().item()
    assert delta < 1e-10

    def evaluate(e):
        torch.manual_seed(seed + 900)
        draws = torch.stack([m(f, override=e).softmax(1) for _ in range(6)])
        p, _, _, u = uncertainty(draws)
        return p, score(labels[test], p, u)

    base, _ = evaluate(ref)
    for method, value in [
        ("original", ref),
        ("training_mean", avg),
        ("zero", torch.zeros_like(ref)),
        ("no_entanglers", exact(z, theta, "none").float() @ m.sign),
        ("untrained_angles", exact(z, torch.zeros_like(theta)).float() @ m.sign),
        ("bypass_both_gates", ref),
    ]:
        if method == "bypass_both_gates":
            alpha = m.alpha.clone()
            m.alpha.zero_()
        p, stats = evaluate(value)
        if method == "bypass_both_gates":
            m.alpha.copy_(alpha)
        effects.append(
            dict(
                seed=seed,
                intervention=method,
                changed=int((p.argmax(1) != base.argmax(1)).sum()),
                mean_tv=float((p - base).abs().sum(1).mean() / 2),
                final_rz_max_delta=delta,
                **stats,
            )
        )
    pd.DataFrame(effects).to_csv(out / "interventions.csv", index=False)
    vals = {}
    for scale in [0.0, 0.5, 1.0, 2.0, 4.0]:
        read = 0.02 if scale else 0.0
        e = (
            torch.stack([mixed(x, theta, noise=scale, readout=read) for x in z]).float()
            @ m.sign
        )
        if scale == 0:
            torch.testing.assert_close(e, ref, atol=1e-5, rtol=1e-5)
        vals[scale] = e / (1 - 2 * read)
        methods = {"raw": e, "corrected": vals[scale]}
        if scale >= 1:
            methods["zne"] = 2 * vals[scale / 2] - vals[scale]
        for method, value in methods.items():
            p, stats = evaluate(value)
            noise.append(
                dict(
                    seed=seed,
                    upper_scale=scale,
                    method=method,
                    mean_abs_drift=float((value - ref).abs().mean()),
                    changed=int((p.argmax(1) != base.argmax(1)).sum()),
                    **stats,
                )
            )
    pd.DataFrame(noise).to_csv(out / "mitigation.csv", index=False)
