import time

import numpy as np
import pandas as pd
import torch
from torch.profiler import ProfilerActivity, profile

from data import classes, encoder, images, normalize
from model import Modulator

torch.set_num_threads(3)
torch.set_grad_enabled(False)
base = encoder().eval()
x = normalize(images([0]))
f = base(x)


def flops(net, v):
    with profile(activities=[ProfilerActivity.CPU], with_flops=True) as trace:
        net(v)
    return sum(e.flops for e in trace.key_averages())


base_ops = flops(base, x)
base_params = sum(p.numel() for p in base.parameters())
results = []
for kind in ["plain", "classical", "mps", "quantum"]:
    model = Modulator(kind, len(classes)).eval()
    model.load_state_dict(
        torch.load(f"cache/pilot/41-{kind}.pt", weights_only=True)["weights"]
    )
    ops = flops(model, f)
    model.head[1].train()
    timings = []
    for _ in range(6):
        start = time.perf_counter()
        features = base(x)
        torch.stack([model(features).softmax(1) for _ in range(6)]).mean(0)
        timings.append(1000 * (time.perf_counter() - start))
    q = kind == "quantum"
    results.append(
        {
            "model": kind,
            "backbone_params": base_params,
            "additional_params": sum(p.numel() for p in model.parameters()),
            "encoder_profiled_flops": base_ops,
            "one_pass_profiled_flops": ops,
            "qubits": 4 if q else 0,
            "circuit_depth": 13 if q else 0,
            "cnot_per_pass": 8 if q else 0,
            "median_ms_encoder_plus_six_passes": np.median(timings[1:]),
        }
    )
pd.DataFrame(results).to_csv("results/pilot/resources.csv", index=False)
