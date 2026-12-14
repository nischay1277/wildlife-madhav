"""End-to-end 25 epoch paired pilot. Select checkpoints using validation loss."""

import time
from pathlib import Path

import pandas as pd
import torch

from data import encoder, images, labels, normalize, split
from metrics import score, uncertainty
from model import Modulator
from train import fit

torch.set_num_threads(4)
cache = Path("cache")
out = Path("results/extension")
out.mkdir(parents=True, exist_ok=True)
(cache / "full").mkdir(exist_ok=True)
features = torch.load(cache / "clean.pt", weights_only=True)[1]
seed = 41
_, v, t = split(seed)
records = []
for kind in ["quantum", "classical"]:
    torch.manual_seed(seed)
    path = cache / "full" / f"{seed}-{kind}.pt"
    if not path.exists():
        start = time.perf_counter()
        chk = fit(seed, kind, features, True)
        chk["seconds"] = time.perf_counter() - start
        torch.save(chk, path)
    chk = torch.load(path, weights_only=True)
    base = encoder().eval()
    base.load_state_dict(chk["encoder"])
    model = Modulator(kind, 3).eval()
    model.load_state_dict(chk["weights"])
    model.head[1].train()
    with torch.no_grad():

        def predict(ids, offset, base=base, model=model):
            f = torch.cat([base(normalize(images(b))) for b in ids.split(12)])
            torch.manual_seed(seed + offset)
            return uncertainty(torch.stack([model(f).softmax(1) for _ in range(6)]))

        tau = predict(v, 800)[3].quantile(0.9)
        p, _, _, u = predict(t, 900)
        records.append(
            dict(
                model=kind,
                seed=seed,
                selected_epoch=chk["epoch"],
                seconds=chk["seconds"],
                validation=chk["validation"],
                accepted=int((u <= tau).sum()),
                **score(labels[t], p, u),
            )
        )
        pd.DataFrame(records).to_csv(out / "finetune.csv", index=False)
    del base, model, chk

history = Path("cache/full_progress.csv")
if history.exists():
    pd.read_csv(
        history, names=["seed", "model", "epoch", "validation_loss", "timestamp"]
    ).drop(columns="timestamp").drop_duplicates(
        ["seed", "model", "epoch"], keep="last"
    ).to_csv(out / "epochs.csv", index=False)
