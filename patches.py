"""Build spatial feature maps for both DINOv2 sizes, plus a CLS probe."""

from pathlib import Path

import pandas as pd
import requests
import torch

from backbones import dino, probe
from data import images, labels, normalize

torch.set_num_threads(2)
out = Path("results/extension")
out.mkdir(exist_ok=True, parents=True)
batch = normalize(images(range(len(labels))))
for size in ["s", "b"]:
    key = "vit" + size + "14"
    dest = Path("cache", key + ".pth")
    if not dest.exists():
        r = requests.get(
            f"https://dl.fbaipublicfiles.com/dinov2/dinov2_{key}/dinov2_{key}_pretrain.pth",
            timeout=180,
        )
        r.raise_for_status()
        dest.write_bytes(r.content)
    w = torch.load(dest, map_location="cpu", weights_only=True)
    maps, cls = zip(*(dino(x, w, True) for x in batch.split(8)))
    x = torch.cat(cls)
    torch.save(x, f"cache/cls_{size}.pth")
    if size == "s" and Path("cache/dino_features.pth").exists():
        torch.testing.assert_close(
            x,
            torch.load("cache/dino_features.pth", weights_only=True),
            atol=2e-4,
            rtol=2e-4,
        )
    torch.save(torch.cat(maps), f"cache/maps_{size}.pth")
    pd.DataFrame(probe(x, "DINOv2-" + size.upper() + "14")).to_csv(
        out / f"probe_{size}.csv", index=False
    )
    del w
