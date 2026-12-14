"""Compare frozen encoders with the same linear probe on identical splits."""

from pathlib import Path

import pandas as pd
import requests
import torch
import torch.nn.functional as F

from data import images, labels, normalize, seeds, split
from metrics import score


@torch.no_grad()
def dino(x, w, spatial=False):
    width = w["cls_token"].size(-1)

    # ViT-S/14, 224 px. Bicubic interpolation with the original 0.1 offset.
    def linear(x, name):
        return F.linear(x, w[name + ".weight"], w[name + ".bias"])

    def norm(x, name):
        return F.layer_norm(x, (width,), w[name + ".weight"], w[name + ".bias"], 1e-6)

    b = len(x)
    x = F.conv2d(x, w["patch_embed.proj.weight"], w["patch_embed.proj.bias"], stride=14)
    x = torch.cat([w["cls_token"].expand(b, -1, -1), x.flatten(2).transpose(1, 2)], 1)
    pos = w["pos_embed"]
    patches = pos[:, 1:].transpose(1, 2).reshape(1, width, 37, 37)
    patches = F.interpolate(
        patches, scale_factor=16.1 / 37, mode="bicubic", align_corners=False
    )
    x = x + torch.cat([pos[:, :1], patches.flatten(2).transpose(1, 2)], 1)
    for i in range(12):
        key = f"blocks.{i}."
        q, k, v = (
            linear(norm(x, key + "norm1"), key + "attn.qkv")
            .reshape(b, 257, 3, width // 64, 64)
            .permute(2, 0, 3, 1, 4)
        )
        a = (
            F.scaled_dot_product_attention(q, k, v)
            .transpose(1, 2)
            .reshape(b, 257, width)
        )
        x = x + w[key + "ls1.gamma"] * linear(a, key + "attn.proj")
        hidden = F.gelu(linear(norm(x, key + "norm2"), key + "mlp.fc1"))
        x = x + w[key + "ls2.gamma"] * linear(hidden, key + "mlp.fc2")
    x = norm(x, "norm")
    if spatial:
        patches = x[:, 1:].transpose(1, 2).reshape(b, width, 16, 16)
        return F.adaptive_avg_pool2d(patches, (7, 7)), x[:, 0]
    return x[:, 0]


def probe(x, name):
    # L2-normalized features and identical fixed training budget. Validation NLL selects epoch.
    x = F.normalize(x)
    records = []
    for seed in seeds:
        tr, v, t = split(seed)
        head = torch.nn.Linear(x.size(1), 3)
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        opt = torch.optim.AdamW(head.parameters(), lr=0.05)
        best = float("inf")
        for epoch in range(200):
            opt.zero_grad()
            F.cross_entropy(
                head(x[tr]), labels[tr], weight=1 / labels[tr].bincount().float()
            ).backward()
            opt.step()
            with torch.no_grad():
                val = F.cross_entropy(head(x[v]), labels[v]).item()
                if val < best:
                    best = val
                    chosen = epoch + 1
                    params = {k: p.clone() for k, p in head.state_dict().items()}
        head.load_state_dict(params)
        p = head(x[t]).detach().softmax(1)
        records.append(
            dict(
                seed=seed,
                encoder=name,
                epoch=chosen,
                **score(labels[t], p, 1 - p.max(1).values),
            )
        )
    return records


if __name__ == "__main__":
    torch.set_num_threads(2)
    path = Path("cache/vits14.pth")
    if not path.exists():
        r = requests.get(
            "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
            timeout=120,
        )
        r.raise_for_status()
        path.write_bytes(r.content)
    w = torch.load(path, weights_only=True, map_location="cpu")
    x = normalize(images(range(len(labels))))
    feats = torch.cat([dino(b, w) for b in x.split(10)])
    torch.save(feats, "cache/dino_features.pth")
    resnet = torch.load("cache/clean.pt", weights_only=True)[1].mean((2, 3))
    result = pd.DataFrame(probe(resnet, "ResNet50") + probe(feats, "DINOv2-S14"))
    Path("results/extension").mkdir(exist_ok=True, parents=True)
    result.to_csv("results/extension/backbones.csv", index=False)
    print(result.groupby("encoder").accuracy.mean())
