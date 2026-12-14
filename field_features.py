from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from backbones import dino
from data import normalize


def images(key):
    for j in range(280 if key == "iwild" else 260):
        yield to_tensor(
            Image.open(
                Path("cache", "iwild" if key == "iwild" else "", f"{j}.png")
            ).convert("RGB")
        )


@torch.inference_mode()
def encode(key, model, preprocess, fn):
    x = torch.stack(list(images(key)))
    maps, cls = zip(*(fn(preprocess(b)) for b in x.split(8)))
    torch.save((torch.cat(maps), torch.cat(cls)), f"cache/{model}_{key}.pth")


if __name__ == "__main__":
    torch.set_num_threads(4)
    w = torch.load("cache/vitb14.pth", map_location="cpu", weights_only=True)
    encode("iwild", "dino2", normalize, lambda b: dino(b, w, True))
