"""Extract frozen global descriptors and a 7x7 patch grid at 224 pixels."""

import sys

import torch
import torch.nn.functional as F
from torchvision.transforms import Normalize

from data import normalize
from field_features import encode


def pooled(tokens):
    assert tokens.shape[1] == 196
    return F.avg_pool2d(tokens.transpose(1, 2).reshape(len(tokens), -1, 14, 14), 2)


def load(name):
    if name == "bioclip":
        import open_clip

        visual = open_clip.create_model("ViT-B-16", pretrained=None).visual
        weights = torch.load("cache/bioclip.bin", map_location="cpu", weights_only=True)
        visual.load_state_dict(
            {k[7:]: v for k, v in weights.items() if k.startswith("visual.")},
            strict=True,
        )
        visual.eval()
        visual.output_tokens = True

        def features(x):
            cls, tok = visual(x)
            return pooled(visual.ln_post(tok)), cls

        return Normalize(
            [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
        ), features
    import timm
    from safetensors.torch import load_file

    size = {"dino3": "small", "dino3b": "base"}[name]
    net = timm.create_model(
        f"vit_{size}_patch16_dinov3.lvd1689m", pretrained=False, img_size=224
    )
    net.load_state_dict(load_file(f"cache/{name}.safetensors"), strict=True)
    net.eval()

    def features(x):
        tokens = net.forward_features(x)
        return pooled(tokens[:, net.num_prefix_tokens :]), tokens[:, 0]

    return normalize, features


if __name__ == "__main__":
    torch.set_num_threads(3)
    for name in sys.argv[1:]:
        transform, extract = load(name)
        for key in ["serengeti", "iwild"]:
            encode(key, name, transform, extract)
            print(name, key, flush=True)
