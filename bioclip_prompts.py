"""Compare supervised BioCLIP with fixed, zero-shot species prompts."""

from pathlib import Path

import open_clip
import pandas as pd
import torch
from torch.nn.functional import normalize

from metrics import score

SPECIES = {
    "serengeti": ("African elephant", "female lion", "reedbuck"),
    "iwild": ("impala", "plains zebra", "African bush elephant"),
}
TEMPLATES = (
    "a wildlife photo of a {}.",
    "a camera trap image of a {}.",
    "a photo of a {}.",
)


@torch.inference_mode()
def assess():
    torch.set_num_threads(2)
    model = open_clip.create_model("ViT-B-16", pretrained=None).eval()
    model.load_state_dict(
        torch.load("cache/bioclip.bin", weights_only=True, map_location="cpu"),
        strict=True,
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-16")
    rows = []
    for dataset, species in SPECIES.items():
        prompts = [template.format(name) for name in species for template in TEMPLATES]
        tokens = tokenizer(prompts)
        text = normalize(
            normalize(model.encode_text(tokens)).reshape(3, len(TEMPLATES), -1).mean(1)
        )
        _, images = torch.load(f"cache/bioclip_{dataset}.pth", weights_only=True)
        logits = model.logit_scale.exp() * (normalize(images) @ text.T)
        fold_path = (
            "resnet_splits.csv" if dataset == "serengeti" else "iwild_splits.csv"
        )
        folds = pd.read_csv(Path("results/extension", fold_path)).query("split=='test'")
        for seed, test in folds.groupby("seed"):
            p = logits[test["index"].to_numpy()].softmax(1)
            y = torch.tensor(test.target.to_numpy())
            rows.append(dict(dataset=dataset, seed=seed, **score(y, p, 1 - p.amax(1))))
    pd.DataFrame(rows).to_csv("results/patch/bioclip_zero_shot.csv", index=False)


if __name__ == "__main__":
    assess()
