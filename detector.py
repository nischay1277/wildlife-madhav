"""Minimal inference adapter for the published MDv5a 5.0.0 YOLOv5 checkpoint."""

import json
from hashlib import md5
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.transforms.functional import to_tensor


class Model(nn.Module):
    def forward(self, x):
        outputs = []
        for block in self.model:
            if isinstance(block.f, list):
                x = [outputs[i] for i in block.f]
            elif block.f != -1:
                x = outputs[block.f]
            x = block(x)
            outputs.append(x)
        return x


class Conv(nn.Module):
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C3(nn.Module):
    def forward(self, x):
        return self.cv3(torch.cat([self.m(self.cv1(x)), self.cv2(x)], 1))


class SPPF(nn.Module):
    def forward(self, x):
        a = self.cv1(x)
        b = self.m(a)
        c = self.m(b)
        return self.cv2(torch.cat([a, b, c, self.m(c)], 1))


class Concat(nn.Module):
    def forward(self, x):
        return torch.cat(x, self.d)


class Detect(nn.Module):
    def forward(self, x):
        result = []
        for i, layer in enumerate(self.m):
            pred = layer(x[i])
            b, _, h, w = pred.shape
            p = pred.view(b, self.na, self.no, h, w).permute(0, 1, 3, 4, 2).sigmoid()
            yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            grid = torch.stack([xx, yy], -1)
            centers = (p[..., :2] * 2 - 0.5 + grid) * self.stride[i]
            sizes = (
                (2 * p[..., 2:4]).square()
                * self.anchors[i].view(1, -1, 1, 1, 2)
                * self.stride[i]
            )
            conf = p[..., 4] * p[..., 5] * (p[..., 5:].argmax(-1) == 0)
            result.append(
                torch.cat([centers, sizes, conf[..., None]], -1).reshape(b, -1, 5)
            )
        all_preds = torch.cat(result, 1)
        return all_preds[torch.arange(b), all_preds[:, :, 4].argmax(1)]


def load_detector():
    path = Path("cache/md5a.pt")
    if md5(path.read_bytes()).hexdigest() != "ec1d7603ec8cf642d6e0cd008ba2be8c":
        raise ValueError("Unexpected weights")
    types = [
        nn.Conv2d,
        nn.BatchNorm2d,
        nn.Upsample,
        nn.MaxPool2d,
        nn.ModuleList,
        nn.Sequential,
        nn.SiLU,
        set,
    ]
    types.extend(
        (c, "models.common." + c.__name__) for c in [Conv, Bottleneck, C3, SPPF, Concat]
    )
    types.extend([(Model, "models.yolo.Model"), (Detect, "models.yolo.Detect")])
    with torch.serialization.safe_globals(types):
        net = (
            torch.load(path, map_location="cpu", weights_only=True)["model"]
            .float()
            .eval()
        )
    print(net.names, net.model[-1].stride, net.model[-1].anchors, flush=True)
    return net.to(memory_format=torch.channels_last)


@torch.no_grad()
def detect():
    torch.set_num_threads(2)
    net = load_detector()
    dest = Path("cache/mdcrop")
    dest.mkdir(exist_ok=True)
    manifest = json.loads(Path("manifest.json").read_bytes())
    out = Path("results/extension/md5a.json")
    out.parent.mkdir(exist_ok=True, parents=True)
    rows = []
    side = 640
    for idx, row in enumerate(manifest):
        im = Image.open(f"cache/raw/{idx}.jpg").convert("RGB")
        scale = side / max(im.size)
        w, h = [round(n * scale) for n in im.size]
        left, top = (side - w) // 2, (side - h) // 2
        padded = Image.new("RGB", (side, side), (114, 114, 114))
        padded.paste(im.resize((w, h), Image.Resampling.BILINEAR), (left, top))
        x, y, bw, bh, conf = net(
            to_tensor(padded)[None].contiguous(memory_format=torch.channels_last)
        )[0].tolist()
        a, b = (x - left) / scale, (y - top) / scale
        r = 0.60 * max(bw, bh) / scale
        box = [round(n) for n in (a - r, b - r, a + r, b + r)]
        crop = im.crop(box) if conf >= 0.60 else im
        ImageOps.pad(crop, (224, 224)).save(dest / f"{idx}.png")
        rows.append(
            dict(
                index=idx,
                label=row["label"],
                confidence=conf,
                crop=box if conf >= 0.60 else None,
            )
        )
        if idx % 10 == 0 or idx + 1 == len(manifest):
            out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    detect()
