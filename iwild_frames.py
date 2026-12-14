"""Sample one frame per sequence, with v4 animal detections for a separate cohort."""

import io
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import ijson
from PIL import Image

from archive import Remote

folder = Path("cache/iwild")
folder.mkdir(exist_ok=True, parents=True)
out = Path("results/iwildcam/sample.json")
d = json.loads(Path("cache/iwildcam2022_train_annotations.json").read_bytes())
names = {a["id"]: a["name"] for a in d["categories"]}
targets = defaultdict(set)
for a in d["annotations"]:
    targets[a["image_id"]].add(a["category_id"])
boxes = {}
with open("cache/md.json", "rb") as source:
    for row in ijson.items(source, "images.item", use_float=True):
        key = Path(row["file"]).stem
        if key in targets:
            animals = [
                b for b in row.get("detections", []) or [] if str(b["category"]) == "1"
            ]
            if animals:
                boxes[key] = max(animals, key=lambda b: b["conf"])
random.Random(142).shuffle(d["images"])
seen = set()
sample = defaultdict(list)
for row in d["images"]:
    k = row["id"]
    if len(targets[k]) != 1 or row["seq_id"] in seen or not row.get("datetime"):
        continue
    c = next(iter(targets[k]))
    if c not in [90, 96, 111, 0]:
        continue
    box = boxes.get(k, {"conf": 0})
    light = "day" if 6 <= int(row["datetime"][11:13]) < 18 else "night"
    if c == 0:
        tag = "empty"
    elif box["conf"] >= 0.60:
        tag = names[c]
    elif box["conf"] > 0.05:
        tag = "ambiguous"
    else:
        continue
    target = 10 if tag in ("ambiguous", "empty") else 40
    if len(sample[tag, light]) >= target:
        continue
    seen.add(row["seq_id"])
    sample[tag, light].append(
        dict(
            path=row["file_name"],
            seq=row["seq_id"],
            label=tag,
            source=names[c],
            light=light,
            confidence=box["conf"],
            box=box.get("bbox") if c else None,
        )
    )
rows = [row for k in sorted(sample) for row in sample[k]]
assert len(rows) == 280, len(rows)
out.write_text(json.dumps(rows, indent=2))
del d, targets, boxes
with zipfile.ZipFile(Remote()) as z:
    lookup = {Path(n).name: n for n in z.namelist() if n.endswith(".jpg")}
    for j, row in enumerate(rows):
        dest = folder / f"{j}.png"
        if dest.exists():
            continue
        for attempt in range(4):
            try:
                im = Image.open(io.BytesIO(z.read(lookup[row["path"]]))).convert("RGB")
                break
            except (OSError, zipfile.BadZipFile):
                if attempt == 3:
                    raise
        if row["box"]:
            x, y, w, h = [a * b for a, b in zip(row["box"], im.size * 2)]
            a, b = x + w / 2, y + h / 2
            pad = max(w, h) * 0.6
            im = im.crop(tuple(round(v) for v in (a - pad, b - pad, a + pad, b + pad)))
        from PIL import ImageOps

        ImageOps.pad(im, (224, 224)).save(dest)
