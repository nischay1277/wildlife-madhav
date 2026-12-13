import collections
import json
import random
import zipfile
from pathlib import Path

import requests


def read(name, filename):
    path = Path("cache", name + ".zip")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        r = requests.get(
            "https://storage.googleapis.com/public-datasets-lila/snapshotserengeti-v-2-0/"
            + filename,
            timeout=120,
        )
        r.raise_for_status()
        path.write_bytes(r.content)
    with zipfile.ZipFile(path) as z:
        return json.load(z.open(z.namelist()[0]))


boxes = read("b", "SnapshotSerengetiBboxes_20190903.json.zip")
season = read("s", "SnapshotSerengetiS01.json.zip")
names = {c["id"]: c["name"] for c in season["categories"]}
labels = collections.defaultdict(set)
for a in season["annotations"]:
    labels[a["image_id"]].add(names[a["category_id"]])
roi = {}
for a in boxes["annotations"]:
    x, y, w, h = a["bbox"]
    if a["category_id"] == 1 and w * h >= 40000:
        key = a["image_id"]
        if w * h > roi.get(key, [0])[0]:
            roi[key] = (w * h, a["bbox"])
random.Random(42).shuffle(season["images"])
groups = collections.defaultdict(list)
seen = set()
for i in season["images"]:
    k = i["id"]
    if len(labels[k]) != 1 or i["seq_id"] in seen or i["corrupt"] or not i["datetime"]:
        continue
    label = next(iter(labels[k]))
    if label != "empty" and k not in roi or label == "human":
        continue
    seen.add(i["seq_id"])
    light = "day" if 6 <= int(i["datetime"][11:13]) < 18 else "night"
    groups[label, light].append(
        {
            "path": i["file_name"],
            "seq": i["seq_id"],
            "label": label,
            "light": light,
            "box": None if label == "empty" else roi[k][1],
        }
    )
print(collections.Counter({k: len(v) for k, v in groups.items()}).most_common(24))
rows = []
for label, n in [("elephant", 60), ("lionfemale", 40), ("reedbuck", 20), ("empty", 10)]:
    for light in ["day", "night"]:
        assert len(groups[label, light]) >= n
        rows.extend(groups[label, light][:n])
Path("manifest.json").write_text(json.dumps(rows, indent=2))
