"""Assess secondary benchmark eligibility without downloading the image archive."""

import collections
import csv
import json
import sys
from pathlib import Path

d = json.loads(Path("cache/iwildcam2022_train_annotations.json").read_bytes())
names = {c["id"]: c["name"] for c in d["categories"]}
labels = collections.defaultdict(set)
for a in d["annotations"]:
    labels[a["image_id"]].add(a["category_id"])
pool = collections.defaultdict(list)
count = collections.Counter()
seen = set()
use_boxes = "--boxes" in sys.argv
if use_boxes:
    import ijson

    boxes = {}
    with open("cache/md.json", "rb") as src:
        for i in ijson.items(src, "images.item"):
            key = Path(i.get("file", i.get("id", ""))).stem
            boxes[key] = max(
                [
                    float(a["conf"])
                    for a in i.get("detections", []) or []
                    if str(a["category"]) == "1"
                ],
                default=0.0,
            )
    assert boxes.keys() & labels.keys()

for i in sorted(d["images"], key=lambda i: i["file_name"]):
    k = i["id"]
    if len(labels[k]) != 1 or not i.get("datetime"):
        count["ambiguous_or_undated"] += 1
        continue
    category = next(iter(labels[k]))
    if category == 0:
        count["empty_images"] += 1
        continue
    if use_boxes and boxes.get(k, 0) < 0.60:
        count["below_threshold_or_missing"] += 1
        continue
    if i["seq_id"] in seen:
        count["additional_frames"] += 1
        continue
    seen.add(i["seq_id"])
    light = "day" if 6 <= int(i["datetime"][11:13]) < 18 else "night"
    pool[category, light].append(k)
out = Path("results/iwildcam")
out.mkdir(exist_ok=True, parents=True)
tag = "md" if use_boxes else "labels"
with open(out / (tag + "_strata.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["category", "name", "light", "sequences", "train", "validation", "test"]
    )
    for (c, light), ids in sorted(pool.items()):
        n = len(ids)
        a, b = round(0.7 * n), round(0.85 * n)
        eligible = min(a, b - a, n - b) > 0
        count["eligible_sequences" if eligible else "sparse_sequences"] += n
        writer.writerow(
            [c, names[c], light, n, *([a, b - a, n - b] if eligible else [0, 0, 0])]
        )
count["images"] = len(d["images"])
count["sequences"] = len({i["seq_id"] for i in d["images"]})
count["strata"] = len(pool)
print(count)
(out / (tag + "_counts.json")).write_text(json.dumps(count, indent=2))
