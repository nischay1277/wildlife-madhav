import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageOps


def fetch(item):
    idx, row = item
    out = Path("cache", f"{idx}.png")
    if out.exists():
        return
    for host in [
        "storage.googleapis.com/public-datasets-lila",
        "lilawildlife.blob.core.windows.net/lila-wildlife",
    ] * 2:
        try:
            r = requests.get(
                "https://" + host + "/snapshotserengeti-unzipped/" + row["path"],
                timeout=25,
            )
            r.raise_for_status()
            im = Image.open(io.BytesIO(r.content)).convert("RGB")
            if row["box"]:
                x, y, w, h = row["box"]
                a, b = x + w / 2, y + h / 2
                d = max(w, h) * 0.6
                im = im.crop((round(a - d), round(b - d), round(a + d), round(b + d)))
            ImageOps.pad(im, (224, 224)).save(out)
            return
        except (OSError, ValueError) as e:
            error = str(e)
    raise RuntimeError(f"Frame {idx} failed after retries: {error}")


Path("cache").mkdir(exist_ok=True)
with ThreadPoolExecutor(10) as pool:
    list(pool.map(fetch, enumerate(json.loads(Path("manifest.json").read_bytes()))))
