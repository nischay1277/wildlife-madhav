import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image


def get(i):
    path = Path("cache/raw", str(i) + ".jpg")
    if path.exists():
        return
    for host in [
        "storage.googleapis.com/public-datasets-lila",
        "lilawildlife.blob.core.windows.net/lila-wildlife",
    ] * 2:
        try:
            r = requests.get(
                "https://" + host + "/snapshotserengeti-unzipped/" + rows[i]["path"],
                timeout=30,
            )
            r.raise_for_status()
            im = Image.open(BytesIO(r.content))
            im.verify()
            path.write_bytes(r.content)
            return
        except OSError:
            continue
    raise RuntimeError(i)


if __name__ == "__main__":
    Path("cache/raw").mkdir(parents=True, exist_ok=True)
    rows = json.loads(Path("manifest.json").read_bytes())
    path = Path("cache/md5a.pt")
    if not path.exists():
        r = requests.get(
            "https://github.com/agentmorris/MegaDetector/releases/download/v5.0/md_v5a.0.0.pt",
            timeout=120,
        )
        r.raise_for_status()
        assert hashlib.md5(r.content).hexdigest() == "ec1d7603ec8cf642d6e0cd008ba2be8c"
        path.write_bytes(r.content)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(get, range(len(rows))))
