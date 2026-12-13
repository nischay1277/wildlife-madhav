"""Read selected members of the iWildCam 2022 ZIP with HTTP byte ranges."""

import io
import zipfile
from pathlib import Path

import requests


class Remote(io.RawIOBase):
    url = "https://storage.googleapis.com/public-datasets-lila/iwildcam-2022/iwildcam-2022.zip"

    def __init__(self):
        self.session = requests.Session()
        self.pos = 0
        self.size = int(
            self.session.head(self.url, timeout=30).headers["Content-Length"]
        )
        self.block = b""
        self.start = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def read(self, n=-1):
        end = min(self.size, self.pos + n) if n >= 0 else self.size
        if end <= self.pos:
            return b""
        if not self.start <= self.pos <= end <= self.start + len(self.block):
            last = min(self.size, max(end, self.pos + 65536))
            with self.session.get(
                self.url,
                headers={"Range": f"bytes={self.pos}-{last - 1}"},
                stream=True,
                timeout=120,
            ) as r:
                if r.status_code != 206:
                    raise OSError("Range request failed")
                self.start = self.pos
                self.block = r.content
        data = self.block[self.pos - self.start : end - self.start]
        self.pos = end
        return data


if __name__ == "__main__":
    Path("cache").mkdir(exist_ok=True)
    with zipfile.ZipFile(Remote()) as z:
        for i in z.infolist():
            if i.filename.endswith(".json"):
                print(i.filename, i.compress_size, flush=True)
                if i.filename.endswith(
                    ("train_annotations.json", "mdv4_detections.json")
                ):
                    dest = Path(
                        "cache",
                        "md.json" if "mdv4" in i.filename else Path(i.filename).name,
                    )
                    if not dest.exists():
                        dest.write_bytes(z.read(i))
