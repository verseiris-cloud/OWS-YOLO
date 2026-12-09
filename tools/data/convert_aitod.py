"""AI-TOD-v2 -> YOLO format.

Sources:
- images: the authors' HF repository jwwangchn/AI-TOD (v1/v2 share the same images); train/test are zip archives split by bytes;
- annotations: aitodv2_{train,val,test}.json from the official AI-TOD-v2 Google Drive (train/val byte-identical to annotations_v2.zip on HF).

The parts are not concatenated with cat but read by zipfile as one seekable file, which saves ~10GB of temporary space; only the PNGs listed in the v2 json are extracted.
Class ids in the json are already 0-7 and are used directly after checking the names. Boxes are clipped to the image; boxes with width or height <= 0 are dropped and counted.

Output:
    datasets/AI-TOD-v2/images/{train,val,test}/*.png
    datasets/AI-TOD-v2/labels/{train,val,test}/*.txt
    datasets/AI-TOD-v2/annotations/aitodv2_{split}.json   copy of the official COCO annotations, for the AI-TOD size-bin evaluation

Usage:
    python tools/data/convert_aitod.py --raw datasets/AI-TOD/raw --out datasets/AI-TOD-v2
"""

import argparse
import bisect
import hashlib
import io
import json
import shutil
import zipfile
from collections import defaultdict
from itertools import accumulate
from pathlib import Path

NAMES = ["airplane", "bridge", "storage-tank", "ship", "swimming-pool", "vehicle", "person", "wind-mill"]
ARCHIVES = {  # split -> (zip or parts, SHA-256 after concatenation, from the HF README; not given for val.zip)
    "train": ([f"train.zip.part{i}" for i in range(1, 5)], "c399cc32c39eba5fd0dacdcde1ec12408f862a52c20aa295b87faeb01fd9bb4d"),
    "val": (["val.zip"], None),
    "test": ([f"test.zip.part{i}" for i in range(1, 5)], "f33fec10e24b07d13273299a434ffef30ca3ad20e39c2931466dc415b9d529ec"),
}


class MultiPartFile(io.RawIOBase):
    """Treat several byte-split parts as one continuous, seekable read-only file."""

    def __init__(self, paths: list[Path]):
        self.files = [open(p, "rb") for p in paths]
        self.sizes = [p.stat().st_size for p in paths]
        self.starts = list(accumulate([0] + self.sizes[:-1]))
        self.total, self.pos = sum(self.sizes), 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.total + offset}[whence]
        return self.pos

    def readinto(self, b):
        view, n = memoryview(b), 0
        while n < len(view) and self.pos < self.total:
            i = bisect.bisect_right(self.starts, self.pos) - 1
            f = self.files[i]
            f.seek(self.pos - self.starts[i])
            k = f.readinto(view[n : n + min(len(view) - n, self.starts[i] + self.sizes[i] - self.pos)])
            if not k:
                break
            n, self.pos = n + k, self.pos + k
        return n

    def close(self):
        for f in self.files:
            f.close()
        super().close()


def sha256(f: MultiPartFile) -> str:
    h = hashlib.sha256()
    f.seek(0)
    while chunk := f.read(1 << 24):
        h.update(chunk)
    f.seek(0)
    return h.hexdigest()


def convert_split(raw: Path, out: Path, split: str, verify: bool) -> None:
    coco = json.loads((raw / "annotations_v2_official" / f"aitodv2_{split}.json").read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    assert cats == dict(enumerate(NAMES)), f"classes differ from the expected ones: {cats}"

    parts, digest = ARCHIVES[split]
    src = MultiPartFile([raw / p for p in parts])
    if verify and digest:
        got = sha256(src)
        assert got == digest, f"{split}: SHA-256 of the concatenated parts does not match: {got}"
        print(f"{split}: SHA-256 check passed")
    zf = zipfile.ZipFile(src)
    members = {Path(n).name: n for n in zf.namelist() if n.endswith(".png")}

    img_dir, lbl_dir = out / "images" / split, out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)

    n_box = n_bad = 0
    for im in coco["images"]:
        name, w, h = im["file_name"], im["width"], im["height"]
        dst = img_dir / name
        if not dst.exists():
            with zf.open(members[name]) as s, open(dst, "wb") as d:
                shutil.copyfileobj(s, d, 1 << 20)
        rows = []
        for a in anns[im["id"]]:
            x, y, bw, bh = a["bbox"]
            x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
            if x2 <= x1 or y2 <= y1:
                n_bad += 1
                continue
            rows.append(f"{a['category_id']} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        n_box += len(rows)
        (lbl_dir / f"{Path(name).stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    zf.close()
    src.close()

    (out / "annotations").mkdir(exist_ok=True)
    shutil.copy2(raw / "annotations_v2_official" / f"aitodv2_{split}.json", out / "annotations" / f"aitodv2_{split}.json")
    print(f"{split}: {len(coco['images'])} images, {n_box} boxes, invalid boxes dropped {n_bad}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("datasets/AI-TOD/raw"))
    p.add_argument("--out", type=Path, default=Path("datasets/AI-TOD-v2"))
    p.add_argument("--splits", nargs="+", default=["val", "train", "test"])
    p.add_argument("--no-verify", action="store_true", help="skip the SHA-256 check of the parts")
    args = p.parse_args()
    for split in args.splits:
        convert_split(args.raw, args.out, split, not args.no_verify)


if __name__ == "__main__":
    main()
