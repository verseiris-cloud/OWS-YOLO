"""TT100K (official data.zip, 2016 release) -> TT100K-45 in YOLO format.

Keeps the 45 classes listed in configs/data/splits/TT100K-45/classes45.txt (classes with at least 100 instances over
train + test, including the "other" classes io/po/wo) and removes the annotations of all other classes. Images without
any of the 45 classes are dropped. The official test split is the test set; the official train split is divided into
configs/data/splits/TT100K-45/train_ho.txt and val_ho.txt (10 % held out, seed 0), which are copied next to the data.

Labels are normalised to the image size, so the same labels serve the 2048x2048 originals (TT100K45, read by
configs/data/TT100K-45.yaml) and the 1280x1280 copies used for training (--size 1280: LANCZOS, JPEG quality 95;
TT100K45_1280, read by configs/data/TT100K-45-1280.yaml).

Usage:
  python tools/data/convert_tt100k.py data.zip datasets/TT100K45
  python tools/data/convert_tt100k.py data.zip datasets/TT100K45_1280 --size 1280
The source can also be the extracted data/ directory (holding annotations.json, train/ and test/).
"""
import argparse
import io
import json
import shutil
import zipfile
from pathlib import Path

SPLITS = Path(__file__).resolve().parents[2] / "configs" / "data" / "splits" / "TT100K-45"
MIN_INSTANCES = 100  # rule behind classes45.txt, checked by --check-classes


class Source:
    """Read annotations.json and images from data.zip or from the extracted data/ directory."""

    def __init__(self, path: Path):
        self.zip = zipfile.ZipFile(path) if path.is_file() else None
        self.root = path
        if self.zip:
            names = [n for n in self.zip.namelist() if n.endswith("annotations.json")]
            assert len(names) == 1, f"annotations.json not found once in {path}"
            self.prefix = names[0][: -len("annotations.json")]

    def read(self, rel: str) -> bytes:
        return self.zip.read(self.prefix + rel) if self.zip else (self.root / rel).read_bytes()

    def annotations(self) -> dict:
        return json.loads(self.read("annotations.json"))


def class_counts(ann: dict) -> dict:
    """Instances per class over the official train and test splits."""
    counts = {}
    for img in ann["imgs"].values():
        if img["path"].split("/")[0] in ("train", "test"):
            for o in img["objects"]:
                counts[o["category"]] = counts.get(o["category"], 0) + 1
    return counts


def yolo_labels(ann: dict, classes: list[str], width: float = 2048.0, height: float = 2048.0) -> dict:
    """{split/file.jpg: [(cls, xc, yc, w, h), ...]} for train and test images holding at least one of the classes."""
    index = {c: i for i, c in enumerate(classes)}
    out = {}
    for img in ann["imgs"].values():
        split = img["path"].split("/")[0]
        if split not in ("train", "test"):
            continue
        rows = []
        for o in img["objects"]:
            if o["category"] in index:
                b = o["bbox"]
                rows.append((index[o["category"]], (b["xmin"] + b["xmax"]) / 2 / width, (b["ymin"] + b["ymax"]) / 2 / height,
                             (b["xmax"] - b["xmin"]) / width, (b["ymax"] - b["ymin"]) / height))
        if rows:
            out[img["path"]] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="data.zip of TT100K or the extracted data/ directory")
    ap.add_argument("out", type=Path, help="output dataset root")
    ap.add_argument("--size", type=int, default=0, help="resize images to size x size (0 keeps the 2048x2048 originals)")
    ap.add_argument("--check-classes", action="store_true", help="only check classes45.txt against the instance counts")
    a = ap.parse_args()

    src = Source(a.src)
    ann = src.annotations()
    classes = (SPLITS / "classes45.txt").read_text(encoding="utf-8").split()
    counts = class_counts(ann)
    frequent = {c for c, n in counts.items() if n >= MIN_INSTANCES}
    assert frequent == set(classes), f"classes45.txt differs from the >= {MIN_INSTANCES}-instance rule"
    if a.check_classes:
        print(f"{len(classes)} classes with >= {MIN_INSTANCES} instances, as in classes45.txt")
        return

    from PIL import Image

    labels = yolo_labels(ann, classes)
    for rel, rows in sorted(labels.items()):
        split, name = rel.split("/")
        data = src.read(rel)
        im = Image.open(io.BytesIO(data))
        assert im.size == (2048, 2048), f"{rel}: unexpected size {im.size}"
        (a.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (a.out / "labels" / split).mkdir(parents=True, exist_ok=True)
        if a.size:
            im.convert("RGB").resize((a.size, a.size), Image.LANCZOS).save(a.out / "images" / split / name, quality=95)
        else:
            (a.out / "images" / split / name).write_bytes(data)
        lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in rows]
        (a.out / "labels" / split / name).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    for f in ("train_ho.txt", "val_ho.txt"):
        shutil.copy(SPLITS / f, a.out / f)
    n = {s: sum(k.startswith(s + "/") for k in labels) for s in ("train", "test")}
    print(f"{n['train']} train images (train_ho + val_ho), {n['test']} test images -> {a.out}")


if __name__ == "__main__":
    main()
