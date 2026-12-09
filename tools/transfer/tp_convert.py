"""TinyPerson test set (official tiny_set_test.json + test/ unpacked from test.tar.gz) -> YOLO format, for the transfer test.
- Only the 786 annotated images in the json, flattened into <out>/images/test (duplicate file names raise an error).
- sea_person and earth_person merged into one class, person (class 0).
- Boxes with ignore=True or uncertain=True are not ground truth; they go to <out>/ignore_test.json (file name -> [[x, y, w, h], ...]),
  and detections with IoF >= 0.5 to them are removed at evaluation (the official TinyBenchmark evaluation treats ignore and uncertain boxes as ignore regions, judged by IoF).
Usage: python -I tp_convert.py <tiny_set_test.json> <unpacked test directory> <output directory>
"""
import json
import shutil
import sys
from pathlib import Path

js, src, out = map(Path, sys.argv[1:4])
d = json.loads(js.read_text())
(out / "images" / "test").mkdir(parents=True, exist_ok=True)
(out / "labels" / "test").mkdir(parents=True, exist_ok=True)
imgs = {i["id"]: i for i in d["images"]}
by = {}
for a in d["annotations"]:
    by.setdefault(a["image_id"], []).append(a)
names, ign, n_gt, n_ign = set(), {}, 0, 0
for iid, im in imgs.items():
    name = Path(im["file_name"]).name
    assert name not in names, f"duplicate file name {name}"
    names.add(name)
    shutil.copy2(src / im["file_name"], out / "images" / "test" / name)
    W, H, lines = im["width"], im["height"], []
    for a in by.get(iid, []):
        x, y, w, h = a["bbox"]
        if a["ignore"] or a["uncertain"]:
            ign.setdefault(name, []).append([x, y, w, h]); n_ign += 1
            continue
        if w <= 0 or h <= 0:
            continue
        lines.append(f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}"); n_gt += 1
    (out / "labels" / "test" / (Path(name).stem + ".txt")).write_text("\n".join(lines))
(out / "ignore_test.json").write_text(json.dumps(ign))
print("images", len(imgs), "ground truth", n_gt, "ignore boxes", n_ign, "images with ignore boxes", len(ign))
