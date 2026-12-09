"""UAVDT (UAV-benchmark-M, DET task) -> YOLO format.

Sources: UAV-benchmark-M.zip (images), UAV-benchmark-MOTD_v1.0.zip (DET/MOT toolkit, with GT) and M_attr.zip (sequence attributes)
from the official Google Drive or the HF mirror vanthanh/UAVDT-Benchmark-M (same byte counts; M_attr.zip byte-identical);
all members are checked with the CRC stored in the zip.

Split:
- test: the 20 sequences hard-coded in the official DET evaluation script CalculateDetectionPR_overall.m (16,592 frames in total);
- train: the 30 sequences under train/ in M_attr.zip. UAVDT has no official val.
Labels: car(1)/truck(2)/bus(3) of *_gt_whole.txt -> 0/1/2, boxes clipped to the image.
Ignore regions: *_gt_ignore.txt stored per image in ignore_{split}.json ([x, y, w, h] pixels), not used in training;
the official evaluation removes detections lying completely inside ignore regions (only for some test sequences), and the evaluation scripts here do the same.

Output:
    datasets/UAVDT/images/{train,test}/M0101_img000001.jpg
    datasets/UAVDT/labels/{train,test}/M0101_img000001.txt
    datasets/UAVDT/train_s3.txt    every 3rd frame of the training sequences (consecutive frames are highly redundant; keeps training cost down)
    datasets/UAVDT/test_s10.txt    every 10th frame of the test sequences, only for per-epoch monitoring during training (val)

Usage:
    python tools/data/convert_uavdt.py --raw datasets/UAVDT/raw --out datasets/UAVDT
"""

import argparse
import io
import json
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image

TEST_SEQS = "M0203 M0205 M0208 M0209 M0403 M0601 M0602 M0606 M0701 M0801 M0802 M1001 M1004 M1007 M1009 M1101 M1301 M1302 M1303 M1401".split()
NAMES = ["car", "truck", "bus"]


def read_gt(zf: zipfile.ZipFile, seq: str, kind: str) -> dict[int, list[list[float]]]:
    """Read GT/{seq}_gt_{kind}.txt and return frame number -> list of rows."""
    name = f"UAV-benchmark-MOTD_v1.0/GT/{seq}_gt_{kind}.txt"
    out = defaultdict(list)
    for line in zf.read(name).decode().splitlines():
        if line.strip():
            v = [float(x) for x in line.split(",")]
            out[int(v[0])].append(v)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("datasets/UAVDT/raw"))
    p.add_argument("--out", type=Path, default=Path("datasets/UAVDT"))
    p.add_argument("--train-stride", type=int, default=3)
    p.add_argument("--val-stride", type=int, default=10)
    p.add_argument("--no-verify", action="store_true", help="skip the zip CRC check")
    args = p.parse_args()

    attr = zipfile.ZipFile(args.raw / "M_attr.zip")
    train_seqs = sorted(re.search(r"(M\d{4})", n).group(1) for n in attr.namelist() if "/train/" in n and n.endswith(".txt"))
    assert len(train_seqs) == 30 and not set(train_seqs) & set(TEST_SEQS), train_seqs
    split_of = {s: "train" for s in train_seqs} | {s: "test" for s in TEST_SEQS}

    gtz = zipfile.ZipFile(args.raw / "UAV-benchmark-MOTD_v1.0.zip")
    imz = zipfile.ZipFile(args.raw / "UAV-benchmark-M.zip")
    if not args.no_verify:
        for z in (gtz, imz):
            bad = z.testzip()
            assert bad is None, f"CRC check failed for {bad} in {z.filename}"
        print("zip CRC check passed")

    frames = defaultdict(list)  # seq -> [(frame number, zip member name)]
    for n in imz.namelist():
        m = re.fullmatch(r"UAV-benchmark-M/(M\d{4})/img(\d{6})\.jpg", n)
        if m:
            frames[m.group(1)].append((int(m.group(2)), n))
    assert set(frames) == set(split_of), f"image sequences do not match the split: {sorted(set(frames) ^ set(split_of))}"

    lists = {"train": [], "test": []}
    ignore = {"train": {}, "test": {}}
    stats = {s: {"images": 0, "boxes": 0, "cls": [0, 0, 0], "bad": 0} for s in lists}
    for seq in sorted(frames):
        split = split_of[seq]
        img_dir, lbl_dir = args.out / "images" / split, args.out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        gt, ign = read_gt(gtz, seq, "whole"), read_gt(gtz, seq, "ignore")
        fr = sorted(frames[seq])
        w, h = Image.open(io.BytesIO(imz.read(fr[0][1]))).size  # all frames of a sequence have the same resolution
        for k, (idx, member) in enumerate(fr):
            name = f"{seq}_img{idx:06d}"
            dst = img_dir / f"{name}.jpg"
            if not dst.exists():
                with imz.open(member) as s, open(dst, "wb") as d:
                    shutil.copyfileobj(s, d, 1 << 20)
            rows = []
            for v in gt.get(idx, []):
                x1, y1 = max(v[2], 0), max(v[3], 0)
                x2, y2 = min(v[2] + v[4], w), min(v[3] + v[5], h)
                if x2 <= x1 or y2 <= y1:
                    stats[split]["bad"] += 1
                    continue
                c = int(v[8]) - 1
                stats[split]["cls"][c] += 1
                rows.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            (lbl_dir / f"{name}.txt").write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
            if ign.get(idx):
                ignore[split][f"{name}.jpg"] = [v[2:6] for v in ign[idx]]
            stride = args.train_stride if split == "train" else args.val_stride
            if k % stride == 0:
                lists[split].append(f"./images/{split}/{name}.jpg")
            stats[split]["images"] += 1
            stats[split]["boxes"] += len(rows)
        print(f"{seq} ({split}): {len(fr)} frames, {w}x{h}")

    (args.out / f"train_s{args.train_stride}.txt").write_text("\n".join(lists["train"]) + "\n", encoding="utf-8")
    (args.out / f"test_s{args.val_stride}.txt").write_text("\n".join(lists["test"]) + "\n", encoding="utf-8")
    for split in lists:
        (args.out / f"ignore_{split}.json").write_text(json.dumps(ignore[split]), encoding="utf-8")
        s = stats[split]
        print(
            f"{split}: {s['images']} images, {s['boxes']} boxes "
            f"({', '.join(f'{n} {c}' for n, c in zip(NAMES, s['cls']))}), invalid boxes dropped {s['bad']}, "
            f"images with ignore regions {len(ignore[split])}, sub-sampled list {len(lists[split])} images"
        )


if __name__ == "__main__":
    main()
