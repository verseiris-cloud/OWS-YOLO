"""Re-evaluate an Ultralytics predictions.json with COCO metrics: AP / AP50 / AP75 / AP_s / AP_m / AP_l.

The built-in save_json evaluation of Ultralytics fixes maxDets=100; VisDrone images often contain more than a hundred objects, so AP is underestimated.
This script reports both maxDets=100 (COCO convention) and maxDets=500 (convention of the official VisDrone toolkit).

Usage:
    yolo val model=runs/detect/y26s/weights/best.pt data=VisDrone.yaml split=val save_json=True name=y26s_val
    python tools/eval/coco_eval.py --pred runs/detect/y26s_val/predictions.json --data datasets/VisDrone --split val
"""

import argparse
import json
from pathlib import Path

from faster_coco_eval import COCO, COCOeval_faster
from PIL import Image

KEYS = ["AP_all", "AP_50", "AP_75", "AP_small", "AP_medium", "AP_large"]


def build_gt(data_root: Path, split: str) -> tuple[dict, dict[str, int]]:
    """Convert YOLO labels to COCO GT (pixel coordinates at the original image size); returns the GT dict and a file name -> image_id map."""
    img_dir, lbl_dir = data_root / "images" / split, data_root / "labels" / split
    images, annotations, name2id = [], [], {}
    for img_id, img_path in enumerate(sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"}), 1):
        w, h = Image.open(img_path).size
        name2id[img_path.name] = img_id
        images.append({"id": img_id, "file_name": img_path.name, "width": w, "height": h})
        lbl = lbl_dir / f"{img_path.stem}.txt"
        if not lbl.exists():
            continue
        for line in lbl.read_text(encoding="utf-8").splitlines():
            c, xc, yc, bw, bh = line.split()[:5]
            bw, bh = float(bw) * w, float(bh) * h
            x, y = float(xc) * w - bw / 2, float(yc) * h - bh / 2
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": img_id,
                    "category_id": int(c) + 1,  # matches the class_map of Ultralytics (from 1)
                    "bbox": [x, y, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                }
            )
    ncls = max((a["category_id"] for a in annotations), default=0)
    gt = {"images": images, "annotations": annotations, "categories": [{"id": i} for i in range(1, ncls + 1)]}
    return gt, name2id


def evaluate(gt: COCO, preds: list[dict], max_dets: int) -> dict[str, float]:
    ev = COCOeval_faster(gt, gt.loadRes(preds), iouType="bbox", print_function=lambda *a, **k: None)
    ev.params.maxDets = [1, 10, max_dets]  # every AP of summarize() uses maxDets[2]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {k: ev.stats_as_dict[k] for k in KEYS}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", type=Path, required=True, help="predictions.json written by yolo val save_json=True")
    p.add_argument("--data", type=Path, default=Path("datasets/VisDrone"), help="dataset root")
    p.add_argument("--split", default="val", help="sub-directory name under images/ and labels/")
    p.add_argument("--max-dets", type=int, nargs="+", default=[100, 500])
    p.add_argument("--out", type=Path, help="optional: write the results as json")
    args = p.parse_args()

    gt_dict, name2id = build_gt(args.data, args.split)
    preds = json.loads(args.pred.read_text(encoding="utf-8"))
    missing = {d["file_name"] for d in preds} - name2id.keys()
    assert not missing, f"{len(missing)} predicted images are not in {args.split}, e.g. {next(iter(missing))}"
    for d in preds:
        d["image_id"] = name2id[d["file_name"]]

    gt = COCO(gt_dict)
    print(f"{args.split}: {len(gt_dict['images'])} images, {len(gt_dict['annotations'])} boxes, {len(preds)} preds")
    print(f"{'maxDets':>8}" + "".join(f"{k:>11}" for k in KEYS))
    results = {}
    for md in args.max_dets:
        r = evaluate(gt, preds, md)
        results[md] = r
        print(f"{md:>8}" + "".join(f"{v * 100:>11.2f}" for v in r.values()))
    if args.out:
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
