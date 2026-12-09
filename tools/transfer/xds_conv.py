"""Cross-dataset transfer test: models trained on VisDrone run directly on UAVDT / TinyPerson; predictions are mapped to the classes of the target dataset.

Input is the predictions.json written by each method unchanged (10 VisDrone classes); output is a predictions.json for tiny_metrics_report.py.
All methods (Ultralytics family, TPH, ESOD) go through this one script with the same protocol:
1. Class mapping: UAVDT keeps vehicles only, car+van -> car, truck -> truck, bus -> bus; TinyPerson keeps people only, pedestrian+people -> person. Other classes dropped.
2. After merging, NMS once more within each class (IoU 0.7): when one vehicle is reported as both car and van, or one person as both pedestrian and people, only the higher score is kept.
3. UAVDT: predictions strictly inside ignore regions removed (as in eval_test.py and the official CalculateDetectionPR_overall.m);
   TinyPerson: predictions with IoF >= 0.5 to ignore/uncertain boxes removed (--ignore-iof 0.5, official TinyBenchmark protocol).
4. The top max_det per image by score are kept.
With --ap70 the official UAVDT metric is also computed (class-agnostic, IoU >= 0.7, VOC all-point interpolation, same as uavdt_ap70 of eval_test.py), written to <out directory>/ap70.json.

Usage: python xds_conv.py <in.json> <out.json> --target uavdt --src ul|v5 [--ignore ignore_test.json] [--data UAVDT root --ap70]
--src ul: Ultralytics (category_id from 1, with file_name); v5: test.py of the YOLOv5 family (TPH / ESOD) (category_id from 0, image_id is the file name without suffix).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torchvision

MAP = {"uavdt": {3: 0, 4: 0, 5: 1, 8: 2},  # VisDrone from 0: 3 car, 4 van, 5 truck, 8 bus -> UAVDT 0 car, 1 truck, 2 bus
       "tinyperson": {0: 0, 1: 0}}  # 0 pedestrian, 1 people → 0 person


def iou_np(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[:, :2]), np.minimum(a[:, None, 2:], b[:, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(-1)
    with np.errstate(invalid="ignore"):
        return inter / (area(a)[:, None] + area(b) - inter)


def ap70(dets, gts, thr=0.7):
    """dets: file name -> (xyxy, score); gts: file name -> xyxy. Class-agnostic; per image, greedily by score, each detection takes the unmatched ground truth with the largest IoU >= thr."""
    scores, hits, n_gt = [], [], 0
    for name, gb in gts.items():
        n_gt += len(gb)
        pb, pc = dets.get(name, (np.zeros((0, 4)), np.zeros(0)))
        order = np.argsort(-pc, kind="stable")
        hit, used = np.zeros(len(pc), bool), np.zeros(len(gb), bool)
        if len(pc) and len(gb):
            iou = iou_np(pb[order], gb)
            for d in range(len(order)):
                cand = np.where(used, -1.0, iou[d])
                g = cand.argmax()
                if cand[g] >= thr:
                    used[g] = hit[d] = True
        scores.append(pc[order])
        hits.append(hit)
    s, h = np.concatenate(scores), np.concatenate(hits)
    h = h[np.argsort(-s, kind="stable")]
    tp, fp = np.cumsum(h), np.cumsum(~h)
    mrec = np.concatenate(([0], tp / max(1, n_gt), [1]))
    mpre = np.concatenate(([0], tp / np.maximum(1, tp + fp), [0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.flatnonzero(mrec[1:] != mrec[:-1]) + 1
    return float(np.sum((mrec[i] - mrec[i - 1]) * mpre[i])), n_gt


def load_gt(root, split="test"):
    """YOLO labels -> original-image pixel xyxy (class-agnostic). All images are included; ground truth of images without predictions also counts."""
    from PIL import Image

    gts = {}
    for p in sorted((root / "images" / split).iterdir()):
        if p.suffix.lower() not in {".jpg", ".png"}:
            continue
        w, h = Image.open(p).size
        lb = root / "labels" / split / f"{p.stem}.txt"
        a = np.loadtxt(lb, ndmin=2)[:, 1:5] if lb.exists() and lb.stat().st_size else np.zeros((0, 4))
        xc, yc, bw, bh = a[:, 0] * w, a[:, 1] * h, a[:, 2] * w, a[:, 3] * h
        gts[p.name] = np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1)
    return gts


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inp", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--target", choices=MAP, required=True)
    ap.add_argument("--src", choices=["ul", "v5"], required=True)
    ap.add_argument("--ext", default=".jpg", help="suffix added to file names with --src v5")
    ap.add_argument("--ignore", type=Path, help="ignore-region json: file name -> [[x, y, w, h], ...]")
    ap.add_argument("--ignore-iof", type=float, help="if given, remove boxes with IoF (intersection / detection area) >= this value (TinyPerson official 0.5); otherwise remove boxes strictly inside a region (UAVDT)")
    ap.add_argument("--nms", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=500)
    ap.add_argument("--data", type=Path, help="target dataset root (images/test, labels/test), used with --ap70")
    ap.add_argument("--ap70", action="store_true")
    a = ap.parse_args()
    cmap, off = MAP[a.target], 1 if a.src == "ul" else 0
    ign = {}
    if a.ignore:
        ign = {k: np.array([[x, y, x + w, y + h] for x, y, w, h in v], float).reshape(-1, 4)
               for k, v in json.loads(a.ignore.read_text()).items()}

    raw = json.loads(a.inp.read_text())
    by = {}
    for d in raw:
        c = cmap.get(int(d["category_id"]) - off)
        if c is None:
            continue
        name = d.get("file_name") or f"{d['image_id']}{a.ext}"
        by.setdefault(name, []).append((*d["bbox"], d["score"], c))
    n_raw, n_map = len(raw), sum(len(v) for v in by.values())
    del raw
    out, dets, n_ign, n_nms = [], {}, 0, 0
    for name, rows in by.items():
        r = np.asarray(rows, float)
        xyxy = np.concatenate([r[:, :2], r[:, :2] + r[:, 2:4]], 1)
        sc, cl = r[:, 4], r[:, 5].astype(int)
        if name in ign and len(ign[name]):
            g = ign[name]
            if a.ignore_iof is None:
                inside = ((xyxy[:, None, :2] > g[:, :2]) & (xyxy[:, None, 2:] < g[:, 2:])).all(-1).any(1)
            else:
                lt, rb = np.maximum(xyxy[:, None, :2], g[:, :2]), np.minimum(xyxy[:, None, 2:], g[:, 2:])
                inter = np.clip(rb - lt, 0, None).prod(-1)
                inside = (inter / np.maximum((xyxy[:, 2:] - xyxy[:, :2]).prod(-1), 1e-9)[:, None] >= a.ignore_iof).any(1)
            n_ign += int(inside.sum())
            xyxy, sc, cl = xyxy[~inside], sc[~inside], cl[~inside]
        if len(sc):
            keep = torchvision.ops.batched_nms(torch.from_numpy(xyxy).float(), torch.from_numpy(sc).float(),
                                               torch.from_numpy(cl), a.nms).numpy()[: a.max_det]  # already sorted by descending score
            n_nms += len(sc) - min(len(keep), len(sc))
            xyxy, sc, cl = xyxy[keep], sc[keep], cl[keep]
        dets[name] = (xyxy, sc)
        stem = Path(name).stem
        for b, s, c in zip(xyxy.tolist(), sc.tolist(), cl.tolist()):
            out.append({"image_id": int(stem) if stem.isnumeric() else stem, "file_name": name, "category_id": c + 1,
                        "bbox": [round(b[0], 3), round(b[1], 3), round(b[2] - b[0], 3), round(b[3] - b[1], 3)],
                        "score": round(s, 5)})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out))
    msg = {"in": str(a.inp), "raw": n_raw, "mapped": n_map, "ignored": n_ign, "merge_nms_or_cap": n_nms, "kept": len(out),
           "images_with_dets": len(by)}
    if a.ap70:
        v, n_gt = ap70(dets, load_gt(a.data))
        msg.update(uavdt_AP70=round(v, 4), n_gt=n_gt)
        (a.out.parent / "ap70.json").write_text(json.dumps(msg))
    print(json.dumps(msg, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
