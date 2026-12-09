"""Evaluate trained models on the test set; one row per model appended to results/eval_test.csv.

Protocol per dataset:
- visdrone: test-dev, 1,610 images, best.pt, imgsz 640, max_det 500 (the official VisDrone toolkit counts at most 500 boxes per image).
  COCO-style AP / AP50 / AP75 / AP_s / AP_m / AP_l (maxDets 500) also computed.
- uavdt: the 20 test sequences of the official DET evaluation, 16,592 frames; last.pt (the training-time val is drawn from test and cannot pick best), imgsz 640.
  First, detections strictly inside ignore regions are removed as in the official script CalculateDetectionPR_overall.m (only 18 sequences have ignore regions),
  then mAP50, mAP50-95 and the official metric uavdt_AP70: class-agnostic, greedy matching per image by descending score, IoU >= 0.7, VOC all-point interpolation.
- aitod: test, 14,018 images, best.pt, imgsz 800, max_det 1500. With the official json and the protocol of cocoapi-aitod
  (maxDets 1500, area bins 0-8 / 8-16 / 16-32 / 32+ px): AP, AP50, AP75, AP_vt, AP_t, AP_s, AP_m.

P, R, mAP50 and mAP50-95 come from the Ultralytics validator, the same code as the val metrics in the training log; half=True as in training.
With --split val the same pipeline runs on the validation set, for a check against the training log.

Usage: python tools/eval/eval_test.py <visdrone|uavdt|aitod> <run directory> [<run directory> ...] [--split val]
Each run directory needs weights/best.pt or last.pt.
For datasets outside the repository add --data-root <datasets directory> --out <csv file>.
Combinations (dataset, split, run directory, weights) already present in the output file are skipped, so the output file can be extended. batch defaults to 32, as in training-time validation.
With the default protocol (nms=None), end-to-end models such as YOLO26 and YOLOv10 also use the one-to-many head + NMS; --e2e uses the one-to-one head without NMS,
matching the FPS protocol; results go to <out>_e2e.csv.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from ultralytics import RTDETR, YOLO
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import ops

ROOT = Path(__file__).resolve().parents[2]  # repository root (tools/<group>/<script>.py)
INF = 1e10
CFG = {  # when data is not under --data-root (VisDrone), the built-in Ultralytics configuration is used
    "visdrone": dict(data="VisDrone.yaml", imgsz=640, max_det=500, weights="best.pt",
                     areas={"s": (0, 32**2), "m": (32**2, 96**2), "l": (96**2, INF)}),
    "uavdt": dict(data="UAVDT.yaml", imgsz=640, max_det=300, weights="last.pt"),
    "aitod": dict(data="AI-TOD-v2.yaml", imgsz=800, max_det=1500, weights="best.pt",
                  areas={"vt": (0, 8**2), "t": (8**2, 16**2), "s": (16**2, 32**2), "m": (32**2, INF)},
                  anno="AI-TOD-v2/annotations/aitodv2_{split}.json"),
    # TT100K-45: images resized to 1280, test set 3,067 images, at most 14 objects per image; size bins as for VisDrone
    "tt100k": dict(data="TT100K-45-1280.yaml", imgsz=640, max_det=300, weights="best.pt",
                   areas={"s": (0, 32**2), "m": (32**2, 96**2), "l": (96**2, INF)}),
}
FIELDS = ["time", "dataset", "split", "run", "weights", "imgsz", "max_det", "images", "P", "R", "mAP50", "mAP50-95",
          "AP", "AP50", "AP75", "AP_vt", "AP_t", "AP_s", "AP_m", "AP_l", "uavdt_AP70", "ignored_dets", "seconds"]


class TestValidator(DetectionValidator):
    """Detection validator: first removes predictions strictly inside ignore regions, then counts as usual; also records per-image predictions and ground truth in original coordinates."""

    ignore = {}  # file name -> (K, 4) xyxy original pixels
    last = None

    def init_metrics(self, model):
        super().init_metrics(model)
        self.records, self.n_ignored = [], 0  # records: (file name, predicted xyxy, score, class, ground-truth xyxy, ground-truth class)
        TestValidator.last = self

    def update_metrics(self, preds, batch):
        for si, pred in enumerate(preds):
            pbatch = self._prepare_batch(si, batch)
            name = Path(pbatch["im_file"]).name
            boxes = self.scale_preds(pred, pbatch)["bboxes"]
            if name in self.ignore and len(boxes):
                r = torch.as_tensor(self.ignore[name], device=boxes.device, dtype=boxes.dtype)
                inside = ((boxes[:, None, :2] > r[:, :2]) & (boxes[:, None, 2:] < r[:, 2:])).all(-1).any(1)
                self.n_ignored += int(inside.sum())
                pred = preds[si] = {k: v[~inside] for k, v in pred.items()}
                boxes = boxes[~inside]
            gt = pbatch["bboxes"]
            if len(gt):
                gt = ops.scale_boxes(pbatch["imgsz"], gt.clone(), pbatch["ori_shape"], ratio_pad=pbatch["ratio_pad"])
            self.records.append((name, *(x.cpu().numpy() for x in (boxes, pred["conf"], pred["cls"], gt, pbatch["cls"]))))
        super().update_metrics(preds, batch)


class RTTestValidator(TestValidator, RTDETRValidator):
    """RT-DETR: postprocess from RTDETRValidator, recording and metrics from TestValidator."""


def iou_np(a, b):
    """IoU matrix (len(a), len(b)) of two sets of xyxy boxes."""
    lt, rb = np.maximum(a[:, None, :2], b[:, :2]), np.minimum(a[:, None, 2:], b[:, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(-1)
    with np.errstate(invalid="ignore"):  # the IoU of a zero-area box with itself is 0/0 and counts as no match
        return inter / (area(a)[:, None] + area(b) - inter)


def uavdt_ap70(records, thr=0.7):
    """Official UAVDT DET metric (evalRes.m + VOCap.m): class-agnostic; by descending score each prediction takes the unmatched ground truth with the largest IoU >= thr."""
    scores, hits, n_gt = [], [], 0
    for _, pb, pc, _, gb, _ in records:
        n_gt += len(gb)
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
    return float(np.sum((mrec[i] - mrec[i - 1]) * mpre[i]))


def coco_ap(records, max_det, areas, anno=None):
    """COCO-style AP (faster-coco-eval, maxDets = max_det). Ground truth from the official json if available, otherwise the labels read by the validator."""
    from faster_coco_eval import COCO, COCOeval_faster

    if anno:
        gt = COCO(str(anno))
        ids = {im["file_name"]: im["id"] for im in gt.dataset["images"]}
    else:
        ids = {r[0]: i for i, r in enumerate(records)}
        anns = []
        for n, *_, gb, gc in records:
            for b, c in zip(gb.tolist(), gc.tolist()):
                w, h = b[2] - b[0], b[3] - b[1]
                anns.append({"id": len(anns) + 1, "image_id": ids[n], "category_id": int(c), "bbox": [b[0], b[1], w, h],
                             "area": w * h, "iscrowd": 0})
        cats = sorted({a["category_id"] for a in anns})
        gt = COCO({"images": [{"id": i} for i in ids.values()], "annotations": anns, "categories": [{"id": c} for c in cats]})
    dets = np.concatenate([
        np.column_stack([np.full(len(pc), ids[n]), pb[:, :2], pb[:, 2:] - pb[:, :2], pc, pk])
        for n, pb, pc, pk, *_ in records if len(pc)
    ])
    ev = COCOeval_faster(gt, gt.loadRes(dets), iouType="bbox", print_function=lambda *a, **k: None)
    ev.params.maxDets = [1, 100, max_det]
    ev.params.areaRng = [[0, INF], *map(list, areas.values())]
    ev.params.areaRngLbl = ["all", *areas]
    ev.evaluate()
    ev.accumulate()
    p = ev.eval["precision"][..., -1]  # (IoU, recall, class, area bin), last maxDets entry

    def mean(x):
        x = x[x > -1]
        return float(x.mean()) if x.size else float("nan")

    out = {"AP": mean(p[..., 0]), "AP50": mean(p[0, ..., 0]), "AP75": mean(p[5, ..., 0])}
    out.update({f"AP_{k}": mean(p[..., i + 1]) for i, k in enumerate(areas)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", choices=CFG)
    ap.add_argument("runs", nargs="+", type=Path, help="run directories (containing weights/)")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--weights", choices=["best.pt", "last.pt"], help="default: last.pt for UAVDT, best.pt otherwise")
    ap.add_argument("--no-ignore", action="store_true", help="UAVDT: keep predictions inside ignore regions (for checks against the training log)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "eval_test.csv")
    ap.add_argument("--rtdetr", action="store_true", help="RT-DETR weights: use the RT-DETR validator (decoding and post-processing differ from the NMS path); the rest of the evaluation is unchanged")
    ap.add_argument("--fp32", action="store_true", help="infer with half=False (FP16 box coordinates are not precise enough; mAP50-95 about 0.011 lower on TT100K); results go to <out>_fp32.csv")
    ap.add_argument("--e2e", action="store_true",
                    help="end-to-end models use the one-to-one head without NMS (nms=False, matching the FPS protocol); results go to <out>_e2e.csv, models without a one-to-one head are skipped")
    ap.add_argument("--dshp-r", type=float,
                    help="diagnostic: set the window budget r of DSHPDetect to this value at inference (no retraining); results go to <out>_r.csv, run column suffixed _r<value>")
    args = ap.parse_args()
    cfg = CFG[args.dataset]
    data = args.data_root / cfg["data"]
    data = str(data) if data.exists() else cfg["data"]
    if args.dataset == "uavdt" and not args.no_ignore:
        raw = json.loads((args.data_root / "UAVDT" / "ignore_test.json").read_text())  # val (test_s10) also comes from the test sequences
        TestValidator.ignore = {k: [[x, y, x + w, y + h] for x, y, w, h in v] for k, v in raw.items()}

    out = args.out.with_stem(args.out.stem + "_r") if args.dshp_r is not None else args.out  # r diagnostics recorded separately
    out = out.with_stem(out.stem + "_e2e") if args.e2e else out  # the two protocols recorded separately, same header
    out = out.with_stem(out.stem + "_fp32") if args.fp32 else out
    tag = f"_r{args.dshp_r:g}" if args.dshp_r is not None else ""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out, encoding="utf-8-sig") as f:
            done = {(r["dataset"], r["split"], r["run"], r["weights"]) for r in csv.DictReader(f)}
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for run in args.runs:
            weights = run / "weights" / (args.weights or cfg["weights"])
            if (args.dataset, args.split, run.name + tag, weights.name) in done:
                print(f"skip {run.name}{tag} (already evaluated)", flush=True)
                continue
            t0 = time.time()
            model = RTDETR(weights) if args.rtdetr else YOLO(weights)
            if args.dshp_r is not None:
                head = model.model.model[-1]
                if not hasattr(head, "r"):
                    print(f"skip {run.name} (head has no r, not DSHP)", flush=True)
                    continue
                print(f"{run.name}: DSHPDetect.r {head.r} → {args.dshp_r}", flush=True)
                head.r = args.dshp_r
            if args.e2e and getattr(model.model.model[-1], "one2one_cv2", None) is None:
                print(f"skip {run.name} (no one-to-one head; --e2e evaluates end-to-end models only)", flush=True)
                continue
            m = model.val(
                validator=RTTestValidator if args.rtdetr else TestValidator, data=data, split=args.split, imgsz=cfg["imgsz"], batch=args.batch,
                max_det=cfg["max_det"], half=not args.fp32, device=args.device, plots=False, verbose=False,
                project=str(out.parent / "eval_runs"), name=f"{args.dataset}_{args.split}_{run.name}{tag}{'_e2e' * args.e2e}{'_fp32' * args.fp32}",
                exist_ok=True, **({"nms": False} if args.e2e else {}),
            )
            v = TestValidator.last
            row = {"time": time.strftime("%m-%d %H:%M"), "dataset": args.dataset, "split": args.split, "run": run.name + tag,
                   "weights": weights.name, "imgsz": cfg["imgsz"], "max_det": v.args.max_det, "images": len(v.records),
                   "P": m.box.mp, "R": m.box.mr, "mAP50": m.box.map50, "mAP50-95": m.box.map}
            if args.dataset == "uavdt":
                row.update(uavdt_AP70=uavdt_ap70(v.records), ignored_dets=v.n_ignored)
            else:
                anno = cfg.get("anno") and args.data_root / cfg["anno"].format(split=args.split)
                row.update(coco_ap(v.records, v.args.max_det, cfg["areas"], anno))
            row["seconds"] = round(time.time() - t0)
            row = {k: round(x, 4) if isinstance(x, float) else x for k, x in row.items()}
            w.writerow(row)
            f.flush()
            print(" ".join(f"{k}={x}" for k, x in row.items()), flush=True)


if __name__ == "__main__":
    main()
