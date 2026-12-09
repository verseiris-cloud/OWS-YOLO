"""Two complementary metrics for tiny objects, reported together with COCO mAP.

1. NA-AP (Noise-Aware AP): the matching threshold of a GT g is min(t0, IoU_δ(g)),
   where IoU_δ(g) is the IoU of g with itself shifted by δ pixels in x and y, i.e. the upper bound of IoU when the annotation is off by δ pixels.
   For large objects IoU_δ is close to 1, the threshold is unchanged and the metric equals COCO AP; the threshold is relaxed only where t0 exceeds what the annotation precision supports (mainly tiny objects).
   With δ=0 it is COCO AP.
2. DS-AP / DB-AP (Density-Stratified / Density-Balanced AP):
   the local density ρ(p) of a point p is the number of GTs in the same image whose centres are within R=L/20 of p (L = long side of the image; a GT counts itself).
   GTs and detections are split by ρ into sparse, medium and dense strata, and AP is computed per stratum with the areaRng rule of COCO:
   GTs outside the stratum are ignored; unmatched detections whose own density is outside the stratum are ignored too. DB-AP is the mean of the three strata, weighting the three scene types equally.

Implementation: IoU and density in Python; matching and accumulation reuse the C++ implementation of faster-coco-eval, so the protocol is the same as COCO.
NA-AP filters eligible pairs per nominal threshold, keeps the matching priority of the original IoU, then merges the per-image records for accumulation and bootstrap.

Usage:
    python tools/eval/tiny_metrics.py --pred runs/detect/xxx_val/predictions.json --data datasets/VisDrone --split val
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from faster_coco_eval import COCO, COCOeval_faster

sys.path.insert(0, str(Path(__file__).parent))
from coco_eval import build_gt  # noqa: E402
from na_matching import NA_MATCHER_VERSION, evaluate_na, iou_shift  # noqa: E402,F401

SIZE_BINS = {"vt": (0, 8), "t": (8, 16), "s": (16, 32), "m": (32, 1e5), "tiny": (0, 16)}  # sqrt(area) (original pixels); the first four bins follow AI-TOD; tiny = vt + t
DENSITY_BINS = {"sparse": (0, 4.5), "medium": (4.5, 8.5), "dense": (8.5, 1e9)}  # ρ<=4 / 5-8 / >=9: terciles of the VisDrone val GT
MAX_DETS = 500


class NAEval(COCOeval_faster):
    """Per threshold use min(t0, max(IoU_δ(g), floor)), matching by the original IoU."""

    delta, floor = 0.0, 0.0

    def evaluate(self):
        if self.delta <= 0:
            return super().evaluate()
        return evaluate_na(self, self.delta, self.floor)


def local_density(centers_q: np.ndarray, centers_gt: np.ndarray, r: float) -> np.ndarray:
    """Number of GTs within R of each query point."""
    if len(centers_q) == 0:
        return np.zeros(0)
    if len(centers_gt) == 0:
        return np.zeros(len(centers_q))
    d = np.linalg.norm(centers_q[:, None] - centers_gt[None], axis=-1)
    return (d <= r).sum(1).astype(float)


def run(gt_dict: dict, preds: list, bins: dict, area_key: str, delta: float = 0.0) -> dict:
    """Run one COCO evaluation with bins (area_key chooses which "area" is binned); returns AP and AP50 per bin (percent)."""
    gt = COCO(json.loads(json.dumps(gt_dict)))
    for a in gt.dataset["annotations"]:
        a["area"] = a[area_key]
    gt.createIndex()
    dt = gt.loadRes(json.loads(json.dumps(preds)))
    for a in dt.dataset["annotations"]:
        a["area"] = a[area_key]
    dt.createIndex()
    ev = NAEval(gt, dt, iouType="bbox", print_function=lambda *a, **k: None, separate_eval=True)
    ev.delta = delta
    ev.params.maxDets = [1, 10, MAX_DETS]
    ev.params.areaRng = [[0, 1e10], *[[lo, hi] for lo, hi in bins.values()]]
    ev.params.areaRngLbl = ["all", *bins]
    ev.evaluate()
    ev.accumulate()
    prec = ev.eval["precision"]  # (T, R, K, A, M)
    out = {}
    for ai, lbl in enumerate(ev.params.areaRngLbl):
        p = prec[:, :, :, ai, -1]
        cls_ap = [p[:, :, k][p[:, :, k] > -1].mean() if (p[:, :, k] > -1).any() else np.nan for k in range(p.shape[2])]
        cls_ap50 = [p[0, :, k][p[0, :, k] > -1].mean() if (p[0, :, k] > -1).any() else np.nan for k in range(p.shape[2])]
        out[lbl] = {"AP": float(np.nanmean(cls_ap) * 100), "AP50": float(np.nanmean(cls_ap50) * 100)}
    return out


def prepare(data: Path, split: str, pred_path: Path):
    """GT (original pixels) + predictions; adds size (sqrt(area), stored as area for binning) and density fields to every GT / predicted box."""
    gt_dict, name2id = build_gt(data, split)
    preds = json.loads(pred_path.read_text(encoding="utf-8"))
    for d in preds:
        d["image_id"] = name2id[d["file_name"]]
    imgs = {im["id"]: im for im in gt_dict["images"]}
    by_img_gt, by_img_dt = {}, {}
    for a in gt_dict["annotations"]:
        by_img_gt.setdefault(a["image_id"], []).append(a)
    for d in preds:
        by_img_dt.setdefault(d["image_id"], []).append(d)
    for img_id, im in imgs.items():
        r = max(im["width"], im["height"]) / 20
        g = by_img_gt.get(img_id, [])
        c_gt = np.array([[a["bbox"][0] + a["bbox"][2] / 2, a["bbox"][1] + a["bbox"][3] / 2] for a in g]).reshape(-1, 2)
        for a, rho in zip(g, local_density(c_gt, c_gt, r)):
            a["density"] = rho
        dts = by_img_dt.get(img_id, [])
        c_dt = np.array([[d["bbox"][0] + d["bbox"][2] / 2, d["bbox"][1] + d["bbox"][3] / 2] for d in dts]).reshape(-1, 2)
        for d, rho in zip(dts, local_density(c_dt, c_gt, r)):
            d["density"] = rho
    for x in (*gt_dict["annotations"], *preds):
        x["size_area"] = x["bbox"][2] * x["bbox"][3]
    return gt_dict, preds


def evaluate(data: Path, split: str, pred_path: Path, delta: float = 1.0) -> dict:
    gt_dict, preds = prepare(data, split, pred_path)
    size_bins = {k: (lo**2, hi**2) for k, (lo, hi) in SIZE_BINS.items()}
    std = run(gt_dict, preds, size_bins, "size_area", 0.0)
    na = run(gt_dict, preds, size_bins, "size_area", delta)
    den = run(gt_dict, preds, DENSITY_BINS, "density", 0.0)
    return {
        "matcher_version": NA_MATCHER_VERSION,
        "COCO": {"AP": std["all"]["AP"], "AP50": std["all"]["AP50"], **{f"AP_{k}": std[k]["AP"] for k in SIZE_BINS}},
        f"NA(δ={delta})": {"AP": na["all"]["AP"], "AP50": na["all"]["AP50"], **{f"AP_{k}": na[k]["AP"] for k in SIZE_BINS}},
        "DS": {**{f"AP_{k}": den[k]["AP"] for k in DENSITY_BINS}, **{f"AP50_{k}": den[k]["AP50"] for k in DENSITY_BINS}},
        "DB-AP": float(np.mean([den[k]["AP"] for k in DENSITY_BINS])),
        "DB-AP50": float(np.mean([den[k]["AP50"] for k in DENSITY_BINS])),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("datasets/VisDrone"))
    p.add_argument("--split", default="val")
    p.add_argument("--delta", type=float, default=1.0)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    res = evaluate(args.data, args.split, args.pred, args.delta)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
