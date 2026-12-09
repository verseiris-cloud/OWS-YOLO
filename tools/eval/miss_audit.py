"""Miss attribution for tiny objects: assign each ground truth to one mechanism at a given score threshold, with statistics by size and density.

The decision tree follows the five false-negative mechanisms of Miller et al., "What's in the Black Box?" (RA-L 2022) (IoU 0.5, score threshold tau),
adapted to single-stage dense detectors: "candidates" are all anchor outputs before NMS, and two new mechanisms (*) are added. Each ground truth is tested in order:

    tp        after NMS a box of the same class with score >= tau is matched to it by greedy score matching
    gate*     no candidate with IoU >= t, and the centre is not in a window selected by DSHP (P2 anchors outside windows output a fixed empty prediction)
    noise*    no candidate with IoU >= t, but the best IoU >= min(t, IoU_delta(g)): an annotation shifted by delta pixels could make it correct, the same line as NA-AP
    regress   no candidate with IoU >= t, and below the previous line as well
    inter     a candidate with IoU >= t exists: all scores of the correct class < tau, but another class >= tau
    bg        a candidate with IoU >= t exists: scores of all classes < tau
    conflict  a candidate with IoU >= t and correct class >= tau exists, and after NMS there is a same-class box with IoU >= t, but that box was matched to another ground truth
    nms       a candidate with IoU >= t and correct class >= tau exists, but after NMS there is no same-class box with IoU >= t

Same pipeline as yolo val (one-to-many head + NMS, max_det 500); with --r 1 all windows are selected at inference, and the comparison with r=0.25 shows how much gate really costs.
Model selection uses val only; test is only reported.

Usage:
    python tools/eval/miss_audit.py run <best.pt> [<best.pt> ...] --split val --out runs/miss_audit [--r 1]
    python tools/eval/miss_audit.py report runs/miss_audit --split val
"""

import argparse
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from tiny_metrics import DENSITY_BINS, SIZE_BINS, iou_shift, local_density  # noqa: E402

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.nn.modules.head import DSHPDetect
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou

MECHS = ("tp", "gate", "noise", "regress", "inter", "bg", "conflict", "nms")
TP, GATE, NOISE, REGRESS, INTER, BG, CONFLICT, NMS = range(len(MECHS))
CAP = {}  # windows selected in the current batch, recorded by _gather_windows
INPUT_BINS = ((0, 4), (4, 8), (8, 16), (16, 32), (32, 100000))  # sqrt(area) in input pixels: SIZE_BINS use the original image; VisDrone resized to 640 is about 3x smaller


def candidate_stats(iou: torch.Tensor, scores: torch.Tensor, gt_cls: torch.Tensor, t: float):
    """iou (G, N), scores (N, nc) -> best IoU of each ground truth, and the best score of the correct class and of other classes among candidates with IoU >= t (G,)."""
    loc = iou >= t
    right = (scores[:, gt_cls].T * loc).amax(1)
    other = torch.zeros_like(right)
    for c in gt_cls.unique():
        i = gt_cls == c
        s = scores.clone()
        s[:, c] = 0
        other[i] = (s.amax(1)[None] * loc[i]).amax(1)
    return iou.amax(1), right, other


def match_dets(iou_dt: np.ndarray, conf: np.ndarray, det_cls: np.ndarray, gt_cls: np.ndarray, t: float):
    """By descending score, match each box to the unmatched same-class ground truth with the largest IoU >= t. Returns (ground truth matched, ground truth covered by a same-class box matched elsewhere)."""
    hit, covered = np.zeros(len(gt_cls), bool), np.zeros(len(gt_cls), bool)
    for d in np.argsort(-conf, kind="stable"):
        same = (gt_cls == det_cls[d]) & (iou_dt[:, d] >= t)
        covered |= same
        cand = np.where(same & ~hit, iou_dt[:, d], -1.0)
        if cand.size and cand.max() >= t:
            hit[cand.argmax()] = True
    return hit, covered & ~hit


def attribute(best, right, other, tol, in_win, hit, covered, t: float, tau: float) -> np.ndarray:
    """Assign one mechanism to each ground truth by the decision tree of the module docstring; in_win is all True when not applicable (non-DSHP)."""
    m = np.where(right < tau, np.where(other >= tau, INTER, BG), np.where(covered, CONFLICT, NMS))
    miss = best < t
    near = (best >= np.minimum(t, tol)) & (best > 0)
    m = np.where(miss, np.where(~in_win, GATE, np.where(near, NOISE, REGRESS)), m)
    return np.where(hit, TP, m)


class AuditValidator(DetectionValidator):
    """Detection validator: additionally records the candidates before NMS and attributes each ground truth."""

    taus = (0.05, 0.3)
    t, delta = 0.5, 1.0
    last = None

    def init_metrics(self, model):
        super().init_metrics(model)
        self.rows = defaultdict(list)
        AuditValidator.last = self

    def postprocess(self, preds):
        self.raw = (preds[0] if isinstance(preds, (list, tuple)) else preds).detach().float()
        assert self.raw.shape[1] == 4 + self.nc, "needs the one-to-many head (nms=None); no pre-NMS candidates here"
        return super().postprocess(preds)

    def update_metrics(self, preds, batch):
        for si, pred in enumerate(preds):
            self.audit(si, pred, self._prepare_batch(si, batch))
        CAP.clear()
        super().update_metrics(preds, batch)

    def audit(self, si: int, pred: dict, pb: dict):
        gt, cls = pb["bboxes"].float(), pb["cls"].long()
        if not len(gt):
            return
        raw = self.raw[si].T  # (N, 4 + nc), input pixels
        best, right, other = candidate_stats(box_iou(gt, ops.xywh2xyxy(raw[:, :4])), raw[:, 4:], cls, self.t)
        h, w = pb["ori_shape"][:2]
        ori = ops.scale_boxes(pb["imgsz"], gt.clone(), pb["ori_shape"], ratio_pad=pb["ratio_pad"]).cpu().numpy()
        ow, oh = np.maximum(ori[:, 2] - ori[:, 0], 1e-6), np.maximum(ori[:, 3] - ori[:, 1], 1e-6)
        centers = np.stack(((ori[:, 0] + ori[:, 2]) / 2, (ori[:, 1] + ori[:, 3]) / 2), 1)

        in_win = torch.ones(len(gt), dtype=torch.bool, device=gt.device)
        if CAP:  # whether the window of the ground-truth centre was selected, same algorithm as DSHPDetect._window_cells
            s = CAP["win"] * CAP["stride"]
            cx, cy = ((gt[:, 0] + gt[:, 2]) / 2 / s).long(), ((gt[:, 1] + gt[:, 3]) / 2 / s).long()
            idx = cy.clamp(0, CAP["gh"] - 1) * CAP["gw"] + cx.clamp(0, CAP["gw"] - 1)
            in_win = torch.isin(idx, CAP["windows"][si])

        conf, det_cls = pred["conf"].float(), pred["cls"].long()
        iou_dt = box_iou(gt, pred["bboxes"].float()).cpu().numpy() if len(conf) else np.zeros((len(gt), 0))
        best, right, other, win = (x.cpu().numpy() for x in (best, right, other, in_win))
        tol = iou_shift(ow, oh, self.delta)
        mechs = []
        for tau in self.taus:
            keep = (conf >= tau).cpu().numpy()
            hit, covered = match_dets(iou_dt[:, keep], conf.cpu().numpy()[keep], det_cls.cpu().numpy()[keep],
                                      cls.cpu().numpy(), self.t)
            mechs.append(attribute(best, right, other, tol, win, hit, covered, self.t, tau))
        size_in = ((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])).clamp(min=0).sqrt().cpu().numpy()
        rows = {"size": np.sqrt(ow * oh), "size_in": size_in, "density": local_density(centers, centers, max(h, w) / 20),
                "cls": cls.cpu().numpy(),
                "in_win": win, "best_iou": best, "mech": np.stack(mechs, 1)}
        for k, v in rows.items():
            self.rows[k].append(v)


def patch_head():
    """Record the windows selected in each batch. DSHPDetect.forward clears self.windows at the end, so they are taken at gather time."""
    orig = DSHPDetect._gather_windows

    def gather(self, x):
        h, w = self.p2.shape[-2:]
        CAP.update(windows=self.windows.detach().clone(), win=self.win, stride=float(self.stride[0]),
                   gh=(h + self.pad[0]) // self.win, gw=(w + self.pad[1]) // self.win)
        return orig(self, x)

    DSHPDetect._gather_windows = gather


def run(args):
    patch_head()
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"_r{args.r:g}" if args.r is not None else ""
    for pt in args.weights:
        name = pt.parent.parent.name if pt.parent.name == "weights" else pt.stem
        path = args.out / f"{name}_{args.split}{tag}.npz"
        if path.exists():
            print(f"skip {path.name} (exists)", flush=True)
            continue
        model = YOLO(pt)
        head = model.model.model[-1]
        if args.r is not None:
            if not hasattr(head, "r"):
                print(f"skip {name} (not DSHP, no r)", flush=True)
                continue
            head.r = args.r
        m = model.val(validator=AuditValidator, data=args.data, split=args.split, imgsz=args.imgsz, batch=args.batch,
                      max_det=args.max_det, half=True, device=args.device, plots=False, verbose=False,
                      project=str(args.out / "val"), name=path.stem, exist_ok=True)
        v = AuditValidator.last
        arr = {k: np.concatenate(x) for k, x in v.rows.items()}
        np.savez_compressed(path, **arr, taus=np.array(v.taus), map50=m.box.map50, map=m.box.map, dshp=hasattr(head, "r"))
        print(f"{path.name}: {len(arr['size'])} ground truths, mAP50 {m.box.map50:.4f} / mAP50-95 {m.box.map:.4f}, "
              f"tp {np.mean(arr['mech'] == TP, 0).round(4).tolist()} (τ={list(v.taus)})", flush=True)


def fractions(mech: np.ndarray, mask: np.ndarray) -> list[float]:
    """Share (%) of each mechanism within mask."""
    return [float((mech[mask] == i).mean() * 100) if mask.any() else float("nan") for i in range(len(MECHS))]


def fmt(xs: list[float]) -> str:
    return f"{st.mean(xs):.1f}±{st.stdev(xs):.1f}" if len(xs) > 1 else f"{xs[0]:.1f}"


def report(args):
    # files produced by run --r carry _r<value> in their name (e.g. vis_r1_s0_test_r0.25.npz) and must match too
    files = sorted(f for f in args.out.glob(f"*_{args.split}*.npz") if re.search(r"_s\d_" + args.split + r"(_r[\d.]+)?$", f.stem))
    groups = defaultdict(list)
    for f in files:
        groups[re.sub(r"_s\d_" + args.split + r"(_r[\d.]+)?$", "", f.stem)].append(f)
    bins = {**{f"size {k}": ("size", *v) for k, v in SIZE_BINS.items() if k != "tiny"},
            **{f"input {lo}-{hi}px": ("size_in", lo, hi) for lo, hi in INPUT_BINS},
            **{f"density {k}": ("density", *v) for k, v in DENSITY_BINS.items()}}
    for name, fs in groups.items():
        data = [np.load(f) for f in fs]
        n = len(data)
        print(f"\n## {name} ({args.split}, {n} seeds, mAP50-95 {fmt([float(d['map']) * 100 for d in data])})\n")
        for ti, tau in enumerate(data[0]["taus"]):
            print(f"tau = {tau:g}, % of the ground truths in each bin:\n")
            print("| bin | ground truths | window coverage | " + " | ".join(MECHS) + " |")
            print("|---|---|---|" + "---|" * len(MECHS))
            for lbl, (key, lo, hi) in bins.items():
                cells, cover = [[] for _ in MECHS], []
                for d in data:
                    mask = (d[key] >= lo) & (d[key] < hi)
                    for c, x in zip(cells, fractions(d["mech"][:, ti], mask)):
                        c.append(x)
                    cover.append(float(d["in_win"][mask].mean() * 100))
                cov = fmt(cover) if bool(data[0]["dshp"]) else "—"
                print(f"| {lbl} | {int(mask.sum())} | {cov} | " + " | ".join(fmt(c) for c in cells) + " |")
            print()
        # gate counterfactual: of the ground truths classified as gate at r=0.25, how many are detected with all windows selected; compared only for the same order and count
        for ti, tau in enumerate(data[0]["taus"]):
            rec, seen = {k: [] for k in SIZE_BINS if k != "tiny"}, 0
            for f, d in zip(fs, data):
                g = f.with_name(f.stem + "_r1.npz")
                if not g.exists():
                    continue
                r1 = np.load(g)
                assert len(r1["size"]) == len(d["size"])
                seen += 1
                for k, (lo, hi) in ((k, SIZE_BINS[k]) for k in rec):
                    m = (d["mech"][:, ti] == GATE) & (d["size"] >= lo) & (d["size"] < hi)
                    if m.any():
                        rec[k].append(float((r1["mech"][:, ti][m] == TP).mean() * 100))
            if seen:
                print(f"gate counterfactual tau={tau:g}: % detected with all windows selected: " + ", ".join(f"{k} {fmt(v)}" for k, v in rec.items() if v) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("weights", nargs="+", type=Path)
    a.add_argument("--out", type=Path, default=Path("runs/miss_audit"))
    a.add_argument("--data", default="VisDrone.yaml")
    a.add_argument("--split", default="val", choices=["val", "test"])
    a.add_argument("--imgsz", type=int, default=640)
    a.add_argument("--max-det", type=int, default=500)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--device", default="0")
    a.add_argument("--r", type=float, help="set the DSHP window fraction to this value at inference (no retraining); file names carry _r<value>")
    b = sub.add_parser("report")
    b.add_argument("out", type=Path)
    b.add_argument("--split", default="val", choices=["val", "test"])
    args = p.parse_args()
    run(args) if args.cmd == "run" else report(args)


if __name__ == "__main__":
    main()
