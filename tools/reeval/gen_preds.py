"""Test-set predictions with the test protocol of the paper (FP32, batch 32 rect, conf 0.001, NMS IoU 0.7, max_det per dataset,
one-to-many head + NMS), stored per image together with the ground truth (original-image pixels) as compressed npz for
reeval_metrics.py. For OSHP models the window-selection rule can be swapped at inference (Table 9, bottom).

Selection rules (--select; only the top-K score at inference changes, weights unchanged, K = ceil(r x number of windows) unchanged):
  density  occupancy head (default)
  random   uniform random per batch (torch seed 0, reproducible)
  p3cls    highest class probability of the one-to-many branch of the P3 head, max over each window (same max-pool as the occupancy head)
  oracle   ground-truth occupancy: windows containing the centre of a ground truth with sqrt(area) < occ input pixels first
           (same definition as the training target), the rest filled by occupancy
For OSHP models also recorded per batch:
  - window recall: fraction of ground-truth centres with original sqrt(area) < 16 px that fall in selected windows (vt < 8 and
    t 8-16 separately), and with the training-target definition (input < occ px);
  - per-image budget level: frac = fraction of windows with occupancy probability > 0.5, level = first entry of LEVELS >= frac
    (per-image budget rule of the paper); statistics only, K unchanged.
Usage: python tools/reeval/gen_preds.py <vis|aitod|tt100k> <run directory> [...] [--select density] [--r 0.25] [--tag suffix]
Output: runs/reeval/pred/<ds>/<run><tag>.npz; summary rows appended to runs/reeval/out/gen_<ds>.csv (rows with the same name skipped).
"""
import argparse
import csv
import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from eval_test import CFG, RTTestValidator, TestValidator  # noqa: E402

from ultralytics import RTDETR, YOLO  # noqa: E402
from ultralytics.nn.modules.head import Detect  # noqa: E402

DATA_ROOT = Path(__file__).resolve().parents[2] / "datasets"
OUT = Path(__file__).resolve().parents[2] / "runs/reeval"
LEVELS = (0.05, 0.1, 0.25, 0.5)
STATE = {"select": "density", "batch": None, "stats": None}


def new_stats():
    return {"tiny": [0, 0], "vt": [0, 0], "t": [0, 0], "occ": [0, 0], "levels": [], "k": []}


def select_forward(self, x):
    """DSHPDetect inference forward (without the dense branch), window scores according to STATE['select']."""
    x = x[:4]
    self.p2 = x[0]
    self.pad = (-x[0].shape[-2] % self.win, -x[0].shape[-1] % self.win)
    xw = x[:2]
    if any(self.pad):
        ph, pw = self.pad
        xw = [F.pad(x[0], (0, pw, 0, ph)), F.pad(x[1], (0, pw // 2, 0, ph // 2))]
    self.density = F.max_pool2d(self.dens(xw[1]), self.win // 2).flatten(1)
    n = self.density.shape[1]
    k = math.ceil(self.r * n)
    gh, gw = (x[0].shape[-2] + self.pad[0]) // self.win, (x[0].shape[-1] + self.pad[1]) // self.win
    occ_t = occupancy(self, x[0].shape[-2:], gh, gw)
    sel = STATE["select"]
    if sel == "density":
        s = self.density
    elif sel == "random":
        s = torch.rand_like(self.density)
    elif sel == "p3cls":
        heads = self.cv3 if getattr(self, "cv3", None) is not None else self.one2one_cv3
        s = F.max_pool2d(heads[1](xw[1]).sigmoid().amax(1, keepdim=True), self.win // 2).flatten(1)
    elif sel == "oracle":
        s = occ_t * 10.0 + self.density.sigmoid()
    else:
        raise ValueError(sel)
    self.windows = s.topk(k, 1).indices
    record(self, occ_t, gh, gw)
    w = self.cv(self._gather_windows(xw))
    y = Detect.forward(self, [w, *x[1:]])
    self.p2 = self.density = self.windows = None
    return y


def gt_of_batch(self):
    """Ground truth of the current batch: batch_idx, normalised xywh (relative to the letterboxed input), letterbox scale of each image."""
    b = STATE["batch"]
    dev = self.density.device
    if b is None or b["img"].shape[0] != self.density.shape[0] or tuple(b["img"].shape[-2:]) != tuple(4 * s for s in self.p2.shape[-2:]):
        return torch.zeros(0, dtype=torch.long, device=dev), torch.zeros(0, 4, device=dev), None  # forward passes that are not data batches (warm-up etc.)
    return b["batch_idx"].to(dev).long(), b["bboxes"].to(dev).float(), [rp[0][0] for rp in b["ratio_pad"]]


def occupancy(self, p2hw, gh, gw):
    """(B, n_windows) 0/1: windows containing the centre of a ground truth with sqrt(area) < occ_px input pixels (same definition as the occupancy training target)."""
    bi, xywh, _ = gt_of_batch(self)
    h, w = p2hw
    s = 4.0
    tgt = torch.zeros_like(self.density)
    if len(bi):
        tiny = (xywh[:, 2] * xywh[:, 3] * (h * w * s * s)).sqrt() < self.occ_px
        idx = (xywh[:, 1] * (h / self.win)).long().clamp_(max=gh - 1) * gw + (xywh[:, 0] * (w / self.win)).long().clamp_(max=gw - 1)
        flat = tgt.view(-1)
        flat.index_fill_(0, (bi * gh * gw + idx)[tiny], 1.0)
    return tgt


def record(self, occ_t, gh, gw):
    st = STATE["stats"]
    bi, xywh, gains = gt_of_batch(self)
    if gains is None:
        return
    h, w = self.p2.shape[-2:]
    hin, win_ = h * 4.0, w * 4.0
    sel = torch.zeros_like(self.density, dtype=torch.bool).scatter_(1, self.windows, True)
    frac = (self.density.sigmoid() > 0.5).float().mean(1)
    for f in frac.tolist():
        st["levels"].append(next((r for r in LEVELS if r >= f), LEVELS[-1]))
    st["k"].append(int(self.windows.shape[1]))
    if not len(bi):
        return
    idx = (xywh[:, 1] * (h / self.win)).long().clamp_(max=gh - 1) * gw + (xywh[:, 0] * (w / self.win)).long().clamp_(max=gw - 1)
    hit = sel[bi, idx]
    g = torch.tensor(gains, device=xywh.device)[bi]
    size_in = (xywh[:, 2] * win_ * xywh[:, 3] * hin).sqrt()
    size_or = size_in / g
    for key, m in (("tiny", size_or < 16), ("vt", size_or < 8), ("t", (size_or >= 8) & (size_or < 16)), ("occ", size_in < self.occ_px)):
        st[key][0] += int((hit & m).sum())
        st[key][1] += int(m.sum())


class StashValidator(TestValidator):
    def preprocess(self, batch):
        batch = super().preprocess(batch)
        STATE["batch"] = batch
        return batch


class RTStashValidator(StashValidator, RTTestValidator):
    pass


def save_records(path, records):
    names = [r[0] for r in records]
    cnt_p = np.array([len(r[2]) for r in records])
    cnt_g = np.array([len(r[5]) for r in records])
    cat = lambda i, d: np.concatenate([r[i].reshape(-1, d) if d > 1 else r[i].reshape(-1) for r in records]) if records else np.zeros(0)
    np.savez_compressed(path, names=np.array(names), cnt_p=cnt_p, cnt_g=cnt_g, pb=cat(1, 4).astype(np.float32),
                        pc=cat(2, 1).astype(np.float32), pk=cat(3, 1).astype(np.int16), gb=cat(4, 4).astype(np.float32),
                        gc=cat(5, 1).astype(np.int16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["vis", "aitod", "tt100k"])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--select", default="density", choices=["density", "random", "p3cls", "oracle"])
    ap.add_argument("--r", type=float, help="window budget at inference (default: the r stored in the weights)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--rtdetr", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    ds = {"vis": "visdrone", "aitod": "aitod", "tt100k": "tt100k"}[a.dataset]
    cfg = CFG[ds]
    data = DATA_ROOT / cfg["data"]
    data = str(data) if data.exists() else cfg["data"]
    (OUT / "pred" / a.dataset).mkdir(parents=True, exist_ok=True)
    out_csv = OUT / "out" / f"gen_{a.dataset}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_csv.exists():
        done = {r["tag"] for r in csv.DictReader(open(out_csv, encoding="utf-8"))}
    fields = ["time", "tag", "run", "select", "r", "images", "mAP50", "mAP50-95", "recall_tiny", "recall_vt", "recall_t", "recall_occ",
              "n_tiny", "levels", "mean_level", "seconds"]
    for run in a.runs:
        tag = run.name + a.tag
        if tag in done:
            print("skip", tag, flush=True)
            continue
        t0 = time.time()
        model = RTDETR(run / "weights/best.pt") if a.rtdetr else YOLO(run / "weights/best.pt")
        head = model.model.model[-1]
        dshp = hasattr(head, "dens")
        if dshp and not getattr(head, "dense", False):
            if a.r is not None:
                head.r = a.r
            head.rand = False
            head.forward = types.MethodType(select_forward, head)
        elif a.select != "density" or a.r is not None:
            print("skip", tag, "(not a sparse DSHP model, selector cannot be swapped)", flush=True)
            continue
        STATE.update(select=a.select, stats=new_stats(), batch=None)
        torch.manual_seed(0)
        val = RTStashValidator if a.rtdetr else StashValidator
        m = model.val(validator=val, data=data, split="test", imgsz=cfg["imgsz"], batch=a.batch, max_det=cfg["max_det"], conf=0.001,
                      iou=0.7, half=False, device=0, plots=False, verbose=False, project=str(OUT / "stage"), name="cur", exist_ok=True)
        v = TestValidator.last
        save_records(OUT / "pred" / a.dataset / f"{tag}.npz", v.records)
        st = STATE["stats"]
        rec = lambda k: round(100 * st[k][0] / st[k][1], 2) if st[k][1] else ""
        lv = {str(r): round(100 * st["levels"].count(r) / len(st["levels"]), 2) for r in LEVELS} if st["levels"] else {}
        row = {"time": time.strftime("%m-%d %H:%M"), "tag": tag, "run": run.name, "select": a.select if dshp else "",
               "r": (head.r if dshp and not getattr(head, "dense", False) else ""), "images": len(v.records),
               "mAP50": round(m.box.map50 * 100, 2), "mAP50-95": round(m.box.map * 100, 2),
               "recall_tiny": rec("tiny"), "recall_vt": rec("vt"), "recall_t": rec("t"), "recall_occ": rec("occ"), "n_tiny": st["tiny"][1],
               "levels": json.dumps(lv), "mean_level": round(float(np.mean(st["levels"])), 4) if st["levels"] else "",
               "seconds": round(time.time() - t0)}
        new = not out_csv.exists()
        with open(out_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fields)
            if new:
                w.writeheader()
            w.writerow(row)
        print(row, flush=True)


if __name__ == "__main__":
    main()
