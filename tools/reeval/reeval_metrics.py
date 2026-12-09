"""Metrics of the FP32 re-evaluation: reads the per-image prediction npz files written by gen_preds.py and computes all protocols
in one pass, written as json.

Same tools as the paper (C++ matching of faster-coco-eval + NA-AP / density strata of tiny_metrics), additionally:
  AP^tiny variants   AP^tiny (standard), AP50^tiny; NA-AP with a threshold floor (min(t0, max(IoU_delta, 0.25)), so the
                     threshold does not drop to 0 when w <= delta); NWD-AP (IoU replaced by the normalised Wasserstein distance
                     exp(-W2/C), C=12.8, as in the AI-TOD/NWD paper), all at the tiny level
  DRR variants       original definition; detections with rho=0 (no ground truth within R) as a separate stratum not counted in
                     any stratum; strata by the terciles of the ground-truth rho of each test set
  ignore regions     VisDrone official rule: detections and ground truths with more than half of their area inside class-0
                     ignore regions are removed (as dropObjectsInIgr of the official toolkit), then scored
  AI-TOD protocol    AI-TOD-v2 with the official json ground truth (aitodv2_test.json), maxDets 1500, vt/t/s/m bins
  TinyPerson         see the tp sub-command
Usage:
  python tools/reeval/reeval_metrics.py run [--ds vis aitod tt100k] [--jobs 32]   # one json per npz: runs/reeval/out/metrics/<ds>/<tag>.json
  python tools/reeval/reeval_metrics.py tp [--jobs 16]                            # TinyPerson AP^tiny_50 / AP^tiny_25 (official definition)
"""
import argparse
import ctypes
import gc
import os
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from faster_coco_eval import COCO, COCOeval_faster  # noqa: E402
from faster_coco_eval.core import mask as maskUtils  # noqa: E402
from tiny_metrics import DENSITY_BINS, SIZE_BINS, iou_shift, local_density  # noqa: E402

REV = Path(__file__).resolve().parents[2] / "runs/reeval"
IMG_DIRS = {"vis": "datasets/VisDrone/images/test", "aitod": "datasets/AI-TOD-v2/images/test",
            "tt100k": "datasets/TT100K45_1280/images/test"}
MAXDET = {"vis": 500, "aitod": 1500, "tt100k": 300}
NWD_C = 12.8


class Eval(COCOeval_faster):
    """mode: iou (standard), na (NA-AP, optionally with a threshold floor), nwd (NWD instead of IoU)."""

    mode, delta, floor = "iou", 0.0, 0.0

    def computeIoU(self, imgId, catId):
        if self.mode == "iou" or (self.mode == "na" and self.delta <= 0):
            return super().computeIoU(imgId, catId)
        p = self.params
        gt = self.gt_dataset.get_instances([imgId], [catId], True)[0][0]
        dt = self.dt_dataset.get_instances([imgId], [catId], True)[0][0]
        if len(gt) == 0 or len(dt) == 0:
            return []
        inds = np.argsort([-d["score"] for d in dt], kind="mergesort")
        dt = [dt[i] for i in inds][: p.maxDets[-1]]
        g = np.array([x["bbox"] for x in gt], float)
        d = np.array([x["bbox"] for x in dt], float)
        crowd = [int(o.get("iscrowd", 0)) for o in gt]
        ious = np.asarray(maskUtils.iou(d.tolist(), g.tolist(), crowd))
        if self.mode == "na":
            tg = iou_shift(g[:, 2], g[:, 3], self.delta)
            if self.floor > 0:
                tg = np.maximum(tg, self.floor)
            return np.where(ious >= tg[None], ious + 1.0, ious)
        # NWD: square root of centre distance^2 + ((w1-w2)^2 + (h1-h2)^2)/4, then exp(-./C)
        cd = (d[:, None, 0] + d[:, None, 2] / 2 - g[None, :, 0] - g[None, :, 2] / 2) ** 2 + \
             (d[:, None, 1] + d[:, None, 3] / 2 - g[None, :, 1] - g[None, :, 3] / 2) ** 2
        wh = ((d[:, None, 2] - g[None, :, 2]) ** 2 + (d[:, None, 3] - g[None, :, 3]) ** 2) / 4
        nwd = np.exp(-np.sqrt(cd + wh) / NWD_C)
        return np.where(np.array(crowd, bool)[None], ious, nwd)


def _mem(tag):
    """A single AI-TOD file exceeds 50G: record memory after each evaluation and return free memory to the system."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    if os.environ.get("REV_MEMLOG"):
        st = dict(l.split(":", 1) for l in open("/proc/self/status") if l.startswith(("VmRSS", "VmHWM")))
        with open(os.environ["REV_MEMLOG"], "a") as f:
            f.write(f"{tag} rss={st['VmRSS'].strip()} hwm={st['VmHWM'].strip()}\n")


def coco_run(gt_dict, preds, bins, area_key, maxdet, mode="iou", delta=0.0, floor=0.0, iou_thrs=None):
    gt = COCO(json.loads(json.dumps(gt_dict)))
    for a in gt.dataset["annotations"]:
        a["area"] = a[area_key]
    gt.createIndex()
    dt = gt.loadRes(json.loads(json.dumps(preds))) if preds else None
    if dt is None:
        return {}
    for a in dt.dataset["annotations"]:
        a["area"] = a[area_key]
    dt.createIndex()
    ev = Eval(gt, dt, iouType="bbox", print_function=lambda *a, **k: None, separate_eval=True)
    ev.mode, ev.delta, ev.floor = mode, delta, floor
    if iou_thrs is not None:
        ev.params.iouThrs = np.array(iou_thrs)
    ev.params.maxDets = [1, 10, maxdet]
    ev.params.areaRng = [[0, 1e10], *[[lo, hi] for lo, hi in bins.values()]]
    ev.params.areaRngLbl = ["all", *bins]
    ev.evaluate()
    ev.accumulate()
    prec = ev.eval["precision"]
    out = {}
    for ai, lbl in enumerate(ev.params.areaRngLbl):
        p = prec[:, :, :, ai, -1]
        k_ap = [p[:, :, k][p[:, :, k] > -1].mean() if (p[:, :, k] > -1).any() else np.nan for k in range(p.shape[2])]
        k_50 = [p[0, :, k][p[0, :, k] > -1].mean() if (p[0, :, k] > -1).any() else np.nan for k in range(p.shape[2])]
        out[lbl] = {"AP": float(np.nanmean(k_ap) * 100), "AP50": float(np.nanmean(k_50) * 100)}
    del ev, dt, gt, prec
    _mem(f"{mode}/{area_key}/{len(bins)}")
    return out


def load(path):
    # npz decompresses the whole array on every z[key], and slices keep the whole block referenced. Read each once.
    with np.load(path) as z:
        names, cp, cg = z["names"], z["cnt_p"], z["cnt_g"]
        pb, pc, pk, gb, gc = (z[k] for k in ("pb", "pc", "pk", "gb", "gc"))
    op, og = np.concatenate([[0], np.cumsum(cp)]), np.concatenate([[0], np.cumsum(cg)])
    return [(str(names[i]), pb[op[i]:op[i + 1]], pc[op[i]:op[i + 1]], pk[op[i]:op[i + 1]],
             gb[og[i]:og[i + 1]], gc[og[i]:og[i + 1]]) for i in range(len(names))]


def sizes(ds):
    f = REV / "out" / f"sizes_{ds}.json"
    if f.exists():
        return json.loads(f.read_text())
    from PIL import Image
    s = {p.name: Image.open(p).size for p in sorted(Path(IMG_DIRS[ds]).iterdir())}
    f.write_text(json.dumps(s))
    return s


def to_coco(records, sz, official=None):
    """records -> (gt_dict, preds). official: AI-TOD official json (ground truth replaced by the official one, class ids from 0)."""
    if official:
        gt_dict = official
        ids = {im["file_name"]: im["id"] for im in gt_dict["images"]}
        off = 0
    else:
        ids = {r[0]: i + 1 for i, r in enumerate(records)}
        off = 1
        anns = []
        for n, *_, gb, gc in records:
            for b, c in zip(gb.tolist(), gc.tolist()):
                anns.append({"id": len(anns) + 1, "image_id": ids[n], "category_id": int(c) + 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                             "iscrowd": 0})
        ncls = int(max((a["category_id"] for a in anns), default=0))
        gt_dict = {"images": [{"id": ids[n], "file_name": n, "width": sz[n][0], "height": sz[n][1]} for n, *_ in records],
                   "annotations": anns, "categories": [{"id": i} for i in range(1, ncls + 1)]}
    preds = []
    for n, pb, pc, pk, *_ in records:
        for b, s, k in zip(pb.tolist(), pc.tolist(), pk.tolist()):
            preds.append({"image_id": ids[n], "category_id": int(k) + off, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": float(s)})
    add_fields(gt_dict, preds)
    return gt_dict, preds


def add_fields(gt_dict, preds):
    imgs = {im["id"]: im for im in gt_dict["images"]}
    by_g, by_d = {}, {}
    for a in gt_dict["annotations"]:
        by_g.setdefault(a["image_id"], []).append(a)
    for d in preds:
        by_d.setdefault(d["image_id"], []).append(d)
    for i, im in imgs.items():
        r = max(im["width"], im["height"]) / 20
        g = by_g.get(i, [])
        cg = np.array([[a["bbox"][0] + a["bbox"][2] / 2, a["bbox"][1] + a["bbox"][3] / 2] for a in g]).reshape(-1, 2)
        for a, rho in zip(g, local_density(cg, cg, r)):
            a["density"] = float(rho)
        ds_ = by_d.get(i, [])
        cd = np.array([[d["bbox"][0] + d["bbox"][2] / 2, d["bbox"][1] + d["bbox"][3] / 2] for d in ds_]).reshape(-1, 2)
        for d, rho in zip(ds_, local_density(cd, cg, r)):
            d["density"] = float(rho)
    for x in (*gt_dict["annotations"], *preds):
        x["size_area"] = x["bbox"][2] * x["bbox"][3]
        x.setdefault("iscrowd", 0)


def tertile_bins(gt_dict):
    rho = np.array([a["density"] for a in gt_dict["annotations"]])
    q1, q2 = np.quantile(rho, [1 / 3, 2 / 3])
    q1, q2 = np.floor(q1) + 0.5, max(np.floor(q2) + 0.5, np.floor(q1) + 1.5)
    return {"sparse": (0, q1), "medium": (q1, q2), "dense": (q2, 1e9)}


def ds_block(gt_dict, preds, bins, maxdet):
    r = coco_run(gt_dict, preds, bins, "density", maxdet)
    o = {f"DS_{k}": r[k]["AP"] for k in bins}
    o["DRR"] = o["DS_dense"] / o["DS_sparse"] if o["DS_sparse"] else float("nan")
    o["DB"] = float(np.mean([r[k]["AP"] for k in bins]))
    return o


def ignore_filter(records, ign):
    """VisDrone official dropObjectsInIgr: detections and ground truths with more than 0.5 of their area inside the (union of) ignore regions are removed."""
    out, n_d, n_g = [], 0, 0
    for n, pb, pc, pk, gb, gc in records:
        regs = ign.get(n.rsplit(".", 1)[0])
        if not regs:
            out.append((n, pb, pc, pk, gb, gc))
            continue
        H = int(max(max(y + h for x, y, w, h in regs), pb[:, 3].max() if len(pb) else 0, gb[:, 3].max() if len(gb) else 0)) + 2
        W = int(max(max(x + w for x, y, w, h in regs), pb[:, 2].max() if len(pb) else 0, gb[:, 2].max() if len(gb) else 0)) + 2
        m = np.zeros((H, W), np.float32)
        for x, y, w, h in regs:
            m[max(y, 0):y + h, max(x, 0):x + w] = 1
        ii = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

        def frac(b):
            if not len(b):
                return np.zeros(0)
            x1, y1 = np.clip(np.floor(b[:, 0]), 0, W).astype(int), np.clip(np.floor(b[:, 1]), 0, H).astype(int)
            x2, y2 = np.clip(np.ceil(b[:, 2]), 0, W).astype(int), np.clip(np.ceil(b[:, 3]), 0, H).astype(int)
            s = ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]
            return s / np.maximum((x2 - x1) * (y2 - y1), 1)

        kd, kg = frac(pb) <= 0.5, frac(gb) <= 0.5
        n_d += int((~kd).sum())
        n_g += int((~kg).sum())
        out.append((n, pb[kd], pc[kd], pk[kd], gb[kg], gc[kg]))
    return out, n_d, n_g


def one(args):
    ds, path = args
    dst = REV / "out" / "metrics" / ds / (Path(path).stem + ".json")
    if dst.exists():
        return str(dst), "skip"
    md = MAXDET[ds]
    records = load(path)
    gt_dict, preds = to_coco(records, sizes(ds))
    sb = {k: (lo ** 2, hi ** 2) for k, (lo, hi) in SIZE_BINS.items()}
    res = {"n_pred": len(preds), "n_gt": len(gt_dict["annotations"])}
    std = coco_run(gt_dict, preds, sb, "size_area", md)
    res["COCO"] = {"AP": std["all"]["AP"], "AP50": std["all"]["AP50"], **{f"AP_{k}": std[k]["AP"] for k in sb}, "AP50_tiny": std["tiny"]["AP50"]}
    na = coco_run(gt_dict, preds, sb, "size_area", md, "na", 1.0)
    res["NA"] = {"AP": na["all"]["AP"], **{f"AP_{k}": na[k]["AP"] for k in sb}}
    naf = coco_run(gt_dict, preds, sb, "size_area", md, "na", 1.0, 0.25)
    res["NA_floor25"] = {"AP": naf["all"]["AP"], **{f"AP_{k}": naf[k]["AP"] for k in sb}}
    nwd = coco_run(gt_dict, preds, sb, "size_area", md, "nwd")
    res["NWD"] = {"AP": nwd["all"]["AP"], "AP50": nwd["all"]["AP50"], "AP_tiny": nwd["tiny"]["AP"], "AP50_tiny": nwd["tiny"]["AP50"]}
    res["DS"] = ds_block(gt_dict, preds, DENSITY_BINS, md)
    pb = [dict(d, density=-1.0) if d["density"] == 0 else d for d in preds]
    res["DS_bgsep"] = ds_block(gt_dict, pb, DENSITY_BINS, md)
    res["DS_bgsep"]["bg_share"] = float(np.mean([d["density"] == 0 for d in preds])) if preds else 0.0
    tb = tertile_bins(gt_dict)
    res["DS_tert"] = {**ds_block(gt_dict, preds, tb, md), "bins": tb}
    res["DS_tert_bgsep"] = ds_block(gt_dict, pb, tb, md)
    if ds == "vis":
        ign = json.loads((REV / "testdev_ignore_others.json").read_text())["ignored"]
        fr, nd, ng = ignore_filter(records, ign)
        g2, p2 = to_coco(fr, sizes(ds))
        s2 = coco_run(g2, p2, sb, "size_area", md)
        n2 = coco_run(g2, p2, sb, "size_area", md, "na", 1.0)
        res["VIS_ignore"] = {"AP": s2["all"]["AP"], "AP50": s2["all"]["AP50"], "AP_tiny": s2["tiny"]["AP"], "NA_AP_tiny": n2["tiny"]["AP"],
                             **ds_block(g2, p2, DENSITY_BINS, md), "dropped_dets": nd, "dropped_gt": ng}
    if ds == "aitod":
        off = json.loads((REV / "aitodv2_test.json").read_text())
        g3, p3 = to_coco(records, None, official=off)
        ab = {"vt": (0, 8 ** 2), "t": (8 ** 2, 16 ** 2), "s": (16 ** 2, 32 ** 2), "m": (32 ** 2, 64 ** 2)}
        s3 = coco_run(g3, p3, ab, "size_area", 1500)
        r50 = coco_run(g3, p3, ab, "size_area", 1500, iou_thrs=[0.5])
        r75 = coco_run(g3, p3, ab, "size_area", 1500, iou_thrs=[0.75])
        res["AITOD_official"] = {"AP": s3["all"]["AP"], "AP50": r50["all"]["AP"], "AP75": r75["all"]["AP"], **{f"AP_{k}": s3[k]["AP"] for k in ab},
                                 "n_gt": len(g3["annotations"])}
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(res, indent=1))
    return str(dst), "ok"


def tp_one(pred):
    """TinyPerson official protocol: tiny = 2-20 px (sqrt(area), original image), tiny1 2-8 / tiny2 8-12 / tiny3 12-20 / small 20-32;
    detections with IoD (intersection / detection area) >= 0.5 to an ignore box are removed (same rule as the transfer test); IoU 0.5 and 0.25, maxDets 200."""
    dst = REV / "out" / "metrics" / "tp" / (pred.parent.name + ".json")
    if dst.exists():
        return str(dst), "skip"
    root = Path("datasets/TinyPerson")
    ign = json.loads((root / "ignore_test.json").read_text())
    from PIL import Image
    imgs, anns = [], []
    for i, p in enumerate(sorted((root / "images/test").iterdir()), 1):
        w, h = Image.open(p).size
        imgs.append({"id": i, "file_name": p.name, "width": w, "height": h})
        lb = root / "labels/test" / (p.stem + ".txt")
        for line in (lb.read_text().split("\n") if lb.exists() else []):
            if line.strip():
                _, xc, yc, bw, bh = map(float, line.split()[:5])
                anns.append({"id": len(anns) + 1, "image_id": i, "category_id": 1, "bbox": [(xc - bw / 2) * w, (yc - bh / 2) * h, bw * w, bh * h],
                             "iscrowd": 0})
    ids = {im["file_name"]: im["id"] for im in imgs}
    dets = json.loads(pred.read_text())
    keep = []
    for d in dets:
        x, y, w, h = d["bbox"]
        ok = True
        for ix, iy, iw, ih in ign.get(d["file_name"], []):
            inter = max(0, min(x + w, ix + iw) - max(x, ix)) * max(0, min(y + h, iy + ih) - max(y, iy))
            if w * h > 0 and inter / (w * h) >= 0.5:
                ok = False
                break
        if ok:
            keep.append({"image_id": ids[d["file_name"]], "category_id": 1, "bbox": d["bbox"], "score": d["score"]})
    gt_dict = {"images": imgs, "annotations": anns, "categories": [{"id": 1}]}
    for x in (*anns, *keep):
        x["size_area"] = x["bbox"][2] * x["bbox"][3]
    bins = {"tiny": (2 ** 2, 20 ** 2), "tiny1": (2 ** 2, 8 ** 2), "tiny2": (8 ** 2, 12 ** 2), "tiny3": (12 ** 2, 20 ** 2), "small": (20 ** 2, 32 ** 2)}
    res = {"n_pred": len(keep), "n_dropped": len(dets) - len(keep)}
    for thr in (0.5, 0.25):
        r = coco_run(gt_dict, keep, bins, "size_area", 200, iou_thrs=[thr])
        res[f"AP{int(thr * 100)}"] = {k: v["AP"] for k, v in r.items()}
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(res, indent=1))
    return str(dst), "ok"


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--ds", nargs="+", default=["vis", "aitod", "tt100k"])
    a.add_argument("--jobs", type=int, default=32)
    a.add_argument("--only", default="", help="only npz files whose name contains this substring")
    b = sp.add_parser("tp")
    b.add_argument("--jobs", type=int, default=16)
    b.add_argument("--dir", default="runs/transfer/tinyperson/pred_train")
    args = ap.parse_args()
    if args.cmd == "run":
        for ds in args.ds:
            sizes(ds)
        todo = [(ds, str(p)) for ds in args.ds for p in sorted((REV / "pred" / ds).glob("*.npz")) if args.only in p.name]
        with Pool(args.jobs) as pool:
            for d, s in pool.imap_unordered(one, todo):
                print(s, d, flush=True)
    else:
        todo = sorted(Path(args.dir).glob("*/predictions.json"))
        with Pool(args.jobs) as pool:
            for d, s in pool.imap_unordered(tp_one, todo):
                print(s, d, flush=True)


if __name__ == "__main__":
    main()
