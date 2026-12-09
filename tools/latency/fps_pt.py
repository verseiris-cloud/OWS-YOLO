"""Common PyTorch timing: same GPU, idle, FP32, batch 1, full test set; inference and post-processing (NMS) ms recorded separately, image reading and preprocessing excluded.

Post-processing follows the same path as the accuracy evaluation: conf 0.001, iou 0.7, multi_label, max_det of the evaluation. One-to-many head + NMS and the one-to-one head (where present) are timed separately.
In the same loop the same output is post-processed once more at conf 0.25 (deployment reading), timed separately, inference not repeated.
Post-processing of the one-to-one head only filters by conf (end2end=True), no NMS. External methods cannot use TensorRT, so this table uses PyTorch throughout.

Usage (with the GPU idle; --device cpu and --limit only for checking the script, timings are meaningless there):
    python tools/latency/fps_pt.py visdrone <run directory> [...] --e2e-for y26s,v10s --out results/fps/fps_pt.json
"""

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision  # noqa: nms.py uses torchvision only if it is already imported, otherwise a much slower Python loop; the validator and predictor also import it first

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression

ROOT = Path(__file__).resolve().parents[2]  # repository root (tools/<group>/<script>.py)
CFG = {
    "visdrone": dict(images="VisDrone/images/test", imgsz=640, max_det=500),
    "aitod": dict(images="AI-TOD-v2/images/test", imgsz=800, max_det=1500),
    "tt100k": dict(images="TT100K45_1280/images/test", imgsz=640, max_det=300),
}


def other_procs():
    """Compute processes on the GPU (other than this one)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    me = str(__import__("os").getpid())
    return [p.strip() for p in out.splitlines() if p.strip() and p.strip() != me]


def measure(run, cfg, imgs, dev, conf, iou, e2e, warmup):
    net = YOLO(run / "weights" / "best.pt").model
    head = net.model[-1]
    has_o2o = getattr(head, "one2one_cv2", None) is not None
    if e2e and not has_o2o:
        return None
    if has_o2o:
        head.end2end = bool(e2e)  # end-to-end off for the one-to-many head + NMS
    head.max_det = cfg["max_det"]  # used by the top-k of the one-to-one head; class default 300
    net = net.fuse(verbose=False).float().to(dev).eval()
    params = sum(p.numel() for p in net.parameters())
    branches = {k: getattr(net.model[-1], k, None) is not None for k in ("cv2", "one2one_cv2")}
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)  # random-window inference also samples
    infer, post, n_out, post25, n25 = [], [], [], [], []
    with torch.inference_mode():
        for i in range(warmup + len(imgs)):
            im = imgs[i % len(imgs)]
            x = torch.from_numpy(im).to(dev).float().div(255)[None]
            sync()
            t0 = time.perf_counter()
            y = net(x)
            sync()
            t1 = time.perf_counter()
            y = y[0] if isinstance(y, (list, tuple)) else y
            det = non_max_suppression(y, conf, iou, multi_label=True, max_det=cfg["max_det"], end2end=bool(e2e))
            sync()
            t2 = time.perf_counter()
            d25 = non_max_suppression(y, 0.25, iou, multi_label=True, max_det=cfg["max_det"], end2end=bool(e2e))
            sync()
            t3 = time.perf_counter()
            if i >= warmup:
                post25.append((t3 - t2) * 1e3)
                n25.append(len(d25[0]))
                infer.append((t1 - t0) * 1e3)
                post.append((t2 - t1) * 1e3)
                n_out.append(len(det[0]))
    mi, mp, m25 = float(np.mean(infer)), float(np.mean(post)), float(np.mean(post25))
    return {
        "head": "one2one" if e2e else "one2many+nms", "images": len(infer), "params_fused": params,
        "infer_ms": round(mi, 3), "post_ms": round(mp, 3), "total_ms": round(mi + mp, 3), "fps": round(1e3 / (mi + mp), 1),
        "infer_ms_p50": round(statistics.median(infer), 3), "post_ms_p50": round(statistics.median(post), 3),
        "post_ms_p95": round(float(np.percentile(post, 95)), 3), "mean_dets": round(float(np.mean(n_out)), 1),
        "post_ms_c25": round(m25, 3), "fps_c25": round(1e3 / (mi + m25), 1), "mean_dets_c25": round(float(np.mean(n25)), 1), "max_dets": max(n_out),
        "branches": branches,
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2) if dev.type == "cuda" else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", choices=CFG)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--e2e-for", default="", help="comma-separated; the one-to-one head is also timed when the run directory name contains one of these")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images, for checking the script")
    ap.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg = CFG[args.dataset]
    dev = torch.device("cpu" if args.device == "cpu" else f"cuda:{args.device}")
    paths = sorted(p for p in (args.data_root / cfg["images"]).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    paths = paths[: args.limit] if args.limit else paths
    lb = LetterBox((cfg["imgsz"], cfg["imgsz"]), auto=True, stride=32)  # scaled by the long side, as in val
    imgs = [np.ascontiguousarray(lb(image=cv2.imread(str(p)))[..., ::-1].transpose(2, 0, 1)) for p in paths]
    print(f"{args.dataset}: {len(imgs)} images, conf {args.conf} iou {args.iou} max_det {cfg['max_det']}", flush=True)
    res = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {"meta": {}, "models": {}}
    res["meta"] = {"dataset": args.dataset, "images": len(imgs), "conf": args.conf, "iou": args.iou, "max_det": cfg["max_det"], "imgsz": cfg["imgsz"],
                   "dtype": "float32", "batch": 1, "warmup": args.warmup,
                   "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "torch": torch.__version__, "torchvision": torchvision.__version__}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    keys = [k for k in args.e2e_for.split(",") if k]
    for run in args.runs:
        for e2e in (False, True):
            if e2e and not any(k in run.name for k in keys):
                continue
            key = f"{run.name}|{'e2e' if e2e else 'nms'}"
            if key in res["models"]:
                continue
            if dev.type == "cuda" and other_procs():
                raise SystemExit(f"other processes on the GPU {other_procs()}, not timed ({key})")
            r = measure(run, cfg, imgs, dev, args.conf, args.iou, e2e, args.warmup)
            if r is None:
                print(f"{key}: no one-to-one head, skipped", flush=True)
                continue
            if dev.type == "cuda" and other_procs():
                raise SystemExit(f"another process appeared on the GPU during timing {other_procs()}, result discarded ({key})")
            res["models"][key] = r
            args.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
            print(key, r, flush=True)


if __name__ == "__main__":
    main()
