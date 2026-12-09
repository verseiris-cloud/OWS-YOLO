"""Timing of external methods, protocol as in fps_pt.py: same GPU, idle, FP32, batch 1, full VisDrone test-dev, inference and post-processing ms recorded separately, image reading and preprocessing excluded;
conf 0.001, iou 0.7, multi_label, max_det 500 (same path as the evaluation); the same output is post-processed once more at conf 0.25.

ESOD and TPH depend on torch 1.13 (own venvs) and cannot run in the ultralytics process, so they are timed in separate processes on the same GPU right afterwards:
    rtdetr: python3 fps_ext.py rtdetr <best.pt> --imgsz 640 --key ... --out fps.json       (ultralytics environment; top-k is inside the decoder, post-processing only filters by conf)
    yolov5: <venv>/python fps_ext.py yolov5 <best.pt> --repo <repository> --imgsz 640 --key ... --out fps.json  (TPH, ESOD; ESOD uses the dense head of its evaluation, sparse_head off)
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision  # noqa: imported first, as in fps_pt.py


def other_procs():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return [p.strip() for p in out.splitlines() if p.strip() and p.strip() != str(os.getpid())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["rtdetr", "yolov5"])
    ap.add_argument("weights")
    ap.add_argument("--repo", default="")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--images", default="datasets/VisDrone/images/test")
    ap.add_argument("--max-det", type=int, default=500)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    sync = torch.cuda.synchronize

    if a.kind == "rtdetr":
        from ultralytics import RTDETR
        from ultralytics.data.augment import LetterBox
        net = RTDETR(a.weights).model.fuse(verbose=False).float().to(dev).eval()
        lb = LetterBox((a.imgsz, a.imgsz), auto=False, stride=32)  # the RT-DETR validator does not use rect: square images
        prep = lambda im: lb(image=im)
        def fwd(x):
            y = net(x)
            return y[0] if isinstance(y, (list, tuple)) else y

        def post(y, conf):
            b, s, l = y.split((4, 1, 1), dim=-1)
            s = s.squeeze(-1)
            m = (s[0] > conf).nonzero().squeeze(1)[: a.max_det]
            return b[0][m], s[0][m], l[0][m]
    else:
        sys.path.insert(0, a.repo)
        os.chdir(a.repo)
        from models.experimental import attempt_load
        from utils.general import non_max_suppression
        try:
            from utils.augmentations import letterbox
        except ImportError:
            from utils.datasets import letterbox
        net = attempt_load(a.weights, map_location=dev).float().eval()
        gs = max(int(net.stride.max()), 32)
        prep = lambda im: letterbox(im, a.imgsz, auto=True, stride=gs)[0]  # scaled by the long side to a multiple of the stride, as rect in val/test

        def fwd(x):
            y = net(x)
            o = y[0]
            return o[0] if isinstance(o, (list, tuple)) else o  # ESOD: ((out, p_det), p_seg); TPH: (out, train_out)

        def post(y, conf):
            return non_max_suppression(y, conf, a.iou, multi_label=True, max_det=a.max_det)[0]

    paths = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    paths = paths[: a.limit] if a.limit else paths
    imgs = [np.ascontiguousarray(prep(cv2.imread(str(p)))[..., ::-1].transpose(2, 0, 1)) for p in paths]
    params = sum(p.numel() for p in net.parameters())
    if other_procs():
        raise SystemExit(f"other processes on the GPU {other_procs()}, not timed ({a.key})")
    torch.cuda.reset_peak_memory_stats()
    infer, pst, n_out, p25, n25, shapes = [], [], [], [], [], set()
    with torch.no_grad():
        for i in range(a.warmup + len(imgs)):
            im = imgs[i % len(imgs)]
            x = torch.from_numpy(im).to(dev).float().div(255)[None]
            sync(); t0 = time.perf_counter()
            y = fwd(x)
            sync(); t1 = time.perf_counter()
            d = post(y, a.conf)
            sync(); t2 = time.perf_counter()
            d25 = post(y, 0.25)
            sync(); t3 = time.perf_counter()
            if i >= a.warmup:
                infer.append((t1 - t0) * 1e3); pst.append((t2 - t1) * 1e3); p25.append((t3 - t2) * 1e3)
                n_out.append(len(d[0]) if isinstance(d, tuple) else len(d)); n25.append(len(d25[0]) if isinstance(d25, tuple) else len(d25))
                shapes.add(tuple(x.shape[2:]))
    if other_procs():
        raise SystemExit(f"another process appeared on the GPU during timing {other_procs()}, result discarded ({a.key})")
    mi, mp, m25 = float(np.mean(infer)), float(np.mean(pst)), float(np.mean(p25))
    r = {"kind": a.kind, "weights": a.weights, "imgsz": a.imgsz, "images": len(infer), "params_fused": params,
         "infer_ms": round(mi, 3), "post_ms": round(mp, 3), "total_ms": round(mi + mp, 3), "fps": round(1e3 / (mi + mp), 1),
         "infer_ms_p50": round(statistics.median(infer), 3), "post_ms_p50": round(statistics.median(pst), 3),
         "post_ms_p95": round(float(np.percentile(pst, 95)), 3), "mean_dets": round(float(np.mean(n_out)), 1), "max_dets": max(n_out),
         "post_ms_c25": round(m25, 3), "fps_c25": round(1e3 / (mi + m25), 1), "mean_dets_c25": round(float(np.mean(n25)), 1),
         "input_shapes": len(shapes), "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
         "torch": torch.__version__, "torchvision": torchvision.__version__, "device": torch.cuda.get_device_name(0),
         "conf": a.conf, "iou": a.iou, "max_det": a.max_det, "dtype": "float32", "batch": 1, "warmup": a.warmup}
    res = json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else {"models": {}}
    res["models"][a.key] = r
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(a.key, r, flush=True)


if __name__ == "__main__":
    main()
