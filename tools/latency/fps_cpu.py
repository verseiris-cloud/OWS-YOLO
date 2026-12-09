"""CPU timing with ONNX Runtime (CPUExecutionProvider) on a Core i9-13980HX, batch 1, FP32, input 640x640 (fixed shape)
(laptop paragraph of the latency section): the sparse window branch at r=0.25 against r=1, YOLO26s and dense P2.

- Export: Ultralytics export(format=onnx, imgsz=640, nms=None): nms=False exports the one-to-one head (end2end) and nms=None gives
  the raw one-to-many output; OWS-YOLO r1 sets head.r=1. The number of windows K=ceil(r x total windows) is constant for a fixed
  shape, so topk / gather / scatter are part of the graph.
- Check: maximum absolute difference between the ONNX output and the raw PyTorch output (same weights, FP32, CPU) on the first
  8 images; no timing if they disagree.
- Timing: first 500 images of VisDrone test-dev; 20 warm-up images per model; threads "all" (intra_op 0 = all cores by default)
  and 4; 3 rounds, models interleaved within a round; per image forward ms and NMS@0.25 ms (torchvision CPU); mean / p50 / p99
  per round, median of the 3 rounds.
Usage: python tools/latency/fps_cpu.py --out results/fps/fps_cpu.json [--limit 30 --rounds 1] [--threads 0,4]
"""

import argparse
import json
import os
import shutil
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torchvision  # noqa

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression

ROOT = Path(__file__).resolve().parents[2]  # repository root (tools/<group>/<script>.py)
RC = ROOT / "runs"
MODELS = {"W": (RC / "vis_y26s_dshp_nop5_w_coco_e100_b16_s0", None), "W_r1": (RC / "vis_y26s_dshp_nop5_w_coco_e100_b16_s0", 1.0),
          "YOLO26s": (RC / "vis_y26s_coco_e100_b16_s0", None), "P2dense": (RC / "vis_y26s_p2nop5_coco_e100_b16_s0", None)}
ODIR = ROOT / "results/fps/onnx"


def prep_model(name):
    run, r = MODELS[name]
    d = ODIR / name
    d.mkdir(parents=True, exist_ok=True)
    pt = d / "best.pt"
    if not pt.exists():
        shutil.copy2(run / "weights/best.pt", pt)
    m = YOLO(pt)
    head = m.model.model[-1]
    if getattr(head, "one2one_cv2", None) is not None:
        head.end2end = False
    if r is not None:
        head.r = r
    return m


def export(name):
    f = ODIR / name / "best.onnx"
    if not f.exists():
        prep_model(name).export(format="onnx", imgsz=640, nms=None, simplify=False, dynamic=False, verbose=False)
    return f


def torch_ref(name, x):
    m = prep_model(name).model.fuse(verbose=False).float().eval()
    with torch.inference_mode():
        y = m(torch.from_numpy(x))
    return (y[0] if isinstance(y, (list, tuple)) else y).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--threads", default="0,4")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    names, threads = a.models.split(","), [int(t) for t in a.threads.split(",")]
    paths = sorted(p for p in (ROOT / "datasets/VisDrone/images/test").iterdir() if p.suffix.lower() in {".jpg", ".png"})[: a.limit]
    lb = LetterBox((640, 640), auto=False, stride=32)
    imgs = [np.ascontiguousarray(lb(image=cv2.imread(str(p)))[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255 for p in paths]
    res = {"meta": {"cpu": os.environ.get("PROCESSOR_IDENTIFIER", ""), "logical_cores": os.cpu_count(), "ort": ort.__version__,
                    "torch": torch.__version__, "imgsz": [640, 640], "images": len(imgs), "rounds": a.rounds, "warmup": a.warmup,
                    "nms": {"conf": 0.25, "iou": 0.7, "max_det": 500}}, "check": {}, "models": {}}
    sess = {}
    for n in names:
        f = export(n)
        x = np.concatenate(imgs[:8])
        s = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
        yo = np.concatenate([s.run(None, {s.get_inputs()[0].name: x[i:i + 1]})[0] for i in range(len(x))])
        yt = np.concatenate([torch_ref(n, x[i:i + 1]) for i in range(len(x))])
        err = float(np.abs(yo - yt).max())
        res["check"][n] = {"onnx_shape": list(yo.shape), "max_abs_err_vs_torch": err, "max_abs_val": float(np.abs(yt).max())}
        print(f"check {n}: shape {yo.shape}, max error {err:.2e} (max output {np.abs(yt).max():.1f})", flush=True)
        if err > 1e-2 * max(1.0, float(np.abs(yt).max()) / 100):
            raise SystemExit(f"ONNX output of {n} differs from PyTorch, not timed")
    per = {}
    for t in threads:
        so = ort.SessionOptions()
        so.intra_op_num_threads = t
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        torch.set_num_threads(t if t else os.cpu_count())
        for n in names:
            sess[(n, t)] = ort.InferenceSession(str(ODIR / n / "best.onnx"), so, providers=["CPUExecutionProvider"])
        for k in range(a.rounds):
            for n in names:
                s = sess[(n, t)]
                inp = s.get_inputs()[0].name
                rows = []
                for i in range(a.warmup + len(imgs)):
                    x = imgs[i % len(imgs)]
                    t0 = time.perf_counter()
                    y = s.run(None, {inp: x})[0]
                    t1 = time.perf_counter()
                    non_max_suppression(torch.from_numpy(y), 0.25, 0.7, multi_label=True, max_det=500)
                    t2 = time.perf_counter()
                    if i >= a.warmup:
                        rows.append(((t1 - t0) * 1e3, (t2 - t1) * 1e3))
                per.setdefault((n, t), []).append(rows)
                f = [r[0] for r in rows]
                print(f"threads {t or 'all'} round {k + 1} {n}: forward {np.mean(f):.1f} ms (p50 {np.percentile(f, 50):.1f}, p99 {np.percentile(f, 99):.1f})", flush=True)
    for (n, t), rounds in per.items():
        rs = []
        for rows in rounds:
            f, p = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
            rs.append({seg: {"mean": float(v.mean()), "p50": float(np.percentile(v, 50)), "p99": float(np.percentile(v, 99))}
                       for seg, v in (("forward", f), ("nms_c0.25", p), ("total", f + p))})
        med = {seg: {s: round(statistics.median(r[seg][s] for r in rs), 2) for s in ("mean", "p50", "p99")} for seg in rs[0]}
        res["models"][f"{n}|threads={t or 'all'}"] = {"median_of_rounds": med, "fps": round(1e3 / med["total"]["mean"], 1),
                                                      "round_jitter_ms_total": round(max(r["total"]["mean"] for r in rs) - min(r["total"]["mean"] for r in rs), 2)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in res["models"].items():
        m = v["median_of_rounds"]
        print(f"{k}: forward {m['forward']['mean']} ms (p99 {m['forward']['p99']}), total {m['total']['mean']} ms, {v['fps']} FPS, jitter {v['round_jitter_ms_total']} ms")


if __name__ == "__main__":
    main()
