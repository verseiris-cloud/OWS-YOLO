"""Laptop GPU timing (RTX 4060 Laptop GPU), batch 1, full VisDrone test-dev, 1,610 images (laptop paragraph of the latency section).

Protocol after BUTR / DenseScout / ReDHF:
- 50 warm-up images per model before starting; each round splits the 1,610 images into 10 segments, and within a segment the
  4 models take turns (5 more warm-up images each before the segment); 3 rounds. Interleaving within segments keeps temperature
  drift of the laptop GPU out of the model comparison.
- Per image, forward and post-processing (NMS) ms are recorded (cuda synchronize before and after), image reading and
  preprocessing excluded; letterbox as in fps_pt.py. Post-processing at two conf values: 0.001 (accuracy-evaluation protocol)
  and 0.25 (deployment protocol); inference not repeated.
- mean / p50 / p99 per round, then the median of the 3 rounds; "round jitter" is the range of the 3 round means. Peak memory is
  torch.cuda.max_memory_allocated.
- --breakdown runs one extra round (not counted in the latencies above): the parts of the DSHP head are wrapped with
  synchronised timers, split into backbone + neck + P3-P5 heads (rest), occupancy head, gather, window-branch C3k2, P2 prediction
  head, scatter, plus NMS. The timers add synchronisation overhead, so only the shares are meaningful.
Models: OWS-YOLO (r=0.25), OWS-YOLO with r=1 at inference (same weights, only the budget changed), YOLO26s, dense P2 (p2nop5,
OWS-YOLO without P5 and with a dense stride-4 head); one-to-many head + NMS.

Usage: python tools/latency/fps_local.py --dtype fp32 --out results/fps/fps_local_fp32.json [--breakdown] [--limit 50]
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
import torchvision  # noqa: imported first so that nms.py uses the torchvision NMS

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression

ROOT = Path(__file__).resolve().parents[2]  # repository root (tools/<group>/<script>.py)
RC = ROOT / "runs"
MODELS = {  # name -> (run directory, r at inference; None = unchanged)
    "W": (RC / "vis_y26s_dshp_nop5_w_coco_e100_b16_s0", None),
    "W_r1": (RC / "vis_y26s_dshp_nop5_w_coco_e100_b16_s0", 1.0),
    "YOLO26s": (RC / "vis_y26s_coco_e100_b16_s0", None),
    "P2dense": (RC / "vis_y26s_p2nop5_coco_e100_b16_s0", None),
}
MAX_DET, IOU = 500, 0.7


def gpu_state():
    q = "temperature.gpu,clocks.sm,power.draw,memory.used"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return dict(zip(q.split(","), [x.strip() for x in out.strip().split(",")]))


def load(name, dev, half):
    run, r = MODELS[name]
    net = YOLO(run / "weights" / "best.pt").model
    head = net.model[-1]
    if getattr(head, "one2one_cv2", None) is not None:
        head.end2end = False  # one-to-many head + NMS, same protocol as the accuracy evaluation
    head.max_det = MAX_DET
    if r is not None:
        head.r = r
    net = net.fuse(verbose=False).to(dev).eval()
    return net.half() if half else net.float()


def run_once(net, imgs, dev, half, warmup, timers=None):
    """Return per image (forward ms, NMS@0.001 ms, NMS@0.25 ms)."""
    rows = []
    with torch.inference_mode():
        for i in range(warmup + len(imgs)):
            x = torch.from_numpy(imgs[i % len(imgs)]).to(dev)[None]
            x = (x.half() if half else x.float()).div(255)
            if timers is not None:
                timers.clear()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            y = net(x)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            y = y[0] if isinstance(y, (list, tuple)) else y
            non_max_suppression(y, 0.001, IOU, multi_label=True, max_det=MAX_DET)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            non_max_suppression(y, 0.25, IOU, multi_label=True, max_det=MAX_DET)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            if i >= warmup:
                rows.append(((t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, dict(timers) if timers is not None else None))
    return rows


def stats(v):
    return {"mean": round(float(np.mean(v)), 3), "p50": round(float(np.percentile(v, 50)), 3), "p99": round(float(np.percentile(v, 99)), 3)}


def instrument(net):
    """Wrap the parts of the DSHP head with synchronised timers; returns timers (cleared per image)."""
    head, timers = net.model[-1], {}

    def wrap(obj, attr, key):
        f = getattr(obj, attr)

        def g(*a, **k):
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = f(*a, **k)
            torch.cuda.synchronize()
            timers[key] = timers.get(key, 0.0) + (time.perf_counter() - t) * 1e3
            return out

        setattr(obj, attr, g)

    for mod, key in ((head.dens, "density"), (head.cv, "branch_c3k2"), (head.cv2[0], "p2_heads"), (head.cv3[0], "p2_heads")):
        wrap(mod, "forward", key)
    wrap(head, "_gather_windows", "gather")
    wrap(head, "_scatter_windows", "scatter")
    return timers


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--chunks", type=int, default=10, help="segments per round, models take turns within a segment (offsets throttling drift)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images, for checking the script")
    ap.add_argument("--breakdown", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev, half = torch.device("cuda:0"), a.dtype == "fp16"
    paths = sorted(p for p in (ROOT / "datasets/VisDrone/images/test").iterdir() if p.suffix.lower() in {".jpg", ".png"})
    paths = paths[: a.limit] if a.limit else paths
    lb = LetterBox((640, 640), auto=True, stride=32)
    imgs = [np.ascontiguousarray(lb(image=cv2.imread(str(p)))[..., ::-1].transpose(2, 0, 1)) for p in paths]
    names = a.models.split(",")
    res = {"meta": {"device": torch.cuda.get_device_name(0), "dtype": a.dtype, "batch": 1, "imgsz": 640, "images": len(imgs),
                    "warmup": a.warmup, "rounds": a.rounds, "conf": [0.001, 0.25], "iou": IOU, "max_det": MAX_DET,
                    "torch": torch.__version__, "gpu_start": gpu_state()}, "models": {}}
    nets = {n: load(n, dev, half) for n in names}
    per = {n: [] for n in names}
    peak = {}
    # each round splits the images into a.chunks segments and the 4 models take turns within each segment (5 warm-up images each before a segment), spreading the drift over all models
    bounds = np.linspace(0, len(imgs), a.chunks + 1).astype(int)
    for n in names:
        run_once(nets[n], imgs[: a.warmup], dev, half, 0)  # one warm-up per model before starting
    for k in range(a.rounds):
        rows_k = {n: [] for n in names}
        for c in range(a.chunks):
            part = imgs[bounds[c]:bounds[c + 1]]
            for n in names:
                torch.cuda.reset_peak_memory_stats()
                torch.manual_seed(0)
                rows_k[n] += run_once(nets[n], part, dev, half, 5)
                peak[n] = max(peak.get(n, 0), torch.cuda.max_memory_allocated())
        for n in names:
            rows = rows_k[n]
            per[n].append(rows)
            tot = [r[0] + r[2] for r in rows]
            print(f"round {k + 1} {n}: forward {np.mean([r[0] for r in rows]):.2f} ms, forward+NMS@0.25 {np.mean(tot):.2f} ms", flush=True)
        print(f"round {k + 1} finished, GPU {gpu_state()}", flush=True)
    for n in names:
        rounds = []
        for rows in per[n]:
            f, p1, p25 = (np.array([r[i] for r in rows]) for i in range(3))
            rounds.append({"forward": stats(f), "nms_c0.001": stats(p1), "nms_c0.25": stats(p25),
                           "total_c0.25": stats(f + p25), "total_c0.001": stats(f + p1)})
        med = {seg: {s: round(statistics.median(r[seg][s] for r in rounds), 3) for s in ("mean", "p50", "p99")} for seg in rounds[0]}
        jit = round(max(r["total_c0.25"]["mean"] for r in rounds) - min(r["total_c0.25"]["mean"] for r in rounds), 3)
        res["models"][n] = {"median_of_rounds": med, "rounds": rounds, "round_jitter_ms_total_c0.25": jit,
                            "fps_c0.25": round(1e3 / med["total_c0.25"]["mean"], 1), "peak_alloc_mib": round(peak[n] / 2**20, 1),
                            "params": sum(p.numel() for p in nets[n].parameters())}
    if a.breakdown:
        bd = {}
        for n in names:
            if not hasattr(nets[n].model[-1], "dens"):
                continue
            net = load(n, dev, half)
            timers = instrument(net)
            rows = run_once(net, imgs, dev, half, a.warmup, timers)
            seg = {k: round(float(np.mean([r[3].get(k, 0.0) for r in rows])), 3) for k in ("density", "gather", "branch_c3k2", "p2_heads", "scatter")}
            fwd = float(np.mean([r[0] for r in rows]))
            seg["rest_backbone_neck_p3p5"] = round(fwd - sum(seg.values()), 3)
            seg["forward_instrumented"] = round(fwd, 3)
            seg["nms_c0.25"] = round(float(np.mean([r[2] for r in rows])), 3)
            seg["nms_c0.001"] = round(float(np.mean([r[1] for r in rows])), 3)
            bd[n] = seg
            print("breakdown", n, seg, flush=True)
        res["breakdown_ms"] = bd
    res["meta"]["gpu_end"] = gpu_state()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for n, r in res["models"].items():
        m = r["median_of_rounds"]
        print(f"{n}: forward {m['forward']['mean']} ms (p50 {m['forward']['p50']} p99 {m['forward']['p99']}), "
              f"total {m['total_c0.25']['mean']} ms (p99 {m['total_c0.25']['p99']}), {r['fps_c0.25']} FPS, peak {r['peak_alloc_mib']} MiB, jitter {r['round_jitter_ms_total_c0.25']} ms")


if __name__ == "__main__":
    main()
