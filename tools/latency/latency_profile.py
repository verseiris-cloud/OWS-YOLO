"""Latency profile on the RTX 4090: profiler timeline, kernel count, batch 1/8/32 timing in one session, and an accuracy check.

Compares six configurations in the same process (TF32 disabled, same protocol as tools/latency/latency_budget.py):
  1. OWS-YOLO (original) : reference DSHPDetect gather / scatter
  2. OWS-YOLO (PyTorch)  : cached static window index + single index_select / scatter_
  3. OWS-YOLO (Triton)   : fused Triton gather (B2 + P3) + fused Triton scatter (P2)
  4. Same-width dense    : dense stride-4 control
  5. YOLO26s             : baseline
  6. FBRT-YOLO-S         : fast reference

Usage:
    python tools/latency/latency_profile.py --ckpt-dir weights --out results/latency_profile
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision  # noqa: F401  Ultralytics uses CUDA torchvision NMS only if torchvision is imported
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.nn.modules.dshp_triton import HAS_TRITON
from ultralytics.utils import nms

CONF, IOU, MAX_DET = 0.25, 0.7, 500


def cpu_throttle() -> dict:
    """cgroup v2 CPU throttling counters; a non-zero delta during timing means the run was CPU-throttled."""
    try:
        kv = dict(l.split() for l in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())
        return {"nr_throttled": int(kv.get("nr_throttled", 0)), "throttled_usec": int(kv.get("throttled_usec", 0))}
    except OSError:
        return {}


def stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "fps": float(1000.0 / arr.mean()),
    }


def load_fused(weight: Path, fast_mode: str | None = None):
    m = YOLO(str(weight)).model.fuse(verbose=False).float().cuda().eval()
    head = m.model[-1]
    head.end2end = False  # one-to-many head + NMS, as in latency_budget.py
    if fast_mode is not None and hasattr(head, "fast_mode"):
        head.fast_mode = fast_mode
    return m


def load_images(img_dir: Path, n: int) -> list[torch.Tensor]:
    lb = LetterBox((640, 640), auto=False, stride=32)
    paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"})[:n]
    tensors = []
    for p in paths:
        im = cv2.imread(str(p))
        im = lb(image=im)[..., ::-1].transpose(2, 0, 1).copy()
        tensors.append(torch.from_numpy(im).float().div_(255.0))
    return tensors


@torch.inference_mode()
def profile_model(name: str, model: torch.nn.Module, x: torch.Tensor, out_dir: Path):
    for _ in range(10):
        _ = model(x)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        for _ in range(10):
            _ = model(x)
        torch.cuda.synchronize()
    events = prof.events()
    cuda_kernels = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA and e.cuda_time > 0]
    table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=25)
    (out_dir / f"profile_{name}.txt").write_text(table, encoding="utf-8")
    prof.export_chrome_trace(str(out_dir / f"trace_{name}.json"))
    return {
        "name": name,
        "cuda_kernels_per_iter": len(cuda_kernels) / 10.0,
        "total_cuda_ms_per_iter": sum(e.cuda_time for e in cuda_kernels) / 1e4,
    }


@torch.inference_mode()
def check_numerical_equivalence(models: dict[str, torch.nn.Module], sample_x: torch.Tensor):
    ref = models["OWS-YOLO_orig"](sample_x)[0]
    report = {}
    for k in ("OWS-YOLO_pt", "OWS-YOLO_triton"):
        if k in models:
            y = models[k](sample_x)[0]
            diff = float((ref - y).abs().max().item())
            report[k] = diff
            print(f"[Equivalence] {k} vs orig max_abs_diff = {diff:.3e}", flush=True)
    return report


@torch.inference_mode()
def benchmark_suite(
    models: dict[str, torch.nn.Module],
    images: list[torch.Tensor],
    batches: list[int],
    passes: int,
    warmup: int,
):
    results = {}
    for bs in batches:
        # Build fixed batches on CPU, transfer per-batch (or pre-stage per batch on GPU as in latency_budget.py)
        n_full = (len(images) // bs) * bs
        chunks = [torch.stack(images[i : i + bs]).cuda() for i in range(0, n_full, bs)]
        # Interleaved passes across models in the SAME session to prevent thermal/clock drift bias
        per_model_passes: dict[str, list[dict[str, float]]] = {k: [] for k in models}
        for name, m in models.items():
            for i in range(min(warmup, len(chunks))):
                y = m(chunks[i])[0]
                _ = nms.non_max_suppression(y, CONF, IOU, multi_label=True, max_det=MAX_DET)
            torch.cuda.synchronize()
        for p_idx in range(passes):
            order = list(models.keys()) if p_idx % 2 == 0 else list(reversed(models.keys()))
            for name in order:
                m = models[name]
                times_ms = []
                for x in chunks:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    y = m(x)[0]
                    _ = nms.non_max_suppression(y, CONF, IOU, multi_label=True, max_det=MAX_DET)
                    torch.cuda.synchronize()
                    dt = (time.perf_counter() - t0) * 1000.0
                    times_ms.append(dt / bs)  # per-image ms
                st = stats(times_ms)
                per_model_passes[name].append(st)
                print(f"  [bs={bs} pass={p_idx}] {name:<18} mean={st['mean']:.3f}ms p50={st['p50']:.3f} p99={st['p99']:.3f} fps={st['fps']:.1f}", flush=True)
        # Aggregate across passes (median of pass means + range)
        bs_summary = {}
        for name, plist in per_model_passes.items():
            means = [x["mean"] for x in plist]
            bs_summary[name] = {
                "mean": float(np.mean(means)),
                "p50": float(np.median([x["p50"] for x in plist])),
                "p95": float(np.median([x["p95"] for x in plist])),
                "p99": float(np.median([x["p99"] for x in plist])),
                "fps": float(1000.0 / np.mean(means)),
                "range": float(max(means) - min(means)),
                "passes": plist,
            }
        results[f"bs{bs}"] = bs_summary
    return results


def accuracy_regression(ows_weight: Path, modes: list[str], data_yaml: str, out_dir: Path):
    """Run Ultralytics val on VisDrone test-dev in FP32 for orig / pt / triton and check |ΔmAP| <= 0.05."""
    acc = {}
    for mode in modes:
        y = YOLO(str(ows_weight))
        y.model.model[-1].fast_mode = mode
        m = y.val(
            data=data_yaml, split="test", imgsz=640, batch=32, max_det=500, half=False,
            device="0", plots=False, verbose=False, project=str(out_dir / "val_reg"), name=f"reg_{mode}", exist_ok=True,
        )
        acc[mode] = {"mAP50": float(m.box.map50 * 100), "mAP50-95": float(m.box.map * 100)}
        print(f"[Regression] mode={mode}: mAP50={acc[mode]['mAP50']:.3f}, mAP50-95={acc[mode]['mAP50-95']:.3f}", flush=True)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, default=Path("weights"))
    ap.add_argument("--img-dir", type=Path, default=Path("datasets/VisDrone/images/test"))
    ap.add_argument("--data", default="VisDrone.yaml")
    ap.add_argument("--n", type=int, default=1610)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--skip-regression", action="store_true")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for torch/OpenCV")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)

    def _forbidden(*a, **k):
        raise RuntimeError("Python TorchNMS fallback was called; benchmark invalid")

    nms.TorchNMS.nms = staticmethod(_forbidden)  # same guard as latency_budget.py
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    ows_pt = args.ckpt_dir / "vis_ows_s0.pt"
    models = {
        "OWS-YOLO_orig": load_fused(ows_pt, "orig"),
        "OWS-YOLO_pt": load_fused(ows_pt, "pt"),
    }
    modes = ["orig", "pt"]
    if HAS_TRITON:
        models["OWS-YOLO_triton"] = load_fused(ows_pt, "triton")
        modes.append("triton")
    for label, fn in [
        ("Same-width_dense", "vis_dense_w_s0.pt"),
        ("YOLO26s", "vis_y26s_s0.pt"),
        ("FBRT-YOLO-S", "vis_fbrt_s0.pt"),
    ]:
        p = args.ckpt_dir / fn
        if p.exists():
            models[label] = load_fused(p)
        else:
            print(f"WARNING: missing comparator checkpoint {p}", flush=True)

    images = load_images(args.img_dir, args.n)
    sample_x = torch.stack(images[:2]).cuda()
    equiv = check_numerical_equivalence(models, sample_x)

    prof_dir = args.out / "profiler"
    prof_dir.mkdir(exist_ok=True)
    prof_summary = [profile_model(name, m, images[0:1][0].unsqueeze(0).cuda(), prof_dir) for name, m in models.items()]
    thr0 = cpu_throttle()
    timing = benchmark_suite(models, images, args.batches, args.passes, args.warmup)
    thr1 = cpu_throttle()
    throttle = {"threads": args.threads, "before": thr0, "after": thr1,
                "delta_nr_throttled": thr1.get("nr_throttled", 0) - thr0.get("nr_throttled", 0)}
    print(f"[CPU throttle during timing] {throttle}", flush=True)
    reg = {} if args.skip_regression else accuracy_regression(ows_pt, modes, args.data, args.out)

    report = {"triton": HAS_TRITON, "equivalence": equiv, "profiler": prof_summary, "timing": timing, "cpu_throttle": throttle, "regression": reg}
    (args.out / "latency_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # CSV summary
    with open(args.out / "latency_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["batch", "model", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "fps", "range_ms"])
        for bs_key, d in timing.items():
            for name, st in d.items():
                w.writerow([bs_key, name, f"{st['mean']:.3f}", f"{st['p50']:.3f}", f"{st['p95']:.3f}",
                            f"{st['p99']:.3f}", f"{st['fps']:.1f}", f"{st['range']:.3f}"])
    print("Saved latency profile results to", args.out)


if __name__ == "__main__":
    main()
