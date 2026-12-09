"""Common GFLOPs protocol: same thop version, same session, actual input size, fused models; every model of the paper measured in one session.

Two protocols are recorded for every model (OWS-YOLO / same-width dense branch: thop 20.60 / 28.03, ul_info 19.62 / 27.05):
  thop      : thop.profile measured at the actual input (640 or 800), 2 x MACs (protocol of the paper)
  ul_info   : Ultralytics get_flops() (FLOPs at a small input scaled by area, i.e. the value printed by model.info())
Also an r sweep of OWS-YOLO (step 0.05, three datasets) checks that GFLOPs are exactly linear in r (the premise for converting mean r into GFLOPs).

Usage: python tools/latency/gflops_params.py --out results/gflops_thop.json [--ckpt-dir weights]
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import traceback
from pathlib import Path

import numpy as np
import thop
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel, RTDETRDetectionModel
from ultralytics.utils.torch_utils import get_flops

torch.set_num_threads(8)

DS = {"visdrone": (10, 640), "aitod": (8, 800), "tt100k": (45, 640)}
BASE = ["yolov8s.yaml", "yolov10s.yaml", "yolo11s.yaml", "yolo12s.yaml", "yolo26s.yaml", "rtdetr-l.yaml", "yolov8s-fbrt.yaml",
        "yolo26s-p2-nop5.yaml", "yolo26s-dshp-nop5.yaml", "yolo26s-dshp-nop5-w.yaml", "yolo26s-dshp-nop5-w-dense.yaml"]
CFGS = {
    "visdrone": BASE + [
        "yolov8s-dshp.yaml", "yolo11s-dshp.yaml", "yolo26s-dshp.yaml", "yolo26s-p2.yaml",
        "yolo26s-dshp-nop5-dense-200.yaml", "yolo26s-dshp-nop5-dense-206.yaml", "yolo26s-dshp-nop5-dense-212.yaml",
        "yolo26s-dshp-nop5-w-ws4.yaml", "yolo26s-dshp-nop5-w-ws16.yaml",
        "yolo26s-dshp-nop5-w-h2.yaml", "yolo26s-dshp-nop5-w-occ16.yaml", "yolo26s-dshp-nop5-w-rand.yaml",
        "yolo26s-dshp-nop5-w-p5sem.yaml", "yolo26s-dshp-nop5-w-iou.yaml"],
    "aitod": BASE + ["yolo26s-dshp-nop5-w-p5sem.yaml"],
    "tt100k": BASE,
}
CKPTS = ["vis_ows_s0", "vis_dense_w_s0", "vis_y26s_s0", "vis_fbrt_s0", "vis_ws4_s0", "vis_ws16_s0", "aitod_ows_s0", "tt100k_ows_s0"]
CKPT_SZ = {"vis": 640, "aitod": 800, "tt100k": 640}


def thop_g(m, sz):
    macs, p = thop.profile(copy.deepcopy(m), inputs=(torch.zeros(1, 3, sz, sz),), verbose=False)
    return round(macs * 2 / 1e9, 3), round(p / 1e6, 3)


def ul_g(m, sz):
    try:
        return round(float(get_flops(copy.deepcopy(m), sz)), 3)
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def build(cfg, nc):
    M = RTDETRDetectionModel if "rtdetr" in cfg else DetectionModel
    return M(cfg, ch=3, nc=nc, verbose=False).eval().fuse(verbose=False)


def head_r(m):
    h = m.model[-1]
    return getattr(h, "r", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, default=Path("weights"))
    a = ap.parse_args()
    rep = {"env": {"torch": torch.__version__, "thop": getattr(thop, "__version__", "?"), "ultralytics": ultralytics.__version__,
                   "python": platform.python_version()}, "models": {}, "r_sweep": {}, "ckpt": {}, "errors": []}
    for ds, (nc, sz) in DS.items():
        rep["models"][ds] = {}
        for cfg in CFGS[ds]:
            try:
                m = build(cfg, nc)
                g, p = thop_g(m, sz)
                rep["models"][ds][cfg] = {"imgsz": sz, "nc": nc, "thop_gflops": g, "params_m": p, "ul_info_gflops": ul_g(m, sz),
                                          "r": head_r(m)}
                print(ds, cfg, rep["models"][ds][cfg], flush=True)
            except Exception:  # noqa: BLE001
                rep["errors"].append({"ds": ds, "cfg": cfg, "tb": traceback.format_exc()[-800:]})
                print("ERR", ds, cfg, flush=True)
        # r sweep (OWS-YOLO), linearity check
        m = build("yolo26s-dshp-nop5-w.yaml", nc)
        rs = [round(x, 2) for x in np.arange(0.05, 1.0001, 0.05)] + [0.137]
        sw = {}
        for r in sorted(set(rs)):
            m.model[-1].r = r
            sw[f"{r:g}"] = {"thop_gflops": thop_g(m, sz)[0], "ul_info_gflops": ul_g(m, sz)}
        x = np.array([float(k) for k in sw]); y = np.array([v["thop_gflops"] for v in sw.values()])
        k, b = np.polyfit(x, y, 1)
        sw["_linear_fit"] = {"slope": round(float(k), 4), "intercept": round(float(b), 4),
                             "max_abs_resid": round(float(np.abs(y - (k * x + b)).max()), 4)}
        rep["r_sweep"][ds] = sw
        print(ds, "r_sweep fit", sw["_linear_fit"], flush=True)
    for n in CKPTS:
        f = a.ckpt_dir / f"{n}.pt"
        if not f.exists():
            rep["ckpt"][n] = "missing"; continue
        try:
            m = YOLO(str(f)).model.float().eval().fuse(verbose=False)
            sz = CKPT_SZ[n.split("_")[0]]
            g, p = thop_g(m, sz)
            rep["ckpt"][n] = {"imgsz": sz, "nc": int(getattr(m, "nc", -1)), "thop_gflops": g, "params_m": p, "ul_info_gflops": ul_g(m, sz),
                              "r": head_r(m)}
            print("ckpt", n, rep["ckpt"][n], flush=True)
        except Exception:  # noqa: BLE001
            rep["errors"].append({"ckpt": n, "tb": traceback.format_exc()[-800:]})
            print("ERR ckpt", n, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=str))
    print("SAVED", a.out, "errors", len(rep["errors"]))


if __name__ == "__main__":
    main()
