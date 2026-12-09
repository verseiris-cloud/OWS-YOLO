"""FP32 sweep of the inference budget r of OWS-YOLO (for the accuracy-GFLOPs curve): same weights, only DSHPDetect.r changed,
VisDrone test-dev, protocol as in the main table (imgsz 640, max_det 500, conf 0.001, iou 0.7, FP32, one-to-many head + NMS), three seeds;
predictions stored in results/rsweep/pred/<run>_r<r>/predictions.json, then mAP50:95, NA-AP^tiny and DRR computed with tiny_metrics_report.py (same tool as the external-comparison table).
GFLOPs measured with thop on the fused model at 640x640 for each r, written to results/rsweep/gflops.json.
Usage: python tools/latency/rsweep_fp32.py [--seeds 0,1,2] [--rs 0.05,0.1,0.15,0.25,0.5,1]
"""
import argparse
import copy
import json
import shutil
from pathlib import Path

import torch

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]  # repository root (tools/<group>/<script>.py)
OUT = ROOT / "results/rsweep"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--rs", default="0.05,0.1,0.15,0.25,0.5,1")
    a = ap.parse_args()
    rs = [float(x) for x in a.rs.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    gf = {}
    import thop
    for r in rs:  # GFLOPs do not depend on the weights; measured with s0
        m = YOLO(ROOT / "runs/vis_y26s_dshp_nop5_w_coco_e100_b16_s0/weights/best.pt").model.fuse(verbose=False).float().eval()
        m.model[-1].r, m.model[-1].end2end = r, False
        gf[str(r)] = round(thop.profile(copy.deepcopy(m), inputs=[torch.zeros(1, 3, 640, 640)], verbose=False)[0] * 2 / 1e9, 2)
    (OUT / "gflops.json").write_text(json.dumps(gf, indent=1), encoding="utf-8")
    print("GFLOPs", gf, flush=True)
    for s in a.seeds.split(","):
        run = f"vis_y26s_dshp_nop5_w_coco_e100_b16_s{s}"
        for r in rs:
            name = f"{run}_r{r:g}"
            dst = OUT / "pred" / name / "predictions.json"
            if dst.exists():
                continue
            model = YOLO(ROOT / f"runs/{run}/weights/best.pt")
            head = model.model.model[-1]
            head.r = r
            model.val(data=str(ROOT / "results/err_analysis/vis_test_local.yaml"), split="test", imgsz=640, batch=16, max_det=500,
                      conf=0.001, iou=0.7, half=False, save_json=True, plots=False, verbose=False,
                      project=str(OUT / "stage"), name=name, exist_ok=True, device=0)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(OUT / "stage" / name / "predictions.json"), dst)
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
