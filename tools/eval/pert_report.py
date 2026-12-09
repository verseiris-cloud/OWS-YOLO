"""Summary of the annotation perturbation experiment: reads <root>/<condition>/<model>/<model>/metrics.json (labels from tools/transfer/make_pert.py, scored with tools/eval/tiny_metrics_report.py).
Conditions: clean, d{delta}_t{k} (delta = 0.5 / 1 / 2 pixels, k = 0-2 random draws).
For each method (mean of three seeds) and each metric (AP^tiny = COCO tiny-bin AP; NA-AP^tiny = NA-AP tiny bin with delta_NA = 1; plus mAP50-95 and overall NA-AP):
- value on the clean ground truth, value at each delta (mean of 3 draws), absolute and relative drop;
- ranking of methods: Kendall tau between the ranking of each draw at each delta and the clean ranking (27 models reduced to 9 methods by the three-seed mean), averaged over the 3 draws.
Usage: python tools/eval/pert_report.py <root> [--out results/pert/report.md]
"""
import argparse
import json
import statistics as st
from itertools import combinations
from pathlib import Path

METRICS = {"AP^tiny": ("std", "tiny"), "NA-AP^tiny": ("na1.0", "tiny"), "mAP50-95": ("std", "all"), "NA-AP": ("na1.0", "all")}
NICE = {"vis_y26s_dshp_nop5_w_coco_e100_b16": "OWS-YOLO", "vis_y26s_coco_e100_b16": "YOLO26s", "vis_v8s_coco_e100_b16": "YOLOv8s",
        "vis_y11s_coco_e100_b16": "YOLO11s", "vis_y12s_coco_e100_b16": "YOLO12s", "vis_v10s_coco_e100_b16": "YOLOv10s",
        "vis_rtdetr_l_nq500_adamw_e100_b16": "RT-DETR-l", "vis_tph_xs_coco_e100_b4": "TPH-YOLOv5", "vis_esod_yolov5m_r8_coco_e100_b8_i1024": "ESOD"}


def tau(a, b):
    ks = list(a)
    s = sum((a[i] - a[j]) * (b[i] - b[j]) > 0 for i, j in combinations(ks, 2)) - sum((a[i] - a[j]) * (b[i] - b[j]) < 0 for i, j in combinations(ks, 2))
    return s / (len(ks) * (len(ks) - 1) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    val = {}  # condition -> method -> metric -> [seed values]
    for f in a.root.glob("*/*/*/metrics.json"):
        cond, model = f.parts[-4], f.parts[-2]
        r = json.loads(f.read_text(encoding="utf-8"))["metrics"]
        for m, (k1, k2) in METRICS.items():
            val.setdefault(cond, {}).setdefault(model[:-3], {}).setdefault(m, []).append(r[k1][k2]["AP"])  # already in percent in metrics.json
    mean = {c: {b: {m: st.mean(v) for m, v in d.items()} for b, d in ms.items()} for c, ms in val.items()}
    methods = sorted(mean["clean"], key=lambda b: -mean["clean"][b]["NA-AP^tiny"])
    deltas = sorted({c.split("_")[0][1:] for c in mean if c != "clean"}, key=float)
    L = [f"# Annotation perturbation (VisDrone test-dev, every ground-truth coordinate + U(-δ, δ) pixels, 3 draws per δ; method = mean of three seeds, percent)", ""]
    n_seeds = {b: len(val["clean"][b]["AP^tiny"]) for b in methods}
    L.append(f"seeds: {n_seeds}; conditions: {sorted(mean)}")
    for m in METRICS:
        L += ["", f"## {m}", "", "| method | clean | " + " | ".join(f"δ={d} (drop)" for d in deltas) + " |", "|---|---|" + "---|" * len(deltas)]
        for b in methods:
            c0 = mean["clean"][b][m]
            cells = []
            for d in deltas:
                v = st.mean(mean[c][b][m] for c in mean if c.startswith(f"d{d}_"))
                cells.append(f"{v:.2f} (−{c0 - v:.2f}, −{(c0 - v) / c0 * 100:.0f}%)")
            L.append(f"| {NICE.get(b, b)} | {c0:.2f} | " + " | ".join(cells) + " |")
        drops = []
        for d in deltas:
            ds = [mean["clean"][b][m] - st.mean(mean[c][b][m] for c in mean if c.startswith(f"d{d}_")) for b in methods]
            ts = [tau({b: mean["clean"][b][m] for b in methods}, {b: mean[c][b][m] for b in methods}) for c in mean if c.startswith(f"d{d}_")]
            drops.append(f"δ={d}: mean drop {st.mean(ds):.2f} points (relative {st.mean(ds[i] / mean['clean'][b][m] for i, b in enumerate(methods)) * 100:.0f}%), ranking τ = {st.mean(ts):.3f}")
        L += ["", "; ".join(drops)]
    txt = "\n".join(L)
    print(txt)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
