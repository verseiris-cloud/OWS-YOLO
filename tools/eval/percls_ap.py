"""VisDrone test-dev per-class AP: reads <pred-root>/<model>/predictions.json, with the same GT as the main table (coco_eval.build_gt),
faster-coco-eval, maxDets 500; AP (IoU 0.5:0.95) and AP50 per class written to <out>.json; per method, mean +- std over three seeds written to <out>.md.
Usage: python percls_ap.py --data <VisDrone root> --pred-root <directory> --out percls
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from faster_coco_eval import COCO, COCOeval_faster

sys.path.insert(0, str(Path(__file__).parent))
from coco_eval import build_gt  # noqa: E402

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def one(data, pred):
    gt_dict, name2id = build_gt(data, "test")
    gt_dict["categories"] = [{"id": i + 1, "name": n} for i, n in enumerate(NAMES)]
    gt = COCO(gt_dict)
    dets = json.loads(pred.read_text())
    for d in dets:
        d["image_id"] = name2id[d.get("file_name") or f"{d['image_id']}.jpg"]
    ev = COCOeval_faster(gt, gt.loadRes(dets), iouType="bbox", print_function=lambda *a, **k: None)
    ev.params.maxDets = [1, 100, 500]
    ev.evaluate()
    ev.accumulate()
    p = ev.eval["precision"][:, :, :, 0, -1]  # (IoU, recall, class), area all, maxDets 500
    out = {}
    for k, n in enumerate(NAMES):
        x, x50 = p[:, :, k], p[0, :, k]
        out[n] = {"AP": float(x[x > -1].mean() * 100), "AP50": float(x50[x50 > -1].mean() * 100)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--pred-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = {}
    for d in sorted(x for x in a.pred_root.iterdir() if (x / "predictions.json").exists()):
        res[d.name] = one(a.data, d / "predictions.json")
        print(d.name, {n: round(v["AP"], 2) for n, v in res[d.name].items()}, flush=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    g = {}
    for n, v in res.items():
        g.setdefault(n[:-3], []).append(v)
    L = ["| method | seeds | " + " | ".join(NAMES) + " | mean |", "|---|---|" + "---|" * (len(NAMES) + 1)]
    for b, vs in sorted(g.items()):
        cells = [f"{st.mean(v[c]['AP'] for v in vs):.2f}±{st.stdev(v[c]['AP'] for v in vs) if len(vs) > 1 else 0:.2f}" for c in NAMES]
        L.append(f"| {b} | {len(vs)} | " + " | ".join(cells) + f" | {st.mean(st.mean(v[c]['AP'] for c in NAMES) for v in vs):.2f} |")
    a.out.with_suffix(".md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
