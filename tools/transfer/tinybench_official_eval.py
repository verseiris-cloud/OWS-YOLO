"""official TinyBenchmark evaluation: compute the official TinyPerson AP metrics with the official TinyBenchmark evaluation code (ucas-vg/PointTinyBenchmark, TinyBenchmark branch, commit bf6b83a,
tiny_benchmark/maskrcnn_benchmark/data/datasets/evaluation/coco/cocoeval.py).
Official protocol (evaluate_ap of evaluate_tiny.py): EVAL_STRANDARD='tiny', ignore_uncertain=True, use_iod_for_ignore=True, GT tiny_set_test_all.json.

Input is the output of xds_conv.py --target tinyperson (pedestrian+people -> person, merged NMS, top 500 per image; no local ignore-region filtering,
ignore regions are handled by the official code with IoD). image_id is mapped to the integer id of the official GT by file name, category_id is fixed to 1 (person).

Usage: python tinybench_official_eval.py --cocoeval <official cocoeval.py> --gt tiny_set_test_all.json --pred conv.json --out stats.json
"""
import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path

from pycocotools.coco import COCO

ap = argparse.ArgumentParser()
ap.add_argument("--cocoeval", type=Path, required=True)
ap.add_argument("--gt", type=Path, required=True)
ap.add_argument("--pred", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()

spec = importlib.util.spec_from_file_location("tb_cocoeval", a.cocoeval)
tb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tb)
# compatibility with newer numpy (the official code was written for numpy<1.24): type compatibility only, no computation changed: num of linspace cast to int, np.float -> float
import types
import numpy as _np
_shim = types.ModuleType("np_shim"); _shim.__dict__.update(_np.__dict__)
_shim.linspace = lambda a, b, num=50, **k: _np.linspace(a, b, int(num), **k)
_shim.float = float
tb.np = _shim

with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO(str(a.gt))
stem2id = {Path(im["file_name"]).stem: im["id"] for im in gt.dataset["images"]}
dets, miss = [], set()
for d in json.loads(a.pred.read_text()):
    stem = Path(d.get("file_name") or str(d["image_id"])).stem
    if stem not in stem2id:
        miss.add(stem)
        continue
    dets.append({"image_id": stem2id[stem], "category_id": 1, "bbox": d["bbox"], "score": d["score"]})

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    dt = gt.loadRes(dets)
    tb.Params.EVAL_STRANDARD = "tiny"
    ev = tb.COCOeval(gt, dt, "bbox", True, True)  # ignore_uncertain=True, use_iod_for_ignore=True (official evaluate_ap)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
lines = [ln for ln in buf.getvalue().splitlines() if "Average Precision" in ln or "Average Recall" in ln]
res = {"pred": str(a.pred), "n_dets": len(dets), "unmatched_images": len(miss), "n_gt_images": len(stem2id),
       "stats": [float(x) for x in ev.stats], "summary_lines": lines,
       "areaRngLbl": list(ev.params.areaRngLbl), "iouThrs_used": [float(x) for x in ev.params.iouThrs]}
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("n_dets", "unmatched_images")}), *lines[:12], sep="\n")
