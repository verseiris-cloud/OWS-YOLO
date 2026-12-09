"""Unified Post-Training Scorer & Hierarchical Bootstrap CI for equal-GFLOPs control, AI-TOD diagnostics, UAVDT study, copy-paste / distillation study, window-granularity study.

Exports FP32 predictions (batch=32, one-to-many head + NMS, as in the main tables) and scores EVERY comparator with
the exact same unified evaluator (`tiny_metrics.py` + `faster-coco-eval` + `na_matching.py`), reporting:
  - mAP50, mAP50:95, AP_vt, AP_t, AP_s, AP_m, AP_l (COCO AP_large >= 96^2 for copy-paste / distillation study!)
  - NA-AP, NA-AP^tiny (delta=1.0)
  - DS-AP_sparse, DS-AP_medium, DS-AP_dense, DRR
  - Real `thop` GFLOPs & Params
  - 3-seed mean ± std + paired image/seed hierarchical bootstrap 95% CI vs OWS-YOLO (equal-GFLOPs control/AI-TOD diagnostics/copy-paste / distillation study)

Usage:
    python tools/eval/score_and_bootstrap.py --dataset visdrone \
        --ref $PROJECT/ckpt/vis_ows_s{0,1,2}.pt \
        --runs $DATA/runs/detect/vis_eqdense_200_s{0,1,2}/weights/best.pt ... \
        --out $DATA/runs/equal_gflops_scored
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
import thop
import torch
from faster_coco_eval import COCO, COCOeval_faster
from ultralytics import YOLO

import os
ROOT = Path(__file__).resolve().parents[2]  # repository root (tools/<group>/<script>.py)
sys.path.insert(0, str(ROOT / "tools" / "eval"))
os.environ.setdefault("DATA", str(ROOT))  # $DATA in the paths below: data/output root, default = repository root
import tiny_metrics  # noqa: E402
from coco_eval import build_gt  # noqa: E402

DS_CFG = {
    "visdrone": dict(yaml="VisDrone.yaml", dir="$DATA/datasets/VisDrone", imgsz=640, max_det=500),
    "aitod": dict(yaml="$DATA/datasets/AI-TOD-v2.yaml", dir="$DATA/datasets/AI-TOD-v2", imgsz=800, max_det=1500),
}


def measure_flops(weight: Path, imgsz: int) -> tuple[float, float]:
    m = YOLO(str(weight)).model.eval().fuse(verbose=False)
    x = torch.zeros(1, 3, imgsz, imgsz, device=next(m.parameters()).device)
    macs, params = thop.profile(copy.deepcopy(m), inputs=(x,), verbose=False)
    return round(macs * 2 / 1e9, 3), round(params / 1e6, 3)


def export_if_needed(weight: Path, cfg: dict, pred_root: Path, tag: str) -> Path:
    pj = pred_root / tag / "predictions.json"
    if pj.exists():
        return pj
    m = YOLO(str(weight))
    m.val(
        data=os.path.expandvars(cfg["yaml"]), split="test", imgsz=cfg["imgsz"], batch=8, max_det=cfg["max_det"],
        half=False, save_json=True, device="0", plots=False, verbose=False,
        project=str(pred_root), name=tag, exist_ok=True,
    )
    return pj


def eval_coco_mls(gt_dict: dict, preds: list[dict], max_det: int) -> dict[str, float]:
    """Standard COCO small/medium/large AP (<32^2, 32^2..96^2, >=96^2) needed by copy-paste / distillation study (AP_l, AP_m)."""
    gt = COCO(json.loads(json.dumps(gt_dict)))
    dt = gt.loadRes(json.loads(json.dumps(preds)))
    ev = COCOeval_faster(gt, dt, iouType="bbox", print_function=lambda *a, **k: None)
    ev.params.maxDets = [1, 100, max_det]
    ev.params.areaRng = [[0, 1e10], [0, 32**2], [32**2, 96**2], [96**2, 1e10]]
    ev.params.areaRngLbl = ["all", "s_coco", "m_coco", "l_coco"]
    ev.evaluate()
    ev.accumulate()
    p = ev.eval["precision"][..., -1]
    mean = lambda x: float(x[x > -1].mean() * 100) if (x > -1).any() else float("nan")
    return {"AP_s_coco": mean(p[..., 1]), "AP_m_coco": mean(p[..., 2]), "AP_l_coco": mean(p[..., 3])}


def per_image_ap_proxy(gt_dict: dict, preds: list[dict], max_det: int) -> np.ndarray:
    """Fast per-image matched IoU score vector for paired hierarchical bootstrap (seed + image resampling)."""
    gt = COCO(json.loads(json.dumps(gt_dict)))
    dt = gt.loadRes(json.loads(json.dumps(preds)))
    ev = COCOeval_faster(gt, dt, iouType="bbox", print_function=lambda *a, **k: None, separate_eval=True)
    ev.params.maxDets = [1, 10, max_det]
    ev.params.areaRng = [[0, 1e10]]
    ev.params.areaRngLbl = ["all"]
    ev.evaluate()
    # keep only what the bootstrap reads (params + per-image match records); drop COCO gt/dt copies to bound memory
    import types
    lite = types.SimpleNamespace(_paramsEval=ev._paramsEval, _evalImgs_cpp=ev._evalImgs_cpp)
    del ev, gt, dt
    return lite


def hierarchical_bootstrap_ap(evs_a: list, evs_b: list, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    """Hierarchical bootstrap (resample 3 seeds with replacement + N images with replacement) using _C.COCOevalAccumulate."""
    import faster_coco_eval.faster_eval_api_cpp as _C

    rng = np.random.default_rng(seed)
    p = evs_a[0]._paramsEval
    n_img = len(p.imgIds)
    n_cat = len(p.catIds) if p.useCats else 1

    def ap_from_records(ev, img_idx: np.ndarray) -> float:
        recs = ev._evalImgs_cpp
        # Layout in faster-coco-eval (n_areas=1): cat_idx * n_img + img_id_pos
        picked = []
        for c in range(n_cat):
            base = c * n_img
            picked.extend(recs[base + int(i)] for i in img_idx)
        p_boot = copy.deepcopy(p)
        p_boot.imgIds = [p.imgIds[int(i)] for i in img_idx]
        acc = _C.COCOevalAccumulate(p_boot, picked)
        prec = acc["precision"][..., 0, -1]
        valid = prec[prec > -1]
        return float(valid.mean() * 100) if valid.size else float("nan")

    # Point estimate
    full_idx = np.arange(n_img)
    mean_a = float(np.mean([ap_from_records(e, full_idx) for e in evs_a]))
    mean_b = float(np.mean([ap_from_records(e, full_idx) for e in evs_b]))
    delta = mean_a - mean_b

    diffs = []
    sa_len, sb_len = len(evs_a), len(evs_b)
    for _ in range(n_boot):
        sa = rng.integers(0, sa_len, size=sa_len)
        sb = rng.integers(0, sb_len, size=sb_len)
        im_idx = rng.integers(0, n_img, size=n_img)
        va = np.mean([ap_from_records(evs_a[i], im_idx) for i in sa])
        vb = np.mean([ap_from_records(evs_b[i], im_idx) for i in sb])
        diffs.append(float(va - vb))
    arr = np.asarray(diffs)
    p_two = float(2 * min((arr <= 0).mean(), (arr >= 0).mean()))
    return {
        "ref_AP": round(mean_a, 3),
        "cmp_AP": round(mean_b, 3),
        "delta_AP": round(delta, 3),
        "ci95_lo": round(float(np.percentile(arr, 2.5)), 3),
        "ci95_hi": round(float(np.percentile(arr, 97.5)), 3),
        "p_two_sided": round(min(p_two, 1.0), 4),
    }


def tag_of(w: Path) -> str:
    return w.stem if w.parent.name == "ckpt" else w.parent.parent.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DS_CFG, required=True)
    ap.add_argument("--ref", nargs="*", type=Path, default=[], help="Reference OWS-YOLO 3-seed weights for bootstrap CI")
    ap.add_argument("--runs", nargs="+", type=Path, required=True, help="Comparator weights to score")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = DS_CFG[args.dataset]
    data_dir = Path(os.path.expandvars(cfg["dir"]))
    tiny_metrics.MAX_DETS = cfg["max_det"]

    all_weights = [*args.ref, *args.runs]
    per_run = {}
    evs_by_group: dict[str, list] = {}

    for w in all_weights:
        if not w.exists():
            print(f"SKIP missing {w}", flush=True)
            continue
        tag = tag_of(w)
        grp = re.sub(r"_s\d+$", "", tag)
        gf, pm = measure_flops(w, cfg["imgsz"])
        pj = export_if_needed(w, cfg, args.out / "preds", tag)
        tm = tiny_metrics.evaluate(data_dir, "test", pj, delta=1.0)
        gt_dict, preds = tiny_metrics.prepare(data_dir, "test", pj)
        mls = eval_coco_mls(gt_dict, preds, cfg["max_det"])
        drr = tm["DS"]["AP_dense"] / max(tm["DS"]["AP_sparse"], 1e-6)
        per_run[tag] = {
            "group": grp,
            "gflops": gf,
            "params_m": pm,
            "mAP50": round(tm["COCO"]["AP50"], 3),
            "mAP50_95": round(tm["COCO"]["AP"], 3),
            "AP_vt": round(tm["COCO"]["AP_vt"], 3),
            "AP_t": round(tm["COCO"]["AP_t"], 3),
            "AP_s": round(tm["COCO"]["AP_s"], 3),
            "AP_m": round(tm["COCO"]["AP_m"], 3),
            "AP_m_coco": round(mls["AP_m_coco"], 3),
            "AP_l_coco": round(mls["AP_l_coco"], 3),
            "NA_AP": round(tm["NA(δ=1.0)"]["AP"], 3),
            "NA_AP_tiny": round(tm["NA(δ=1.0)"]["AP_tiny"], 3),
            "DS_sparse": round(tm["DS"]["AP_sparse"], 3),
            "DS_medium": round(tm["DS"]["AP_medium"], 3),
            "DS_dense": round(tm["DS"]["AP_dense"], 3),
            "DRR": round(drr, 4),
        }
        del gt_dict, preds  # bootstrap records are rebuilt per group below (one group in memory at a time)
        print(f"[Scored] {tag}: GFLOPs={gf}, mAP={per_run[tag]['mAP50_95']:.2f}, NA-AP_tiny={per_run[tag]['NA_AP_tiny']:.2f}, AP_l={per_run[tag]['AP_l_coco']:.2f}", flush=True)

    # Group mean ± std
    groups: dict[str, list[dict]] = {}
    for rec in per_run.values():
        groups.setdefault(rec["group"], []).append(rec)
    summary = {}
    keys = ["gflops", "params_m", "mAP50", "mAP50_95", "AP_s", "AP_m", "AP_m_coco", "AP_l_coco", "NA_AP", "NA_AP_tiny", "DS_sparse", "DS_dense", "DRR"]
    for grp, recs in groups.items():
        summary[grp] = {
            "n_seeds": len(recs),
            **{f"{k}_mean": round(float(np.mean([r[k] for r in recs])), 3) for k in keys},
            **{f"{k}_std": round(float(np.std([r[k] for r in recs], ddof=1)) if len(recs) > 1 else 0.0, 3) for k in keys},
        }

    # Bootstrap CI vs reference group if --ref provided
    boot = {}
    if args.ref:
        import gc

        def group_evs(grp_name):
            out = []
            for w in all_weights:
                if w.exists() and re.sub(r"_s\d+$", "", tag_of(w)) == grp_name:
                    g, pr = tiny_metrics.prepare(data_dir, "test", args.out / "preds" / tag_of(w) / "predictions.json")
                    out.append(per_image_ap_proxy(g, pr, cfg["max_det"]))
                    del g, pr
                    gc.collect()
            return out

        ref_grp = re.sub(r"_s\d+$", "", tag_of(args.ref[0]))
        if ref_grp in groups:
            ref_evs = group_evs(ref_grp)
            for grp in groups:
                if grp != ref_grp:
                    evs = group_evs(grp)
                    boot[f"{ref_grp}_vs_{grp}"] = hierarchical_bootstrap_ap(ref_evs, evs, n_boot=args.n_boot)
                    print(f"[Boot] {ref_grp} vs {grp}: {boot[f'{ref_grp}_vs_{grp}']}", flush=True)
                    del evs
                    gc.collect()

    out_json = args.out / "unified_score_report.json"
    out_json.write_text(json.dumps({"per_run": per_run, "summary": summary, "bootstrap_vs_ref": boot}, indent=2), encoding="utf-8")
    print("Saved unified report to", out_json)


if __name__ == "__main__":
    main()
