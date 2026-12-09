"""Paired bootstrap (CPU): image-level paired bootstrap 95% CI for the primary comparisons, Holm correction within each family,
the rest marked exploratory.

Fixed before looking at results (see PRIMARY / EXPLORATORY):
  primary families = one family per dataset; within a family = comparison pairs x two endpoints (mAP50:95, NA-AP^tiny),
  Holm within the family.
    VisDrone: OWS-YOLO vs YOLO26s, vs random windows (retrained), vs dense P2 no-P5, vs same-width dense branch
    AI-TOD-v2: OWS-YOLO vs YOLO26s (dense P2 no-P5 has a single seed and random windows were not trained, so they are exploratory)
    TT100K-45: OWS-YOLO vs YOLO26s, vs dense P2 no-P5
  other comparisons (external baselines, ablation rows, selector swaps at inference, FBRT-YOLO-S, single-seed AI-TOD rows)
  get CIs only, no correction, marked exploratory.
Method:
  - image-level pairing: each resample draws one set of image indices (with replacement, B times, fixed random seed) shared by
    all models and seeds, hence paired.
  - hierarchical bootstrap (primary result): within each resample every model also draws 3 training seeds with replacement and
    averages them; difference = mean of A - mean of B; a version that resamples images only with the 3 seeds fixed (image-only)
    is reported as well. Models with a single seed get image-only only.
  - metrics identical to the paper: faster-coco-eval matches each image once (evaluate); each resample only reorders the
    per-image matches by the drawn indices and accumulates, so with B=0 (original image set) the values equal those of
    reeval_metrics.py exactly; endpoints AP (mAP50:95), AP^tiny, NA-AP^tiny (delta = 1).
  - two-sided p = min(1, 2 min(P(Delta<=0), P(Delta>=0))), resolution 1/B; CI from the 2.5% / 97.5% quantiles.
Usage:
  python tools/reeval/boot_paired.py run [--ds vis aitod tt100k] [--B 2000] [--jobs 24]   # one cache per npz in runs/reeval/out/boot/<ds>/<stem>.npz
  python tools/reeval/boot_paired.py report                                               # writes runs/reeval/out/boot/paired_bootstrap_report.{json,md}
"""
import argparse
import copy
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reeval_metrics as RM  # noqa: E402 (adds the faster_coco_eval / tiny_metrics paths)
import faster_coco_eval.faster_eval_api_cpp as _C  # noqa: E402
from faster_coco_eval import COCO  # noqa: E402

OUT = RM.REV / "out" / "boot"
SEED_IMG, SEED_SEED = 20261107, 1
ENDPOINTS = ("AP", "AP_tiny", "NA_AP_tiny")
PRIMARY_ENDPOINTS = ("AP", "NA_AP_tiny")
PREFIX = {"vis": ("vis_", "_coco_e100_b16"), "aitod": ("aitod_", "_coco_e150_b16"), "tt100k": ("tt100k_", "_coco_e150_b16")}
W = "y26s_dshp_nop5_w"
PRIMARY = {
    "vis": [(W, "y26s"), (W, "y26s_dshp_nop5_w_rand"), (W, "y26s_p2nop5"), (W, "y26s_dshp_nop5_w_dense")],
    "aitod": [(W, "y26s")],
    "tt100k": [(W, "y26s"), (W, "y26s_p2nop5")],
}
EXPLORATORY = {
    "vis": [(W, m) for m in ("v8s", "v10s", "y11s", "y12s", "y26s_p2", "y26s_dshp", "y26s_dshp_nop5", "y26s_dshp_nop5_w_r1", "fbrt_s")]
           + [(W, W + "@_sel-random"), (W, W + "@_sel-p3cls"), (W + "@_sel-oracle", W), ("y26s_dshp_nop5_w_rand", "y26s_dshp_nop5_w_rand@_sel-random")],
    "aitod": [(W, m) for m in ("v8s", "v10s", "y11s", "y12s", "y26s_p2nop5")],
    "tt100k": [],
}


def stem(ds, model, seed):
    """model may carry an inference tag: 'name@_sel-random' -> vis_name_coco_e100_b16_s0_sel-random"""
    name, _, tag = model.partition("@")
    a, b = PREFIX[ds]
    return f"{a}{name}{b}_s{seed}{tag}"


def prep(gt_dict, preds, area_rng, maxdet, mode="iou", delta=0.0):
    """Build the evaluator as in rev_metrics.coco_run, run evaluate only, return (evaluator, list of per-image matches)."""
    gt = COCO(json.loads(json.dumps(gt_dict)))
    for a in gt.dataset["annotations"]:
        a["area"] = a["size_area"]
    gt.createIndex()
    dt = gt.loadRes(json.loads(json.dumps(preds)))
    for a in dt.dataset["annotations"]:
        a["area"] = a["size_area"]
    dt.createIndex()
    ev = RM.Eval(gt, dt, iouType="bbox", print_function=lambda *a, **k: None, separate_eval=True)
    ev.mode, ev.delta, ev.floor = mode, delta, 0.0
    ev.params.maxDets = [1, 10, maxdet]
    ev.params.areaRng = area_rng
    ev.params.areaRngLbl = [str(i) for i in range(len(area_rng))]
    ev.evaluate()
    imgs = list(ev._evalImgs_cpp)
    for k in ("cocoGt", "cocoDt", "gt_dataset", "dt_dataset", "ious"):  # accumulate needs only _paramsEval and the per-image matches; free the rest
        if hasattr(ev, k):
            setattr(ev, k, None)
    return ev, imgs


def ap_of(prec, ai):
    """As coco_run: mean over valid entries of IoU thresholds x recall points per class, then nanmean over classes; returns (AP, AP50) x100."""
    p = prec[:, :, :, ai, -1]
    k_ap = [p[:, :, k][p[:, :, k] > -1].mean() if (p[:, :, k] > -1).any() else np.nan for k in range(p.shape[2])]
    return float(np.nanmean(k_ap) * 100)


def accumulate(ev, imgs, idx):
    """Reorder the per-image matches by the image indices idx (length n, repeats allowed) and accumulate. Layout as in pycocotools: [class][area range][image]."""
    p = copy.deepcopy(ev._paramsEval)
    nI, nA, nC = len(p.imgIds), len(p.areaRng), len(p.catIds)
    base = (np.arange(nC)[:, None] * nA * nI + np.arange(nA)[None, :] * nI)[:, :, None]
    flat = (base + np.asarray(idx)[None, None, :]).ravel()
    p.imgIds = list(range(len(idx)))
    e = _C.COCOevalAccumulate(p, [imgs[j] for j in flat])
    prec = np.asarray(e["precision"])
    return [ap_of(prec, a) for a in range(nA)]


def one(args):
    ds, path, B = args
    dst = OUT / ds / Path(path).name
    if dst.exists():
        return str(dst), "skip"
    records = sorted(RM.load(path), key=lambda r: r[0])
    gt_dict, preds = RM.to_coco(records, RM.sizes(ds))
    lo, hi = RM.SIZE_BINS["tiny"]
    rng = [[0, 1e10], [lo ** 2, hi ** 2]]
    md = RM.MAXDET[ds]
    ev_i, im_i = prep(gt_dict, preds, rng, md)
    ev_n, im_n = prep(gt_dict, preds, rng, md, "na", 1.0)
    del gt_dict, preds
    import gc
    gc.collect()
    n = len(records)
    ident = np.arange(n)
    point = accumulate(ev_i, im_i, ident) + accumulate(ev_n, im_n, ident)[1:]
    IDX = np.random.default_rng(SEED_IMG).integers(0, n, (B, n))
    boot = np.zeros((B, 3), np.float32)
    for b in range(B):
        boot[b, :2] = accumulate(ev_i, im_i, IDX[b])
        boot[b, 2] = accumulate(ev_n, im_n, IDX[b])[1]
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, point=np.array(point, np.float32), boot=boot, names=np.array([r[0] for r in records]))
    return str(dst), "ok"


def get(ds, model):
    """Returns (point (S,3), boot (S,B,3), names); missing seeds are skipped."""
    pts, bts, names = [], [], None
    for s in (0, 1, 2):
        f = OUT / ds / (stem(ds, model, s) + ".npz")
        if f.exists():
            z = np.load(f)
            if names is not None and not np.array_equal(names, z["names"]):
                raise RuntimeError(f"image order mismatch: {f}")
            names = z["names"]
            pts.append(z["point"])
            bts.append(z["boot"])
    if not pts:
        return None
    return np.stack(pts), np.stack(bts), names


def compare(ds, a, b):
    A, Bm = get(ds, a), get(ds, b)
    if A is None or Bm is None:
        return {"status": "pending", "missing": [m for m, x in ((a, A), (b, Bm)) if x is None]}
    if not np.array_equal(A[2], Bm[2]):
        raise RuntimeError(f"{ds} {a} vs {b}: image sets differ")
    # caches with different B use their common first nB draws (the same random stream generated row by row, so the first nB rows have the same indices and stay paired)
    nB = min(A[1].shape[1], Bm[1].shape[1])
    A, Bm = (A[0], A[1][:, :nB], A[2]), (Bm[0], Bm[1][:, :nB], Bm[2])
    out = {"status": "ok", "seeds": [len(A[0]), len(Bm[0])], "nB": nB}
    hier = min(len(A[0]), len(Bm[0])) >= 2
    rs = np.random.default_rng(SEED_SEED)
    pa, pb = rs.integers(0, len(A[0]), (nB, len(A[0]))), rs.integers(0, len(Bm[0]), (nB, len(Bm[0])))
    for k, ep in enumerate(ENDPOINTS):
        diff_pt = float(A[0][:, k].mean() - Bm[0][:, k].mean())
        d_img = A[1][:, :, k].mean(0) - Bm[1][:, :, k].mean(0)
        r = {"A": float(A[0][:, k].mean()), "B": float(Bm[0][:, k].mean()), "diff": diff_pt, "image_only": summ(d_img)}
        if hier:
            da = np.take_along_axis(A[1][:, :, k].T, pa, 1).mean(1)
            db = np.take_along_axis(Bm[1][:, :, k].T, pb, 1).mean(1)
            r["hier"] = summ(da - db)
        out[ep] = r
    return out


def summ(d):
    d = np.asarray(d, float)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return {"lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "p": float(p), "sd": float(d.std(ddof=1))}


def holm(ps):
    order = np.argsort(ps)
    m, adj, run = len(ps), np.zeros(len(ps)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j]))
        adj[j] = run
    return adj.tolist()


def report():
    res = {"note": "primary result = hierarchical bootstrap (image pairing + seed resampling); single-seed models have image-only only. Resolution of p is 1/B.", "primary": {}, "exploratory": {}}
    lines = ["# paired bootstrap primary comparisons: paired bootstrap 95% CI + Holm within family", ""]
    for ds in ("vis", "aitod", "tt100k"):
        fam = []
        for a, b in PRIMARY[ds]:
            c = compare(ds, a, b)
            res["primary"].setdefault(ds, []).append({"A": a, "B": b, **c})
            if c["status"] == "ok":
                for ep in PRIMARY_ENDPOINTS:
                    key = "hier" if "hier" in c[ep] else "image_only"
                    fam.append((len(res["primary"][ds]) - 1, ep, c[ep][key]["p"]))
        if fam:
            for (i, ep, _), adj in zip(fam, holm([f[2] for f in fam])):
                res["primary"][ds][i][ep]["p_holm"] = adj
        lines += [f"## {ds} ({len(fam)} tests in the family)", "", "| A vs B | seeds | endpoint | A | B | Δ | 95% CI (hierarchical) | p | p_Holm | 95% CI (image only) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in res["primary"][ds]:
            lines += row(r, PRIMARY_ENDPOINTS, True)
        lines.append("")
        for a, b in EXPLORATORY[ds]:
            res["exploratory"].setdefault(ds, []).append({"A": a, "B": b, **compare(ds, a, b)})
        if EXPLORATORY[ds]:
            lines += [f"### {ds} exploratory (uncorrected)", "", "| A vs B | seeds | endpoint | A | B | Δ | 95% CI (hierarchical) | p | p_Holm | 95% CI (image only) |", "|---|---|---|---|---|---|---|---|---|---|"]
            for r in res["exploratory"][ds]:
                lines += row(r, ENDPOINTS, False)
            lines.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "paired_bootstrap_report.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (OUT / "paired_bootstrap_report.md").write_text("\n".join(lines))
    print("\n".join(lines))


def row(r, eps, primary):
    if r["status"] != "ok":
        return [f"| {r['A']} vs {r['B']} | pending (missing {', '.join(r['missing'])}) | | | | | | | | |"]
    out = []
    for ep in eps:
        e = r[ep]
        h = e.get("hier")
        ci = f"[{h['lo']:+.2f}, {h['hi']:+.2f}]" if h else "—"
        p = (h or e["image_only"])["p"]
        ph = f"{e['p_holm']:.3f}" if primary and "p_holm" in e else ""
        io = e["image_only"]
        out.append(f"| {r['A']} vs {r['B']} | {r['seeds'][0]}/{r['seeds'][1]} | {ep} | {e['A']:.2f} | {e['B']:.2f} | {e['diff']:+.2f} | {ci} | {p:.3f} | {ph} | "
                   f"[{io['lo']:+.2f}, {io['hi']:+.2f}] |")
    return out


def needed(ds):
    ms = {m for pairs in (PRIMARY[ds], EXPLORATORY[ds]) for pr in pairs for m in pr}
    return [p for m in sorted(ms) for s in (0, 1, 2) for p in [RM.REV / "pred" / ds / (stem(ds, m, s) + ".npz")] if p.exists()]


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--ds", nargs="+", default=["vis", "aitod", "tt100k"])
    a.add_argument("--B", type=int, default=2000)
    a.add_argument("--jobs", type=int, default=24)
    a.add_argument("--files", nargs="*", help="only these npz files (testing)")
    a.add_argument("--out", help="cache directory (testing)")
    sp.add_parser("report")
    args = ap.parse_args()
    global OUT
    if args.cmd == "run":
        if args.out:
            OUT = Path(args.out)
        for ds in args.ds:
            RM.sizes(ds)
        todo = [(Path(f).parent.name, f, args.B) for f in args.files] if args.files else \
               [(ds, str(p), args.B) for ds in args.ds for p in needed(ds)]
        with Pool(min(args.jobs, len(todo) or 1)) as pool:
            for d, s in pool.imap_unordered(one, todo):
                print(s, d, flush=True)
    else:
        report()


if __name__ == "__main__":
    main()
