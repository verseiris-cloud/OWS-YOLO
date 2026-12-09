"""Comparison of several models under mAP and NA-AP / DB-AP (summary table, ranking agreement, gain decomposition, δ sensitivity).

Input: <pred-root>/<model>/predictions.json (yolo val save_json=True, default nms protocol), default runs/metric_val.
Output: Markdown tables printed and written to <pred-root>/report.json. CPU only.
After each model, <pred-root>/<model>/metrics.json is written (dataset, split, maxDets, δ recorded). With the same arguments it is read directly,
so predictions.json can be deleted once computed (the AI-TOD test-set predictions are 1-2.5GB each).

Usage:
    python tools/eval/tiny_metrics_report.py [--data datasets/VisDrone] [--split val] [--pred-root runs/metric_val]
"""

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import tiny_metrics  # noqa: E402
from tiny_metrics import DENSITY_BINS, SIZE_BINS, prepare, run  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]  # repository root (tools/<group>/<script>.py)


def kendall(a: list[float], b: list[float]) -> tuple[float, list[tuple[int, int]]]:
    """Kendall τ and the index pairs ranked in opposite order."""
    pairs, disc = list(itertools.combinations(range(len(a)), 2)), []
    s = 0
    for i, j in pairs:
        x = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
        s += x
        if x < 0:
            disc.append((i, j))
    return (s / len(pairs) if pairs else float("nan")), disc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "datasets/VisDrone")
    p.add_argument("--split", default="val")
    p.add_argument("--deltas", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--pred-root", type=Path, default=ROOT / "runs/metric_val", help="parent directory of <name>/predictions.json of each model")
    p.add_argument("--max-dets", type=int, default=500, help="maxDets of the COCO evaluation (VisDrone 500, AI-TOD 1500)")
    args = p.parse_args()
    tiny_metrics.MAX_DETS = args.max_dets

    size_bins = {k: (lo**2, hi**2) for k, (lo, hi) in SIZE_BINS.items()}
    key = {"data": args.data.name, "split": args.split, "max_dets": args.max_dets, "deltas": args.deltas}
    res = {}
    for d in sorted(x for x in args.pred_root.iterdir() if x.is_dir()):
        # after each model write <name>/metrics.json; with the same arguments and not older than predictions.json it is read directly, so predictions.json can be deleted
        name, pred, cache = d.name, d / "predictions.json", d / "metrics.json"
        if cache.exists():
            c = json.loads(cache.read_text(encoding="utf-8"))
            if c.get("matcher_version") != tiny_metrics.NA_MATCHER_VERSION:
                raise RuntimeError(
                    f"Refusing incompatible NA metric cache: {cache}. "
                    f"Expected matcher_version={tiny_metrics.NA_MATCHER_VERSION!r}; "
                    "use a separate prediction/output directory to recompute while retaining the old result."
                )
            if c.get("key") == key and (not pred.exists() or cache.stat().st_mtime >= pred.stat().st_mtime):
                res[name] = c["metrics"]
                print(f"cached {name}", file=sys.stderr, flush=True)
                continue
            if not pred.exists():
                print(f"skip {name}: arguments in metrics.json {c.get('key')} differ from this run and there is no predictions.json", file=sys.stderr)
                continue
        if not pred.exists():
            continue
        gt, preds = prepare(args.data, args.split, pred)
        r = {"std": run(gt, preds, size_bins, "size_area", 0.0), "den": run(gt, preds, DENSITY_BINS, "density", 0.0)}
        for d in args.deltas:
            r[f"na{d}"] = run(gt, preds, size_bins, "size_area", d)
        r["DB-AP"] = float(np.mean([r["den"][k]["AP"] for k in DENSITY_BINS]))
        r["DB-AP50"] = float(np.mean([r["den"][k]["AP50"] for k in DENSITY_BINS]))
        r["DRR"] = r["den"]["dense"]["AP"] / r["den"]["sparse"]["AP"]  # density robustness ratio
        r["DRR50"] = r["den"]["dense"]["AP50"] / r["den"]["sparse"]["AP50"]
        res[name] = r
        cache.write_text(json.dumps({"matcher_version": tiny_metrics.NA_MATCHER_VERSION,
                                     "key": key, "metrics": r}, indent=1), encoding="utf-8")
        del gt, preds
        print(f"done {name}", file=sys.stderr, flush=True)
    (args.pred_root / "report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    names = list(res)

    print(f"\n### Summary ({args.data.name} {args.split}, maxDets {args.max_dets}, percent; NA with δ=1)\n")
    print("| model | mAP50 | mAP50-95 | AP^tiny → NA-AP^tiny | AP_vt → NA | NA-AP | DS-AP sparse/medium/dense | DRR | DB-AP |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in names:
        r = res[n]
        s, na, den = r["std"]["all"], r["na1.0"]["all"], r["den"]
        print(f"| {n} | {s['AP50']:.1f} | {s['AP']:.1f} | {r['std']['tiny']['AP']:.2f} → {r['na1.0']['tiny']['AP']:.2f} | "
              f"{r['std']['vt']['AP']:.1f} → {r['na1.0']['vt']['AP']:.1f} | {na['AP']:.1f} | "
              f"{den['sparse']['AP']:.1f} / {den['medium']['AP']:.1f} / {den['dense']['AP']:.1f} | {r['DRR']:.3f} | {r['DB-AP']:.1f} |")

    groups = {}  # strip the _s<seed> suffix so that the seeds of one model form a group
    for n in names:
        groups.setdefault(re.sub(r"_s\d+$", "", n), []).append(n)
    if any(len(g) > 1 for g in groups.values()):
        print("\n### Multi-seed summary (mean ± std, percent; DRR is a ratio)\n")
        print("| model | seeds | mAP50-95 | NA-AP^tiny | AP_vt | DS dense | DRR |")
        print("|---|---|---|---|---|---|---|")
        for g, ns in groups.items():
            cols = [[res[n]["std"]["all"]["AP"] for n in ns], [res[n]["na1.0"]["tiny"]["AP"] for n in ns],
                    [res[n]["std"]["vt"]["AP"] for n in ns], [res[n]["den"]["dense"]["AP"] for n in ns],
                    [res[n]["DRR"] for n in ns]]
            fmt = [".2f", ".2f", ".2f", ".2f", ".3f"]
            print(f"| {g} | {len(ns)} | " + " | ".join(
                f"{np.mean(c):{f}}±{np.std(c, ddof=1) if len(c) > 1 else 0:{f}}" for c, f in zip(cols, fmt)) + " |")

    print("\n### Ranking agreement (vs mAP50-95, Kendall τ)\n")
    m = [res[n]["std"]["all"]["AP"] for n in names]
    for lbl, v in [("NA-AP", [res[n]["na1.0"]["all"]["AP"] for n in names]), ("DB-AP", [res[n]["DB-AP"] for n in names]),
                   ("NA-AP^tiny", [res[n]["na1.0"]["tiny"]["AP"] for n in names]),
                   ("AP^tiny (COCO protocol, reference)", [res[n]["std"]["tiny"]["AP"] for n in names]),
                   ("DRR", [res[n]["DRR"] for n in names]), ("DS-AP dense", [res[n]["den"]["dense"]["AP"] for n in names]),
                   ("NA-AP_vt", [res[n]["na1.0"]["vt"]["AP"] for n in names]), ("AP_vt", [res[n]["std"]["vt"]["AP"] for n in names])]:
        tau, disc = kendall(m, v)
        flips = "; ".join(f"{names[i]} vs {names[j]}" for i, j in disc) or "none"
        print(f"- {lbl}: τ = {tau:.3f}, {len(disc)} pairs swapped: {flips}")

    print("\n### δ sensitivity (NA-AP / NA-AP_vt, mean over models)\n")
    for d in [0.0, *args.deltas]:
        key = "std" if d == 0 else f"na{d}"
        print(f"- δ={d}: NA-AP {np.mean([res[n][key]['all']['AP'] for n in names]):.2f}, "
              f"NA-AP_vt {np.mean([res[n][key]['vt']['AP'] for n in names]):.2f}")


if __name__ == "__main__":
    main()
