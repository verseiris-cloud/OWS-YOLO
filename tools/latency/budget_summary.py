"""Per-image budget proportions under the evaluation geometry (Table 11(b)).

For each dataset the budget level chosen by the per-image rule (fraction of windows with occupancy probability > 0.5,
rounded up to r in {0.05, 0.1, 0.25, 0.5}) is recorded per test image by tools/reeval/gen_preds.py in the `levels`
column of results/reevaluation/gen_<dataset>.csv. This script averages the level proportions over the three seeds of
OWS-YOLO.

Usage: python tools/latency/budget_summary.py [--root results] [--out budget_levels.json]
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path

DATASETS = [("vis", "VisDrone", 100), ("aitod", "AI-TOD-v2", 150), ("tt100k", "TT100K-45", 150)]
LEVELS = (0.05, 0.1, 0.25, 0.5)


def proportions(root: Path) -> dict:
    out = {}
    for ds, label, epochs in DATASETS:
        rows = list(csv.DictReader((root / "reevaluation" / f"gen_{ds}.csv").open(encoding="utf-8")))
        wanted = {f"{ds}_y26s_dshp_nop5_w_coco_e{epochs}_b16_s{s}" for s in range(3)}
        chosen = [r for r in rows if r["tag"] in wanted]
        assert len(chosen) == 3, f"{ds}: expected three seeds, found {len(chosen)}"
        levels = [json.loads(r["levels"]) for r in chosen]
        out[ds] = {"dataset": label, "percent_mean": [st.mean(float(d[str(r)]) for d in levels) for r in LEVELS],
                   "source": f"reevaluation/gen_{ds}.csv"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "results")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = proportions(a.root)
    for ds, v in res.items():
        print(f"{v['dataset']:10s} " + "  ".join(f"r={r}: {p:6.2f}%" for r, p in zip(LEVELS, v["percent_mean"])))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
