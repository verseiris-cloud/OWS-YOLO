"""Occupied-window statistics from ground truth only (no network), same geometry as tools/eval/budget_corr.py.

Letterbox (Ultralytics, auto=True, stride 32) to the training size; window side 32 input px;
a window is occupied if it contains the centre of a box whose sqrt(area) < 32 input px.
Usage: python3 tools/eval/occupancy_stats.py ROOT OUT.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

root, out = Path(sys.argv[1]), Path(sys.argv[2])
SETS = {"VisDrone": ("datasets/VisDrone", 640), "AI-TOD-v2": ("datasets/AI-TOD-v2", 800), "TT100K-45": ("datasets/TT100K45", 640)}


def letterbox_shape(h0, w0, s):
    r = min(s / h0, s / w0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    dw, dh = (s - nw) % 32, (s - nh) % 32
    return r, nw + dw, nh + dh, dw / 2, dh / 2


res = {}
for name, (d, s) in SETS.items():
    img_dir, lbl_dir = root / d / "images/test", root / d / "labels/test"
    rows = []
    for p in sorted(q for q in img_dir.iterdir() if q.suffix.lower() in {".jpg", ".png"}):
        with Image.open(p) as im:
            w0, h0 = im.size
        r, W, H, pw, ph = letterbox_shape(h0, w0, s)
        # budget_corr.py uses (W - round(w0*r))/2 for the pad, identical to dw/2
        gw, gh = W // 32, H // 32
        lf = lbl_dir / f"{p.stem}.txt"
        L = np.loadtxt(lf, ndmin=2) if lf.exists() and lf.stat().st_size else np.zeros((0, 5))
        side0 = np.sqrt(L[:, 3] * w0 * L[:, 4] * h0)
        cx, cy = L[:, 1] * w0 * r + pw, L[:, 2] * h0 * r + ph
        occ = set()
        for i in np.flatnonzero(side0 * r < 32):
            occ.add((min(int(cy[i] // 32), gh - 1), min(int(cx[i] // 32), gw - 1)))
        rows.append({"img": p.name, "n_win": gw * gh, "n_occ": len(occ), "n_all": len(L), "W": W, "H": H})
    f = np.array([q["n_occ"] / q["n_win"] for q in rows])
    fit = np.mean([q["n_occ"] <= math.ceil(0.25 * q["n_win"]) for q in rows])
    res[name] = {"n_images": len(rows), "fit_in_quarter": round(float(fit), 4), "frac_median": round(float(np.median(f)), 4),
                 "frac_p90": round(float(np.percentile(f, 90)), 4), "frac_mean": round(float(f.mean()), 4), "rows": rows}
    print(name, len(rows), "fit", round(float(fit), 4), "median", round(float(np.median(f)), 4), "p90", round(float(np.percentile(f, 90)), 4), flush=True)
out.write_text(json.dumps(res))
