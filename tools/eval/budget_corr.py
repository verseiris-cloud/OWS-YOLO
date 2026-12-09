"""Correlation of the per-image budget with the ground truth (Pearson r as reported in BUTR): OWS-YOLO (s0/s1/s2) runs image by image on VisDrone test-dev, the window probabilities of the occupancy head are read out,
compared with the ground truth of the image; Pearson / Spearman reported and a scatter plot drawn.
- predicted quantity: number of windows with p > t (t=0.5, the threshold of the per-image budget rule of the paper), n_pred; and the budget level r in {0.05, 0.1, 0.25, 0.5} chosen from it (rule of Section 3).
- ground-truth quantity: (a) training target: number of windows containing the centre of an object with sqrt(area) < 32 px, n_occ; (b) number of objects with sqrt(area) < 16 px, n_tiny; (c) number of all objects, n_all (control).
  Ground truth is computed in letterboxed input coordinates (same coordinates as the occupancy map); window side = W_s x 4 = 32 px.
Usage: python tools/eval/budget_corr.py --out results/budget_corr
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parents[2]  # repository root (tools/<group>/<script>.py)
LEVELS = (0.05, 0.1, 0.25, 0.5)


def rank(x):
    """Average ranks (ties averaged), for Spearman."""
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def pearson(u, v):
    return float(np.corrcoef(u, v)[0, 1])


def level(frac):
    return next((r for r in LEVELS if r >= frac), 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--t", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    img_dir, lbl_dir = ROOT / "datasets/VisDrone/images/test", ROOT / "datasets/VisDrone/labels/test"
    paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"})
    paths = paths[: a.limit] if a.limit else paths
    lb = LetterBox((640, 640), auto=True, stride=32)
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for s in a.seeds.split(","):
        net = YOLO(ROOT / f"runs/vis_y26s_dshp_nop5_w_coco_e100_b16_s{s}/weights/best.pt").model.fuse(verbose=False).float().cuda().eval()
        head = net.model[-1]
        if getattr(head, "one2one_cv2", None) is not None:
            head.end2end = False
        cap = {}
        head.dens.register_forward_hook(lambda m, i, o: cap.__setitem__("d", o))
        win_px = head.win * 4
        rows = []
        with torch.inference_mode():
            for p in paths:
                im0 = cv2.imread(str(p))
                h0, w0 = im0.shape[:2]
                im = lb(image=im0)
                x = torch.from_numpy(np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))).cuda().float().div(255)[None]
                net(x)
                prob = F.max_pool2d(cap["d"], head.win // 2).sigmoid()[0, 0].cpu().numpy()  # (gh, gw), the same map the head uses to select windows
                gh, gw = prob.shape
                n_win = gh * gw
                n_pred = int((prob > a.t).sum())
                # letterbox: scale by the long side + centred padding
                rr = min(im.shape[0] / h0, im.shape[1] / w0)
                pw, ph = (im.shape[1] - round(w0 * rr)) / 2, (im.shape[0] - round(h0 * rr)) / 2
                lf = lbl_dir / f"{p.stem}.txt"
                L = np.loadtxt(lf, ndmin=2) if lf.exists() and lf.stat().st_size else np.zeros((0, 5))
                side0 = np.sqrt(L[:, 3] * w0 * L[:, 4] * h0)  # sqrt(area) in the original image
                cx, cy = L[:, 1] * w0 * rr + pw, L[:, 2] * h0 * rr + ph
                occ = set()
                for i in np.flatnonzero(side0 * rr < 32):  # the training target uses sqrt(area) < 32 at the input scale
                    gx, gy = min(int(cx[i] // win_px), gw - 1), min(int(cy[i] // win_px), gh - 1)
                    occ.add((gy, gx))
                rows.append({"img": p.name, "n_win": n_win, "n_pred": n_pred, "frac_pred": n_pred / n_win, "r": level(n_pred / n_win),
                             "k_fixed": math.ceil(0.25 * n_win), "n_occ": len(occ), "n_tiny": int((side0 < 16).sum()), "n_all": len(L)})
        res = {}
        for pred in ("n_pred", "r"):
            for gt in ("n_occ", "n_tiny", "n_all"):
                u, v = np.array([q[pred] for q in rows], float), np.array([q[gt] for q in rows], float)
                res[f"{pred}~{gt}"] = {"pearson": round(pearson(u, v), 4), "spearman": round(pearson(rank(u), rank(v)), 4)}
        rs = np.array([q["r"] for q in rows])
        res["level_share"] = {str(l): round(float((rs == l).mean()), 4) for l in LEVELS}
        res["mean_r"] = round(float(rs.mean()), 4)
        res["occ_covered_by_fixed_k"] = round(float(np.mean([q["n_occ"] <= q["k_fixed"] for q in rows])), 4)
        summary[f"s{s}"] = res
        (a.out / f"per_image_s{s}.json").write_text(json.dumps(rows), encoding="utf-8")
        print(f"s{s}", json.dumps(res, ensure_ascii=False), flush=True)
        if s == "0":
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
            for k, (gt, lab) in enumerate((("n_occ", "windows containing objects < 32 px"), ("n_tiny", "objects < 16 px"))):
                u, v = np.array([q["n_pred"] for q in rows]), np.array([q[gt] for q in rows])
                ax[k].scatter(v, u, s=4, alpha=0.35, color="#2a6fb0", edgecolors="none")
                ax[k].set_xlabel(f"ground truth: {lab}")
                ax[k].set_ylabel("predicted windows (p > 0.5)")
                ax[k].set_title(f"Pearson r = {res['n_pred~' + gt]['pearson']:.2f}, Spearman ρ = {res['n_pred~' + gt]['spearman']:.2f}", fontsize=8)
                ax[k].grid(alpha=0.3, lw=0.5)
            fig.tight_layout()
            fig.savefig(a.out / "budget_corr_s0.pdf")
            fig.savefig(a.out / "budget_corr_s0.png", dpi=200)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
