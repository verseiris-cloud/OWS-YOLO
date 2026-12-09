"""Annotation perturbation experiment (noise injection as in TOLF, applied at evaluation time): random perturbations are added to the VisDrone test-dev ground-truth boxes, predictions unchanged,
to measure how much AP^tiny (COCO protocol) and NA-AP^tiny drop and whether the ranking of methods changes.
Perturbation: x1, y1, x2, y2 of every box each get U(-delta, delta) pixels (original-image pixels), clipped to the image; a width or height below 1 pixel is set to 1 pixel around the centre.
Output <out>/images/test (symlink to the original image directory) and <out>/labels/test (perturbed YOLO labels), usable directly as --data of tiny_metrics_report.py.
Usage: python make_pert.py <VisDrone root> <output directory> <delta> <random seed>
"""
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

src, out, delta, seed = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
rng = np.random.default_rng(seed)
(out / "images").mkdir(parents=True, exist_ok=True)
(out / "labels" / "test").mkdir(parents=True, exist_ok=True)
if not (out / "images" / "test").exists():
    os.symlink(src / "images" / "test", out / "images" / "test")
n_box, shift = 0, []
for p in sorted((src / "images" / "test").iterdir()):
    if p.suffix.lower() not in {".jpg", ".png"}:
        continue
    W, H = Image.open(p).size
    lb = src / "labels" / "test" / f"{p.stem}.txt"
    L = np.loadtxt(lb, ndmin=2) if lb.exists() and lb.stat().st_size else np.zeros((0, 5))
    c, xc, yc, bw, bh = L.T if len(L) else (np.zeros(0),) * 5
    b = np.stack([(xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H], 1)
    nb = b + rng.uniform(-delta, delta, b.shape)
    nb[:, [0, 2]] = nb[:, [0, 2]].clip(0, W)
    nb[:, [1, 3]] = nb[:, [1, 3]].clip(0, H)
    for i, j, lim in ((0, 2, W), (1, 3, H)):  # degenerate boxes: set to 1 pixel around the centre
        bad = nb[:, j] - nb[:, i] < 1
        m = ((nb[:, i] + nb[:, j]) / 2).clip(0.5, lim - 0.5)
        nb[bad, i], nb[bad, j] = m[bad] - 0.5, m[bad] + 0.5
    shift.append(np.abs(nb - b).ravel())
    n_box += len(nb)
    lines = [f"{int(k)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
             for k, (x1, y1, x2, y2) in zip(c, nb)]
    (out / "labels" / "test" / f"{p.stem}.txt").write_text("\n".join(lines))
s = np.concatenate(shift) if shift else np.zeros(0)
print(f"delta={delta} seed={seed} boxes {n_box} mean coordinate shift {s.mean():.3f}px", flush=True)
