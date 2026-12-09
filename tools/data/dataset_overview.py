"""Overview statistics of the three datasets: images, instances, class distribution, resolution, object size (original pixels + after resizing to the training input), relative object area."""
import json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image

D = Path(__file__).resolve().parents[2] / "datasets"  # local copy of the public datasets
SETS = {
    "VisDrone": dict(root=D / "VisDrone", imgsz=640, splits=["train", "val", "test"],
                     names=["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]),
    "AI-TOD-v2": dict(root=D / "AI-TOD-v2", imgsz=800, splits=["train", "val", "test"],
                      names=["airplane", "bridge", "storage-tank", "ship", "swimming-pool", "vehicle", "person", "wind-mill"]),
    "UAVDT": dict(root=D / "UAVDT", imgsz=640, splits=["train", "test"], names=["car", "truck", "bus"]),
    "TT100K45": dict(root=D / "TT100K45", imgsz=640, splits=["train", "val", "test"], names=None),  # names read from TT100K-45.yaml
}
if (D / "TT100K-45.yaml").exists():
    import yaml
    SETS["TT100K45"]["names"] = list(yaml.safe_load((D / "TT100K-45.yaml").read_text(encoding="utf-8"))["names"].values())
pick = sys.argv[2:]  # optional: only the given datasets, e.g. TT100K45
out = {}
for ds, cfg in SETS.items():
    if (pick and ds not in pick) or cfg["names"] is None:
        continue
    for split in cfg["splits"]:
        imgs = sorted(p for p in (cfg["root"] / "images" / split).iterdir() if p.suffix.lower() in (".jpg", ".png"))
        res, cls, per_img, edge, edge_s, rel_area, cover = Counter(), Counter(), [], [], [], [], []
        for p in imgs:
            W, H = Image.open(p).size
            res[(W, H)] += 1
            r = cfg["imgsz"] / max(W, H)
            lbl = cfg["root"] / "labels" / split / (p.stem + ".txt")
            a = np.loadtxt(lbl, ndmin=2) if lbl.exists() and lbl.stat().st_size else np.zeros((0, 5))
            per_img.append(len(a))
            if not len(a):
                cover.append(0.0); continue
            cls.update(a[:, 0].astype(int).tolist())
            w, h = a[:, 3] * W, a[:, 4] * H
            e = np.sqrt(w * h)
            edge.append(e); edge_s.append(e * r); rel_area.append(a[:, 3] * a[:, 4])
            cover.append(float(np.minimum((a[:, 3] * a[:, 4]).sum(), 1.0)))
        e = np.concatenate(edge); es = np.concatenate(edge_s); ra = np.concatenate(rel_area)
        n = len(e)
        out[f"{ds}/{split}"] = dict(
            images=len(imgs), instances=n, empty=int(sum(1 for k in per_img if k == 0)),
            per_img_mean=round(float(np.mean(per_img)), 1), per_img_max=int(max(per_img)),
            res=[f"{w}x{h}:{c}" for (w, h), c in res.most_common(4)], n_res=len(res),
            cls={cfg["names"][k]: [int(v), round(v / n * 100, 1)] for k, v in sorted(cls.items())},
            edge_mean=round(float(e.mean()), 1), edge_median=round(float(np.median(e)), 1),
            bins_orig={b: round(float(m.mean() * 100), 1) for b, m in
                       {"<8": e < 8, "8-16": (e >= 8) & (e < 16), "16-32": (e >= 16) & (e < 32),
                        "32-96": (e >= 32) & (e < 96), ">=96": e >= 96}.items()},
            small_orig=round(float((e < 32).mean() * 100), 1),
            bins_scaled={f"<8@{cfg['imgsz']}": round(float((es < 8).mean() * 100), 1),
                         f"<16@{cfg['imgsz']}": round(float((es < 16).mean() * 100), 1),
                         f"<32@{cfg['imgsz']}": round(float((es < 32).mean() * 100), 1)},
            rel_area_median_pct=round(float(np.median(ra) * 100), 4),
            rel_area_mean_pct=round(float(ra.mean() * 100), 4),
            cover_mean_pct=round(float(np.mean(cover) * 100), 2),
        )
        print(f"{ds}/{split} done", file=sys.stderr, flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
