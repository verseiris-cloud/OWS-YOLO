"""Common statistics of the three datasets: images, instances, instances per class, object-size distribution (original pixels + at the training input size), relative area.
Reads the YOLO labels (those used in training); image sizes from the file headers via PIL. Writes JSON to argv[1]."""
import json, os, random, sys, zipfile
from collections import Counter, defaultdict
import numpy as np
from PIL import Image

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "datasets")
OUT = sys.argv[1]

NAMES = {
    "VisDrone": ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"],
    "AI-TOD-v2": ["airplane", "bridge", "storage-tank", "ship", "swimming-pool", "vehicle", "person", "wind-mill"],
    "UAVDT": ["car", "truck", "bus"],
}
IMGSZ = {"VisDrone": 640, "AI-TOD-v2": 800, "UAVDT": 640}


def img_list_dir(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith((".jpg", ".png")))


def img_list_txt(ds, txt):
    base = os.path.join(ROOT, ds)
    out = []
    for line in open(os.path.join(base, txt), encoding="utf-8"):
        line = line.strip()
        if line:
            p = line if os.path.isabs(line) else os.path.normpath(os.path.join(base, line))
            out.append(p)
    return out


def label_path(p):
    a, b = p.rsplit(os.sep + "images" + os.sep, 1)
    return os.path.join(a, "labels", os.path.splitext(b)[0] + ".txt")


size_cache = {}


def img_size(ds, p):
    if ds == "AI-TOD-v2":
        return 800, 800
    if ds == "UAVDT":
        seq = os.path.basename(p).split("_")[0]
        if seq not in size_cache:
            with Image.open(p) as im:
                size_cache[seq] = im.size
        return size_cache[seq]
    with Image.open(p) as im:
        return im.size


def stats(ds, imgs):
    nc = len(NAMES[ds])
    cls_cnt = Counter()
    s_orig, s_in, ratio, rel10, per_img = [], [], [], [], []
    empty = 0
    shapes = Counter()
    for p in imgs:
        W, H = img_size(ds, p)
        shapes[(W, H)] += 1
        lp = label_path(p)
        rows = []
        if os.path.exists(lp):
            for line in open(lp):
                v = line.split()
                if len(v) >= 5:
                    rows.append([float(x) for x in v[:5]])
        per_img.append(len(rows))
        if not rows:
            empty += 1
            continue
        a = np.array(rows)
        cls_cnt.update(a[:, 0].astype(int).tolist())
        w, h = a[:, 3] * W, a[:, 4] * H
        s = np.sqrt(w * h)
        s_orig.append(s)
        s_in.append(s * IMGSZ[ds] / max(W, H))
        ratio.append(a[:, 3] * a[:, 4])
        rel10.append((a[:, 3] < 0.1) & (a[:, 4] < 0.1))
    s_orig, s_in, ratio, rel10 = (np.concatenate(x) for x in (s_orig, s_in, ratio, rel10))
    n = len(s_orig)
    per_img = np.array(per_img)

    def tiers(s):
        return {
            "<8": float((s < 8).mean()), "8-16": float(((s >= 8) & (s < 16)).mean()),
            "16-32": float(((s >= 16) & (s < 32)).mean()), "32-96": float(((s >= 32) & (s < 96)).mean()),
            ">=96": float((s >= 96).mean()), "<32(COCO small)": float((s < 32).mean()),
            "mean": float(s.mean()), "median": float(np.median(s)),
        }

    return {
        "images": len(imgs), "empty_images": empty, "instances": int(n),
        "inst_per_img_mean": float(per_img.mean()), "inst_per_img_max": int(per_img.max()),
        "classes": {NAMES[ds][k]: int(cls_cnt.get(k, 0)) for k in range(nc)},
        "shapes_top": [[f"{w}x{h}", c] for (w, h), c in shapes.most_common(6)], "n_shapes": len(shapes),
        "size_orig": tiers(s_orig), "size_input": tiers(s_in), "imgsz": IMGSZ[ds],
        "area_ratio": {
            "mean_%": float(ratio.mean() * 100), "median_%": float(np.median(ratio) * 100),
            "<0.12%": float((ratio < 0.0012).mean()), "<1%": float((ratio < 0.01).mean()),
            "w<0.1W&h<0.1H": float(rel10.mean()),
        },
    }


res = {}
V = os.path.join(ROOT, "VisDrone", "images")
for sp in ["train", "val", "test"]:
    res[f"VisDrone/{sp}"] = stats("VisDrone", img_list_dir(os.path.join(V, sp)))
    print("done", sp, flush=True)

A = os.path.join(ROOT, "AI-TOD-v2", "images")
for sp in ["train", "val", "test"]:
    imgs = img_list_dir(os.path.join(A, sp))
    for p in random.Random(0).sample(imgs, 300):  # check 800x800
        with Image.open(p) as im:
            assert im.size == (800, 800), (p, im.size)
    res[f"AI-TOD-v2/{sp}"] = stats("AI-TOD-v2", imgs)
    print("done aitod", sp, flush=True)

U = os.path.join(ROOT, "UAVDT", "images")
res["UAVDT/train_full"] = stats("UAVDT", img_list_dir(os.path.join(U, "train")))
res["UAVDT/test_full"] = stats("UAVDT", img_list_dir(os.path.join(U, "test")))
for name, txt in [("train_s3", "train_s3.txt"), ("train_s3_ho", "train_s3_ho.txt"), ("val_ho", "val_ho.txt"), ("test_s10", "test_s10.txt")]:
    res[f"UAVDT/{name}"] = stats("UAVDT", img_list_txt("UAVDT", txt))
res["UAVDT/seq_sizes"] = {k: f"{w}x{h}" for k, (w, h) in sorted(size_cache.items())}
res["UAVDT/n_seq"] = {
    sp: len({os.path.basename(p).split("_")[0] for p in img_list_dir(os.path.join(U, sp))}) for sp in ["train", "test"]
}

# UAVDT ignore regions
for sp in ["train", "test"]:
    ign = json.load(open(os.path.join(ROOT, "UAVDT", f"ignore_{sp}.json")))
    fr = []
    for f, boxes in ign.items():
        W, H = (960, 540) if f.startswith("M0901") else (1024, 540)
        fr.append(min(1.0, sum(w * h for x, y, w, h in boxes) / (W * H)))
    fr = np.array(fr)
    res[f"UAVDT/ignore_{sp}"] = {"frames": len(fr), "area_mean_%": float(fr.mean() * 100), "area_median_%": float(np.median(fr) * 100)}

# ignore regions (class 0) and others (class 11) of the original VisDrone annotations, which Ultralytics drops
for sp, z in [("train", "VisDrone2019-DET-train.zip"), ("val", "VisDrone2019-DET-val.zip"), ("test", "VisDrone2019-DET-test-dev.zip")]:
    cnt = Counter()
    with zipfile.ZipFile(os.path.join(ROOT, "VisDrone", z)) as zf:
        for n in zf.namelist():
            if "/annotations/" in n and n.endswith(".txt"):
                for line in zf.read(n).decode().splitlines():
                    v = line.strip().rstrip(",").split(",")
                    if len(v) >= 6:
                        cnt[int(v[5])] += 1
    res[f"VisDrone/raw_{sp}"] = {"ignored(0)": cnt[0], "others(11)": cnt[11], "kept(1-10)": sum(cnt[k] for k in range(1, 11))}

json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok")
