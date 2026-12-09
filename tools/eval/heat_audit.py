"""Quantitative evidence beyond the ablations: how accurate the occupancy-based window selection is (selection quality), and whether detection responses concentrate on tiny objects (response concentration).

1. Selection quality: rank of the window containing each ground-truth centre in the occupancy score (0 = first). Window recall at budget r = fraction of ground truths with rank < r; uniform random selection always gives r.
2. Response concentration: the heat map takes the highest class score of each anchor, maps every level to the stride-4 grid by nearest neighbour and takes the cell-wise maximum; same protocol for all models.
   EPG = heat inside tiny-object boxes / heat of the whole image; Lift = EPG / area fraction of those boxes (1 means the same as a uniform distribution);
   AUROC = probability that a random tiny-object cell scores higher than a random background cell (outside all ground-truth boxes); peak = highest score inside each ground-truth box.
   The letterbox padding is excluded. Tiny objects as in tiny_metrics (original sqrt(area) < 16).

Same pipeline as yolo val (one-to-many head + NMS); mAP is used to check weights and protocol. test is only reported, never used for model selection.
Metrics are computed on all test images. Example images are chosen by pick from the ground truth only (fixed quantiles of the tiny-object count), without looking at model outputs; all models use the same images.

Usage:
    python tools/eval/heat_audit.py pick --root datasets/VisDrone --split test --n 8 > names.txt
    python tools/eval/heat_audit.py run <best.pt> [...] --data VisDrone.yaml --split test --out runs/heat_audit --save-names names.txt
    python tools/eval/heat_audit.py report runs/heat_audit --split test
"""

import argparse
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from coco_eval import build_gt  # noqa: E402
from miss_audit import CAP, AuditValidator, patch_head  # noqa: E402
from tiny_metrics import SIZE_BINS  # noqa: E402

from ultralytics import YOLO
from ultralytics.nn.modules.head import DSHPDetect
from ultralytics.utils import ops

TINY = SIZE_BINS["tiny"][1]
BUDGETS = (0.05, 0.1, 0.15, 0.25, 0.5)
LOGIT_MIN, LOGIT_MAX, NBINS = -21.0, 14.0, 1024  # sigmoid(-20) is the fixed empty prediction of P2 outside windows


def box_cells(box: np.ndarray, gh: int, gw: int) -> tuple[int, int, int, int]:
    """Range (y0, y1, x0, x1) of stride-4 grid cells whose centres lie inside the box; for boxes smaller than one cell, the cell of the centre."""
    x0, y0, x1, y1 = box / 4
    ix0, ix1 = int(np.ceil(x0 - 0.5)), int(np.floor(x1 - 0.5)) + 1
    iy0, iy1 = int(np.ceil(y0 - 0.5)), int(np.floor(y1 - 0.5)) + 1
    if ix1 <= ix0:
        ix0 = int((x0 + x1) / 2)
        ix1 = ix0 + 1
    if iy1 <= iy0:
        iy0 = int((y0 + y1) / 2)
        iy1 = iy0 + 1
    return max(iy0, 0), min(iy1, gh), max(ix0, 0), min(ix1, gw)


def score_heat(raw: torch.Tensor, strides: list[int], h: int, w: int) -> torch.Tensor:
    """raw (N, nc): pre-NMS class scores of all levels in sequence -> heat map (h/4, w/4) with the cell-wise maximum over levels on the stride-4 grid."""
    sc, i, out = raw.amax(1), 0, None
    gh, gw = h // 4, w // 4
    for s in strides:
        lh, lw = h // s, w // s
        m = F.interpolate(sc[i : i + lh * lw].view(1, 1, lh, lw), size=(gh, gw), mode="nearest")[0, 0]
        out = m if out is None else out.maximum(m)
        i += lh * lw
    assert i == len(sc), f"anchor count {len(sc)} does not match strides {strides} and input {h}x{w}"
    return out


def histogram(x: torch.Tensor) -> np.ndarray:
    """Logit histogram of scores, accumulated to compute AUROC."""
    logit = torch.logit(x.clamp(1e-9, 1 - 1e-6))
    return torch.histc(logit, NBINS, LOGIT_MIN, LOGIT_MAX).cpu().numpy().astype(np.int64)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a positive scores higher than a negative (ties count one half)."""
    below = np.concatenate(([0], np.cumsum(neg)[:-1]))
    return float((pos * (below + neg / 2)).sum() / max(pos.sum() * neg.sum(), 1))


class HeatValidator(AuditValidator):
    """Detection validator: additionally records the window rank and in-box peak of each ground truth and the response concentration of each image."""

    strides, save_names, heat_dir = (), set(), None

    def init_metrics(self, model):
        super().init_metrics(model)
        self.hist_t, self.hist_b = np.zeros(NBINS, np.int64), np.zeros(NBINS, np.int64)

    def update_metrics(self, preds, batch):
        self.files = batch["im_file"]
        super().update_metrics(preds, batch)

    def audit(self, si: int, pred: dict, pb: dict):
        gt = pb["bboxes"].float()
        h, w = (int(x) for x in pb["imgsz"])
        heat = score_heat(self.raw[si, 4:].T, self.strides, h, w)
        gh, gw = heat.shape
        (gain, _), (padw, padh) = pb["ratio_pad"]
        oh, ow = pb["ori_shape"][:2]
        valid = torch.zeros_like(heat, dtype=torch.bool)
        valid[int(padh // 4) : int(np.ceil((padh + oh * gain) / 4)), int(padw // 4) : int(np.ceil((padw + ow * gain) / 4))] = True
        stem = Path(self.files[si]).stem
        self.maybe_save(stem, si, heat, gt, pb)
        if not len(gt):
            return

        ori = ops.scale_boxes(pb["imgsz"], gt.clone(), pb["ori_shape"], ratio_pad=pb["ratio_pad"]).cpu().numpy()
        size = np.sqrt(np.maximum(ori[:, 2] - ori[:, 0], 1e-6) * np.maximum(ori[:, 3] - ori[:, 1], 1e-6))
        boxes = gt.cpu().numpy()
        in_gt, in_tiny = torch.zeros_like(valid), torch.zeros_like(valid)
        peak = np.zeros(len(boxes))
        for i, b in enumerate(boxes):
            y0, y1, x0, x1 = box_cells(b, gh, gw)
            if y1 <= y0 or x1 <= x0:
                continue
            peak[i] = float(heat[y0:y1, x0:x1].max())
            in_gt[y0:y1, x0:x1] = True
            if size[i] < TINY:
                in_tiny[y0:y1, x0:x1] = True
        in_tiny &= valid
        bg = valid & ~in_gt

        rank, in_win = np.full(len(boxes), np.nan), np.ones(len(boxes), bool)
        if CAP:  # window of the ground-truth centre, same algorithm as miss_audit.audit
            s = CAP["win"] * CAP["stride"]
            cx, cy = ((gt[:, 0] + gt[:, 2]) / 2 / s).long(), ((gt[:, 1] + gt[:, 3]) / 2 / s).long()
            idx = cy.clamp(0, CAP["gh"] - 1) * CAP["gw"] + cx.clamp(0, CAP["gw"] - 1)
            dens = CAP["density"][si]
            rank = ((dens[None] > dens[idx][:, None]).sum(1).float() / dens.numel()).cpu().numpy()
            in_win = torch.isin(idx, CAP["windows"][si]).cpu().numpy()
        for k, v in {"size": size, "rank": rank, "in_win": in_win, "peak": peak}.items():
            self.rows[k].append(v)

        if in_tiny.any() and bg.any():
            total = float(heat[valid].sum())
            epg, frac = float(heat[in_tiny].sum()) / max(total, 1e-12), float(in_tiny.sum()) / float(valid.sum())
            self.rows["epg"].append(np.array([epg]))
            self.rows["lift"].append(np.array([epg / max(frac, 1e-12)]))
            self.hist_t += histogram(heat[in_tiny])
            self.hist_b += histogram(heat[bg])

    def maybe_save(self, stem: str, si: int, heat: torch.Tensor, gt: torch.Tensor, pb: dict):
        """Example images: store heat, occupancy and selected windows for drawing."""
        if stem not in self.save_names:
            return
        extra = {}
        if CAP:
            extra = {"density": CAP["density"][si].float().cpu().numpy(), "windows": CAP["windows"][si].cpu().numpy(),
                     "gh": CAP["gh"], "gw": CAP["gw"], "win": CAP["win"], "stride": CAP["stride"]}
        (gain, _), (padw, padh) = pb["ratio_pad"]
        np.savez_compressed(self.heat_dir / f"{stem}.npz", heat=heat.float().cpu().numpy().astype(np.float16),
                            gt=gt.cpu().numpy(), gain=gain, pad=np.array([padw, padh]), ori_shape=np.array(pb["ori_shape"]), **extra)


def patch_density():
    """Windows are recorded by miss_audit.patch_head; here the occupancy scores are recorded as well (they are also cleared at the end of forward)."""
    patch_head()
    orig = DSHPDetect._gather_windows

    def gather(self, x):
        CAP["density"] = self.density.detach().clone()
        return orig(self, x)

    DSHPDetect._gather_windows = gather


def run(args):
    patch_density()
    args.out.mkdir(parents=True, exist_ok=True)
    names = set(args.save_names.read_text(encoding="utf-8").split()) if args.save_names else set()
    for pt in args.weights:
        name = pt.parent.parent.name if pt.parent.name == "weights" else pt.stem
        path = args.out / f"{name}_{args.split}.npz"
        if path.exists():
            print(f"skip {path.name} (exists)", flush=True)
            continue
        model = YOLO(pt)
        head = model.model.model[-1]
        HeatValidator.strides = [int(s) for s in head.stride]
        HeatValidator.save_names, HeatValidator.heat_dir = names, args.out / "examples" / name
        HeatValidator.heat_dir.mkdir(parents=True, exist_ok=True)
        m = model.val(validator=HeatValidator, data=args.data, split=args.split, imgsz=args.imgsz, batch=args.batch,
                      max_det=args.max_det, half=args.device != "cpu", device=args.device, plots=False, verbose=False,
                      project=str(args.out / "val"), name=path.stem, exist_ok=True)
        v = AuditValidator.last
        arr = {k: np.concatenate(x) for k, x in v.rows.items()}
        np.savez_compressed(path, **arr, hist_t=v.hist_t, hist_b=v.hist_b, map50=m.box.map50, map=m.box.map,
                            dshp=isinstance(head, DSHPDetect))
        print(f"{path.name}: {len(arr['size'])} ground truths, mAP50 {m.box.map50:.4f} / mAP50-95 {m.box.map:.4f}, "
              f"AUROC {auroc(v.hist_t, v.hist_b):.4f}, Lift {np.mean(arr['lift']):.2f}", flush=True)


def fmt(xs: list[float], f: str = ".3f") -> str:
    return f"{st.mean(xs):{f}}±{st.stdev(xs):{f}}" if len(xs) > 1 else f"{xs[0]:{f}}"


def report(args):
    groups = defaultdict(list)
    for f in sorted(args.out.glob(f"*_{args.split}.npz")):
        groups[re.sub(r"_s\d_" + args.split + "$", "", f.stem)].append(f)
    data = {k: [np.load(f) for f in fs] for k, fs in groups.items()}

    print(f"\n### Response concentration ({args.split}, tiny objects: original sqrt(area) < {TINY})\n")
    print("| model | seeds | mAP50-95 | EPG | Lift | AUROC | peak (mean over tiny GT) |")
    print("|---|---|---|---|---|---|---|")
    for name, ds in data.items():
        tiny = [d["size"] < TINY for d in ds]
        print(f"| {name} | {len(ds)} | {fmt([float(d['map']) for d in ds], '.4f')} | {fmt([float(d['epg'].mean()) for d in ds], '.4f')} | "
              f"{fmt([float(d['lift'].mean()) for d in ds], '.2f')} | {fmt([auroc(d['hist_t'], d['hist_b']) for d in ds], '.4f')} | "
              f"{fmt([float(d['peak'][m].mean()) for d, m in zip(ds, tiny)], '.4f')} |")

    print(f"\n### Selection quality (window recall %; uniform random selection always equals r)\n")
    bins = {k: SIZE_BINS[k] for k in ("tiny", "vt", "t", "s", "m")}
    print("| model | bin | ground truths | " + " | ".join(f"r={r:g}" for r in BUDGETS) + " | actual coverage |")
    print("|---|---|---|" + "---|" * len(BUDGETS) + "---|")
    for name, ds in data.items():
        if not bool(ds[0]["dshp"]):
            continue
        for lbl, (lo, hi) in bins.items():
            masks = [(d["size"] >= lo) & (d["size"] < hi) for d in ds]
            cells = [fmt([float((d["rank"][m] < r).mean() * 100) for d, m in zip(ds, masks)], ".1f") for r in BUDGETS]
            cover = fmt([float(d["in_win"][m].mean() * 100) for d, m in zip(ds, masks)], ".1f")
            print(f"| {name} | {lbl} | {int(masks[0].sum())} | " + " | ".join(cells) + f" | {cover} |")


def pick(args):
    """Sort images by tiny-object count and take those at fixed quantiles; ground truth only, no model outputs."""
    gt, _ = build_gt(args.root, args.split)
    count = defaultdict(int)
    for a in gt["annotations"]:
        count[a["image_id"]] += a["area"] < TINY**2
    imgs = sorted((im for im in gt["images"] if count[im["id"]] > 0), key=lambda im: (count[im["id"]], im["file_name"]))
    for q in np.linspace(0.3, 0.97, args.n):
        print(Path(imgs[int(q * (len(imgs) - 1))]["file_name"]).stem)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("weights", nargs="+", type=Path)
    a.add_argument("--out", type=Path, default=Path("runs/heat_audit"))
    a.add_argument("--data", default="VisDrone.yaml")
    a.add_argument("--split", default="test", choices=["val", "test"])
    a.add_argument("--imgsz", type=int, default=640)
    a.add_argument("--max-det", type=int, default=500)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--device", default="0")
    a.add_argument("--save-names", type=Path, help="output file of pick: heat and windows are stored for these images, for drawing")
    b = sub.add_parser("report")
    b.add_argument("out", type=Path)
    b.add_argument("--split", default="test", choices=["val", "test"])
    c = sub.add_parser("pick")
    c.add_argument("--root", type=Path, required=True)
    c.add_argument("--split", default="test")
    c.add_argument("--n", type=int, default=8)
    args = p.parse_args()
    {"run": run, "report": report, "pick": pick}[args.cmd](args)


if __name__ == "__main__":
    main()
