"""Third kind of heat map: feature activation of the highest-resolution branch of the detection head. Only the data of the example images are stored; figures are drawn separately; no metrics.

Activation = mean over channels of the absolute value of the highest-resolution feature entering the head. Baseline: P3; P2 + no P5: the whole P2 map; DSHP: the sparse branch (non-zero only in the selected windows).
Feature scales differ between models, so only spatial distributions are compared, not absolute values; each image is normalised by its own upper quantile when drawn.
Example images are the same set chosen by heat_audit.py pick (ground truth only), identical for all models. FP32.

Usage:
    python tools/eval/feat_heat.py <best.pt> [...] --root datasets/VisDrone --split test --names names.txt --out runs/feat_heat
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.nn.modules.head import DSHPDetect


def capture(head, out: dict):
    """Wrap forward_head and record the activation of the highest-resolution feature; end2end heads call it twice, only the first call is used."""
    orig = head.forward_head

    def forward_head(x, *args, **kwargs):
        if "feat" not in out:
            act = x[0].abs().mean(1, keepdim=True)
            if isinstance(head, DSHPDetect):
                h, w = head.p2.shape[-2:]
                act = head._scatter_windows(act, 0.0).view(-1, 1, h, w)
            out["feat"] = act[0, 0].float().cpu().numpy()
        return orig(x, *args, **kwargs)

    head.forward_head = forward_head


def run(args):
    names = args.names.read_text(encoding="utf-8").split()
    for pt in args.weights:
        name = pt.parent.parent.name if pt.parent.name == "weights" else pt.stem
        save = args.out / name
        save.mkdir(parents=True, exist_ok=True)
        model = YOLO(pt).model.float().eval().to(args.device)
        head, stride = model.model[-1], int(model.stride.max())
        out = {}
        capture(head, out)
        torch.manual_seed(0)  # random-window inference also samples; fixed so the example images are reproducible
        letterbox = LetterBox((args.imgsz, args.imgsz), auto=True, stride=stride)
        for stem in names:
            ori = cv2.imread(str(next((args.root / "images" / args.split).glob(f"{stem}.*"))))  # AI-TOD uses png
            im = letterbox(image=ori)[..., ::-1].transpose(2, 0, 1).copy()
            out.clear()
            with torch.inference_mode():
                model(torch.from_numpy(im)[None].float().div(255).to(args.device))
            np.savez_compressed(save / f"{stem}.npz", feat=out["feat"].astype(np.float16), stride=int(head.stride[0]),
                                input_shape=np.array(im.shape[1:]), ori_shape=np.array(ori.shape[:2]))
        print(f"{name}: {len(names)} images, feature {out['feat'].shape}, stride {int(head.stride[0])}, "
              f"non-zero fraction {float((out['feat'] > 0).mean()):.3f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--names", type=Path, required=True, help="output of heat_audit.py pick")
    p.add_argument("--out", type=Path, default=Path("runs/feat_heat"))
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    run(p.parse_args())


if __name__ == "__main__":
    main()
