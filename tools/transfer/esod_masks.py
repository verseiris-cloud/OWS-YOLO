# the ESOD data loader needs one masks/*.npz per image (at test time use_gt=False; the masks only enter its own segmentation metric, not the detection boxes).
# Generated for the test set of the target dataset following mask() of esod_data.py in the ESOD repository (cr=False); directories are symlinked, the original dataset is not written.
# Usage: <esod venv python> esod_masks.py <dataset root> <output directory>   e.g. datasets/UAVDT esod_data/uavdt
import os, sys, math, cv2, numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.environ.get('ESOD_ROOT', 'esod')]
from utils.general import gaussian2D

src, O = Path(sys.argv[1]), Path(sys.argv[2])


def mask(lb, h, w):
    area_min = 4 * 4 * 100; m = np.zeros((h, w), dtype=np.float16); wt = np.ones_like(m)
    L = np.loadtxt(lb, delimiter=' ').reshape(-1, 5) if lb.exists() and lb.stat().st_size else np.zeros((0, 5))
    c, xc, yc, bw, bh = L.T
    x1 = ((xc - bw / 2) * w).astype(np.int32).clip(0); y1 = ((yc - bh / 2) * h).astype(np.int32).clip(0)
    x2 = np.ceil((xc + bw / 2) * w).astype(np.int32).clip(0, w); y2 = np.ceil((yc + bh / 2) * h).astype(np.int32).clip(0, h)
    for i in range(len(L)):
        a, b = y2[i] - y1[i], x2[i] - x1[i]
        if a <= 0 or b <= 0: continue
        g = gaussian2D((a, b), sigma=None, thresh=0.5).astype(m.dtype); q = m[y1[i]:y2[i], x1[i]:x2[i]]; np.maximum(q, g, out=q)
        area = b * a / (w * h) * (1920 * 1080); r = max(area_min / area, 1.) ** 2
        qw = wt[y1[i]:y2[i], x1[i]:x2[i]]; cw = (g > 0).astype(m.dtype) * (math.log(r) + 1.); np.maximum(qw, cw, out=qw)
    return np.stack((m, wt), -1)


def one(p):
    out = O / 'masks' / 'test' / (p.stem + '.npz')
    if not out.exists():
        im = cv2.imread(str(p)); h, w = im.shape[:2]
        np.savez_compressed(out, m=mask(src / 'labels' / 'test' / (p.stem + '.txt'), h, w))
    return str(O / 'images' / 'test' / p.name)


if __name__ == '__main__':
    for d in ('images', 'labels'):
        (O / d).mkdir(parents=True, exist_ok=True)
        if not (O / d / 'test').exists(): os.symlink(src / d / 'test', O / d / 'test')  # real directory + symlinked sub-directory: label caches are written under O and do not clash with Ultralytics
    (O / 'masks' / 'test').mkdir(parents=True, exist_ok=True)
    ps = sorted(p for p in (src / 'images' / 'test').iterdir() if p.suffix.lower() in ('.jpg', '.png'))
    with ProcessPoolExecutor(32) as ex: lst = list(ex.map(one, ps, chunksize=64))
    (O / 'test.txt').write_text('\n'.join(lst))
    print('images', len(lst), 'masks', sum(f.stat().st_size for f in (O / 'masks').rglob('*.npz')) // 2**20, 'MB', flush=True)
