"""CPU budget latency (Table 7(b)): fixed and per-image budgets of OWS-YOLO, YOLO26s and the narrow dense P2 branch in one process.
Same timing code as tools/latency/latency_budget.py; this file adds the model list of the CPU table (suite "budget7").

The main measurement synchronises only at the start and end of forward + NMS.
Separate diagnostic timings use an extra synchronisation and are not added to the main measurement.
"""
import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import ultralytics
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import nms

W = Path(os.environ.get('CPU_LATENCY_W', '$HOME/cpu_latency/w'))
RUNS = W
MODELS = {
    'OWS-YOLO': W / 'vis_y26s_dshp_nop5_w_coco_e100_b16_s0/weights/best.pt',
    'Same-width dense': RUNS / 'vis_y26s_dshp_nop5_w_dense_coco_e100_b16_s0/weights/best.pt',
    'YOLO26s': W / 'vis_y26s_coco_e100_b16_s0/weights/best.pt',
    'FBRT-YOLO-S': RUNS / 'vis_fbrt_s_coco_e100_b16_s0/weights/best.pt',
    'Narrow dense P2': W / 'vis_y26s_p2nop5_coco_e100_b16_s0/weights/best.pt',
}
CONF, IOU, MAX_DET = 0.25, 0.7, 500


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gpu_state():
    fields = 'name,uuid,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,power.limit,utilization.gpu,memory.used'
    r = subprocess.run(['nvidia-smi', '--query-gpu=' + fields, '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
    return dict(zip(fields.split(','), [s.strip() for s in r.stdout.strip().split(',')]))


def stats(values):
    return {**{f'p{q}': float(np.percentile(values, q)) for q in (50, 95, 99)}, 'mean': float(np.mean(values))}


def post(y):
    return nms.non_max_suppression(y, CONF, IOU, multi_label=True, max_det=MAX_DET)


def forbidden_fallback(*args, **kwargs):
    raise RuntimeError('Python TorchNMS fallback was called; benchmark invalid')


def budget_hook(head, cap):
    # Reuse the density projection already evaluated by DSHP: no second density pass.
    def choose(module, args, output):
        d = F.max_pool2d(output, head.win // 2).flatten(1)
        fraction = float((d.sigmoid() > 0.5).float().mean())
        head.r = min(next((r for r in (0.05, 0.1, 0.25, 0.5) if r >= fraction), 0.5), cap)
        head.budget_info = {'fraction': fraction, 'r': head.r, 'windows': d.shape[1], 'k': math.ceil(head.r*d.shape[1])}
    return choose


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1610)
    ap.add_argument('--passes', type=int, default=3)
    ap.add_argument('--blocks', type=int, default=12)
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--diagnostic-n', type=int, default=50)
    ap.add_argument('--suite', choices=['four', 'budget', 'budget7'], default='four')
    ap.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f'Refusing to overwrite {a.out}')
    dev = 'cuda:0' if a.device == 'cuda' else 'cpu'
    if a.device == 'cuda':
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    else:
        cores, seen = [], set()
        for cpu in sorted(os.sched_getaffinity(0)):
            topo = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
            key = ((topo/'physical_package_id').read_text(), (topo/'core_id').read_text())
            if key not in seen:
                seen.add(key); cores.append(cpu)
            if len(cores) == 4: break
        assert len(cores) == 4
        os.sched_setaffinity(0, cores)
    sync = torch.cuda.synchronize if a.device == 'cuda' else lambda: None
    selected = MODELS if a.suite == 'four' else {
        'OWS fixed r=0.25': MODELS['OWS-YOLO'],
        'OWS adaptive': MODELS['OWS-YOLO'],
        'OWS adaptive cap0.25': MODELS['OWS-YOLO'],
        'OWS fixed r=1': MODELS['OWS-YOLO'],
        'Same-width dense': MODELS['Same-width dense'],
    }
    if a.suite == 'budget7':
        selected['YOLO26s'] = MODELS['YOLO26s']
        selected['Narrow dense P2'] = MODELS['Narrow dense P2']
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    nms.TorchNMS.nms = staticmethod(forbidden_fallback)
    paths = sorted(p for p in Path('datasets/VisDrone/images/test').iterdir() if p.suffix.lower() in {'.jpg', '.png', '.jpeg'})[:a.n]
    assert len(paths) == a.n
    a.out.mkdir(parents=True)
    meta = {
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(), 'torch': torch.__version__, 'torchvision': torchvision.__version__,
        'ultralytics': ultralytics.__version__, 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
        'gpu_start': gpu_state(), 'script_sha256': sha(__file__),
        'nms_source': inspect.getfile(nms), 'nms_sha256': sha(inspect.getfile(nms)),
        'weights_sha256': {k: sha(v) for k, v in selected.items()},
        'device': dev, 'suite': a.suite, 'cpu_affinity': sorted(os.sched_getaffinity(0)),
        'cpu_model': next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),
        'budget_implementation': 'density output hook; reuse density projection; selection and host decision included in timer',
        'protocol': {'precision': 'FP32', 'tf32': False, 'fused': True, 'batch': 1, 'input': [640, 640],
                     'head': 'one-to-many', 'conf': CONF, 'iou': IOU, 'max_det': MAX_DET, 'multi_label': True,
                     'nms_backend': 'torchvision.ops.nms', 'python_fallback': 'raises RuntimeError',
                     'threads': 4, 'interop_threads': 1, 'images': len(paths), 'passes': a.passes,
                     'warmup_per_model': a.warmup, 'blocks': a.blocks, 'block_rewarm': 5,
                     'timed': 'forward + full postprocessing; synchronization at boundaries only',
                     'excluded': 'image loading, preprocessing, host-to-device transfer',
                     'diagnostic_images': min(a.diagnostic_n, len(paths))},
        'images_sha256': hashlib.sha256('\n'.join(p.name for p in paths).encode()).hexdigest(),
        'timing_order': [], 'telemetry': [], 'preflight': {},
    }
    nets = {}
    for k, path in selected.items():
        net = YOLO(path).model
        head = net.model[-1]
        if hasattr(head, 'end2end'):
            head.end2end = False
        if k.startswith('OWS'):
            head.r = 0.25
            head.rand = False
        if k == 'OWS fixed r=1': head.r = 1.0
        head.max_det = MAX_DET
        nets[k] = net.fuse(verbose=False).float().eval().to(dev)
        if 'adaptive' in k:
            cap = 0.25 if 'cap' in k else 0.5
            head.budget_handle = head.dens.register_forward_hook(budget_hook(head, cap))
    assert getattr(nets['Same-width dense'].model[-1], 'dense', False)
    lb = LetterBox((640, 640), auto=False)
    xs = [torch.from_numpy(np.ascontiguousarray(lb(image=cv2.imread(str(p)))[..., ::-1].transpose(2, 0, 1)))[None] for p in paths]

    def prepare(x):
        return x.to(dev).float().div_(255)

    def forward(net, x):
        y = net(x)
        return y[0] if isinstance(y, (list, tuple)) else y

    # Instrument the actual dispatched torchvision call outside timing, then restore.
    native_nms = torchvision.ops.nms
    for name, net in nets.items():
        calls = []
        def audited_nms(boxes, scores, threshold):
            calls.append({'device': str(boxes.device), 'dtype': str(boxes.dtype), 'candidates': len(boxes)})
            return native_nms(boxes, scores, threshold)
        torchvision.ops.nms = audited_nms
        try:
            y = forward(net, prepare(xs[0]))
            assert y.ndim == 3 and y.shape[1] == 14 and y.shape[-1] != 6, (name, y.shape)
            if 'adaptive' in name:
                head = net.model[-1]
                chosen = head.r
                head.budget_handle.remove()
                reference = forward(net, prepare(xs[0]))
                torch.testing.assert_close(y, reference, rtol=0, atol=0)
                head.budget_handle = head.dens.register_forward_hook(budget_hook(head, 0.25 if 'cap' in name else 0.5))
                meta.setdefault('budget_equivalence', {})[name] = {'r': chosen, 'max_difference': 0.0}
            det = post(y)
            sync()
        finally:
            torchvision.ops.nms = native_nms
        assert calls and all(x['device'] == dev for x in calls), (name, calls)
        meta['preflight'][name] = {'shape': list(y.shape), 'calls': calls, 'detections': len(det[0]),
                                    'params_fused': sum(p.numel() for p in net.parameters())}
        print('PREFLIGHT', name, meta['preflight'][name], flush=True)
    (a.out / 'meta.json').write_text(json.dumps(meta, indent=2))

    def run(net, x, split=False):
        x = prepare(x)
        sync()
        t0 = time.perf_counter_ns()
        y = forward(net, x)
        if split:
            sync()
            t1 = time.perf_counter_ns()
        post(y)
        sync()
        t2 = time.perf_counter_ns()
        return ((t1-t0)/1e6, (t2-t1)/1e6) if split else (t2-t0)/1e6

    for net in nets.values():
        for i in range(a.warmup): run(net, xs[i % len(xs)])
    all_stats = {k: [] for k in nets}
    bounds = np.linspace(0, len(xs), a.blocks+1, dtype=int)
    with (a.out / 'raw.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['round', 'block', 'model', 'image', 'total_ms', 'r', 'fraction', 'k', 'windows'])
        names = list(nets)
        for rnd in range(a.passes):
            times = {k: [] for k in names}
            for block in range(a.blocks):
                idx = (block+rnd) % len(names)
                order = names[idx:] + names[:idx]
                meta['timing_order'].append({'round': rnd, 'block': block, 'order': order})
                for name in order:
                    lo, hi = bounds[block:block+2]
                    for i in range(5): run(nets[name], xs[lo + i % (hi-lo)])
                    for i in range(lo, hi):
                        elapsed = run(nets[name], xs[i])
                        times[name].append(elapsed)
                        head = nets[name].model[-1]
                        bi = getattr(head, 'budget_info', {})
                        writer.writerow([rnd, block, name, paths[i].name, elapsed, bi.get('r', getattr(head,'r','')), bi.get('fraction',''), bi.get('k',''), bi.get('windows','')])
                f.flush()
                meta['telemetry'].append({'round': rnd, 'block': block, **gpu_state()})
                print(f'ROUND {rnd+1}/{a.passes} BLOCK {block+1}/{a.blocks}', flush=True)
            for name in names:
                all_stats[name].append(stats(times[name]))
            print('ROUND_MEANS', {k: round(v[-1]['mean'],3) for k,v in all_stats.items()}, flush=True)
    diagnostics = {}
    for name, net in nets.items():
        for i in range(10): run(net, xs[i % len(xs)])
        rows = [run(net, x, split=True) for x in xs[:a.diagnostic_n]]
        diagnostics[name] = {'forward': stats([x[0] for x in rows]), 'nms': stats([x[1] for x in rows]),
                             'raw_forward_nms_ms': rows}
    results = {}
    for name, rounds in all_stats.items():
        med = {s: statistics.median(r[s] for r in rounds) for s in rounds[0]}
        results[name] = {'rounds': rounds, 'median_of_rounds': med, 'fps': 1000/med['mean'],
                         'round_mean_range_ms': max(r['mean'] for r in rounds)-min(r['mean'] for r in rounds)}
    meta['gpu_end'] = gpu_state()
    meta['finished_utc'] = datetime.now(timezone.utc).isoformat()
    (a.out / 'meta.json').write_text(json.dumps(meta, indent=2))
    (a.out / 'summary.json').write_text(json.dumps({'meta': meta, 'models': results, 'diagnostic': diagnostics}, indent=2))
    print('COMPLETE', json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
