# OWS-YOLO: Occupancy-Guided Sparse High-Resolution Windows for Tiny Object Detection

Code, configurations, raw evaluation outputs and the number-to-evidence map for the manuscript
*OWS-YOLO: Occupancy-Guided Sparse High-Resolution Windows for Tiny Object Detection in UAV and Aerial Imagery*.

OWS-YOLO starts from YOLO26s, ends the backbone at stride 16 and adds a stride-4 branch that is computed only inside
the windows selected by an occupancy head (`W_s = 8` cells = 32x32 pixels, halo `h = 1`, budget `r = 0.25`).

> Names in the code: **`DSHP` / `DSHPDetect` is OSHP in the paper, and the "density head" (`self.dens`) is the occupancy
> head.** Run names of OWS-YOLO contain `dshp_nop5_w`. See `configs/models/MODEL_MAP.md`.

## Repository layout

| Path | Content |
|---|---|
| `third_party/ultralytics/` | Ultralytics 8.4.190 (commit `eac94916`) with the OWS-YOLO changes; AGPL-3.0 (upstream license) |
| `third_party/ultralytics-8.4.190_ows.patch` | the same changes as a patch against upstream (6 files, ~420 lines) |
| `configs/models/` | every model YAML used in the paper, plus `MODEL_MAP.md` (paper row -> YAML -> run name) |
| `configs/train/` | the `args.yaml` of every training run reported in the paper and `_summary.csv` |
| `configs/data/` | dataset YAMLs (VisDrone, AI-TOD-v2, TT100K-45, UAVDT, TinyPerson mappings) |
| `tools/eval/` | evaluation: `eval_test.py` (Ultralytics validator + faster-coco-eval), `tiny_metrics.py` / `tiny_metrics_report.py` (AP^tiny, NA-AP^tiny with delta, DS-AP, DRR, AP_s/m/l), `na_matching.py`, `score_and_bootstrap.py` (FP32 scorer + hierarchical bootstrap), TIDE, miss decomposition, window and response analysis (`heat_audit.py`, `feat_heat.py`), occupancy statistics |
| `tools/latency/` | GPU/CPU timing (`latency_budget.py`, `latency_profile.py`, `cpu_budget_latency.py`, Table 7), laptop timing (`fps_local.py`, `fps_cpu.py`), external detectors (`fps_pt.py`, `fps_ext.py`), budget sweep (`rsweep_fp32.py`), per-image budget proportions (`budget_summary.py`), GFLOPs and parameters (`gflops_params.py`) |
| `tools/reeval/` | FP32 re-evaluation: per-image predictions with swappable window selection (`gen_preds.py`), metrics (`reeval_metrics.py`), paired bootstrap (`boot_paired.py`) |
| `tools/transfer/` | zero-shot transfer and annotation perturbation: class mapping (`xds_conv.py`), TinyPerson conversion, ESOD masks, perturbed labels (`make_pert.py`), official TinyBenchmark evaluation |
| `tools/paper_numbers/verify_tables.py` | recomputes every table cell of the manuscript from the raw outputs |
| `results/` | raw per-seed outputs used by the paper (metrics.json, *_report.json, latency summaries), filed by table and experiment; indexed in `results/README.md` |
| `docs/evidence/` | `evidence_tables.csv` (one row per table cell), `evidence_pointers.csv` (figures and table-level sources), see its README |

Weights (three seeds per model) and prediction files are too large for git and are distributed separately
(GitHub Release `v1.0`; see `docs/weights.md`).

## Installation

```bash
conda create -n ows python=3.12 -y && conda activate ows
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e third_party/ultralytics
pip install ultralytics-thop==2.2.3 faster-coco-eval==1.8.0 scipy
```

Tested with Python 3.12, PyTorch 2.11.0 + CUDA 12.8, RTX 4090.

## Data

Datasets are not redistributed (each has its own license):
VisDrone2019-DET (downloaded by Ultralytics `VisDrone.yaml`), AI-TOD-v2 (`tools/data/convert_aitod.py`), TT100K-45
(`tools/data/convert_tt100k.py`; held-out split lists in `configs/data/splits/TT100K-45/`), UAVDT (`tools/data/convert_uavdt.py`)
and TinyPerson (`tools/transfer/tp_convert.py`).

## Training

```bash
# OWS-YOLO on VisDrone, seed 0 (paper recipe; MuSGD and lr 0.01 are selected by optimizer=auto for >10k iterations)
yolo detect train model=configs/models/yolo26-dshp-nop5-w.yaml data=VisDrone.yaml pretrained=yolo26s.pt \
     epochs=100 imgsz=640 batch=16 seed=0 deterministic=True name=vis_y26s_dshp_nop5_w_coco_e100_b16_s0
```

The exact arguments of every run are in `configs/train/<run>.yaml`.

## Evaluation and GFLOPs (quick check)

Run from the repository root after the installation above. Paths in the commands are relative to the repository root.

**1. Evaluate released OWS-YOLO weights on VisDrone test-dev**

```bash
# weights of OWS-YOLO on VisDrone (three seeds) from the GitHub Release
REL=https://github.com/verseiris-cloud/OWS-YOLO/releases/download/v1.0
curl -L -o weights_ows_vis.zip $REL/weights_vis_y26s_dshp_nop5_w_coco_e100_b16.zip
unzip -o weights_ows_vis.zip -d weights/
mkdir -p runs/vis_y26s_dshp_nop5_w_coco_e100_b16_s0/weights
cp weights/vis_y26s_dshp_nop5_w_coco_e100_b16_s0.pt runs/vis_y26s_dshp_nop5_w_coco_e100_b16_s0/weights/best.pt
# VisDrone2019-DET is downloaded and converted by Ultralytics (VisDrone.yaml) on first use, into datasets/VisDrone
yolo settings datasets_dir=$(pwd)/datasets
python tools/eval/eval_test.py visdrone runs/vis_y26s_dshp_nop5_w_coco_e100_b16_s0 --out results/quick_eval.csv
```

Expected for seed 0 (`results/quick_eval.csv`): mAP50-95 = 0.2079 (Ultralytics validator) and COCO AP = 0.2103
(faster-coco-eval, maxDets 500); the paper reports the mean over seeds 0-2 in Table 2. `eval_test.py` runs the validator
in FP16, so the last digits depend on GPU and driver: a clean run on an RTX 4090 (torch 2.11.0+cu128) gave 0.2066 and 0.2090.
The FP32 scorer behind the paper tables, `tools/eval/score_and_bootstrap.py`, reproduced NA-AP^tiny and DRR
of all 14 VisDrone groups of Tables 2, 8 and 9 to within 0.03 points on the same GPU.
The tiny-object metrics (AP^tiny, NA-AP^tiny, DS-AP, DRR) are computed from saved predictions with
`python tools/eval/tiny_metrics_report.py --data datasets/VisDrone --split test --pred-root <dir with <run>/predictions.json> --max-dets 500 --deltas 1.0`.

**2. GFLOPs and parameters (CPU is enough)**

```bash
python tools/latency/gflops_params.py --out results/gflops_thop.json
```

Expected (`results/gflops_thop.json`, `models.visdrone["yolo26s-dshp-nop5-w.yaml"]`): `thop_gflops` 20.599 and `params_m` 2.766,
the 20.60 GFLOPs and 2.77 M of the paper (ultralytics-thop 2.2.3, 640 x 640, fused, r = 0.25).
All rows of the paper's GFLOPs/Params columns come from the same file (`results/main_tables/gflops/gflops_uthop.json`).

Other evaluation entry points: `tools/eval/eval_test.py` also covers AI-TOD-v2 (`aitod`, imgsz 800, max_det 1500) and TT100K-45 (`tt100k`).

**Path conventions.** `configs/train/*.yaml` are the recorded training arguments with paths made relative to the project root
(`weights/`, `datasets/`, `runs/detect/`). Files under `results/` keep their original content with paths normalised; they are
filed by table and experiment, see `results/README.md`.

## Reproducing the paper tables from the raw outputs

```bash
python tools/paper_numbers/verify_tables.py --cells docs/evidence/paper_cells.csv --root results \
       --metrics-list docs/evidence/metrics_files.txt --eval-list docs/evidence/eval_files.txt \
       --uni-list docs/evidence/uni_files.txt --out docs/evidence/evidence_tables.csv
```

`docs/evidence/paper_cells.csv` holds the 1162 numeric table cells as printed in the manuscript (table label, row, column, value);
the manuscript source is not part of the repository. For a check against the manuscript itself, put its `main.tex` at
`paper/main.tex` and run the same command with `--tex paper/main.tex` in place of `--cells docs/evidence/paper_cells.csv`; the output is the same.
Result: 1059 cells reproduced exactly, 4 off in the last digit, none unreproduced, 99 traced at table level (see `docs/evidence/README.md`).

## License

The OWS-YOLO additions are released under the same AGPL-3.0 license as Ultralytics (see `LICENSE`).
