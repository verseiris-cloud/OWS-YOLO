# Raw outputs

Per-seed outputs behind the tables, figures and numbers of the manuscript, filed by what they measure. File contents are as
written by the runs, with paths normalised; reports generated during the runs keep their original wording, partly in Chinese.
`tools/paper_numbers/verify_tables.py --root results` recomputes the tables from these files, and
`docs/evidence/evidence_tables.csv` names the file behind every table cell (paths relative to this folder).

| Folder | Content | Used in |
|---|---|---|
| `main_tables/test_metrics/{vis,aitod,tt100k}/` | `metrics.json` of `tools/eval/tiny_metrics_report.py` per run and seed on the test sets (AP^tiny, NA-AP^tiny, DS-AP, DRR, AP by size) | Tables 2-5, 8, 9, 10(b,c); Figure 7 |
| `main_tables/test_eval_fp32/` | FP32 test evaluation (Ultralytics validator + faster-coco-eval), one CSV row per run | Tables 2-4, 8 |
| `main_tables/naap_scoring/` | NA-AP scoring with `tools/eval/na_matching.py`: `results/` per run (`json_point/` from saved predictions, `npz_point/` from the re-evaluation predictions), `boot/` bootstrap intervals | Tables 2, 4, 5, 9, 10(a) |
| `main_tables/gflops/` | GFLOPs and parameters of every model in one session (`gflops_uthop.json` feeds every GFLOPs and Params cell) | Tables 2, 5, 8, 9; Figure 7 |
| `reevaluation/` | FP32 re-evaluation with `tools/reeval/`: window coverage `gen_*.csv`, selector swaps `metrics/`, false-negative and heat reports, object-size statistics `sizes_*.json` | Tables 1, 9, 10(c), 11(a); Figures 8(a), 9 |
| `budget/per_image/` | per-image budget proportions (`validation.json`) and RTX 4090 timing of fixed and per-image budgets (`gpu/`) | Table 11(b); Section "Computational Cost and Measured Runtime" (text) |
| `budget/budget_corr/` | predicted and ground-truth occupied windows per image (seed 0) and their correlations | Figures 8(c), 12 |
| `budget/r_sweep_eval/`, `budget/r_sweep_pred/` | accuracy over the inference budget r (validator CSVs; tiny-metric `metrics.json` per run and r, thop GFLOPs) | Table 11(c); Figures 7, 8(b) |
| `latency/same_session/` | RTX 4090 latency of OWS-YOLO (three implementations), the same-width dense branch, YOLO26s and FBRT-YOLO-S in one session, two passes | Table 7(a) |
| `latency/cpu_budget/` | EPYC CPU latency with fixed and per-image budgets | Table 7(b) |
| `transfer/zero_shot/` | zero-shot transfer from VisDrone to UAVDT and TinyPerson: per-seed `metrics.json`, reports, `transfer_numbers.json` | Table 6 |
| `transfer/tinybenchmark/` | official TinyBenchmark evaluation at 640, 1280 and the training size | Table 6(b,c) |
| `transfer/finetune/` | UAVDT and TinyPerson fine-tuning (`uavdt/`, `tinyperson/`) and their evaluation (`eval/`) | Table 6 |
| `robustness/annotation_perturbation/` | ground-truth coordinates perturbed by U(-delta, delta) at evaluation time, three draws per delta | text (metric agreement and perturbation) |
| `window_size/` | window size 4 and 16 and the 16-pixel occupancy size limit, three seeds each | Section "Window Size and Occupancy Size Limit" (text) |
| `diagnostics/` | `error_analysis/` (recall by size, TIDE), `per_class_ap.json`, `heat_audit/` (windows, occupancy and feature responses), `miss_audit/` (false-negative attribution), `qual_examples/` (AI-TOD-v2 / TT100K-45 examples) | Figures 5, 6, 9, 10, 13-15 |
| `experiments/` | additional experiments (below) | see below |

Additional experiments:

| Folder | Experiment | Used in |
|---|---|---|
| `equal_gflops/` | dense branches at equal GFLOPs | Table 9; Figure 7 |
| `querydet/official/` | QueryDet with the official configuration, three seeds (`pred/`, `report.md`) | Table 5 |
| `querydet/train640/` | QueryDet retrained for 640-pixel inputs: accuracy, GFLOPs, latency | text (external detectors) |
| `aitod/scoring/` | AI-TOD-v2 scoring with the repository scorer | Tables 3, 5 |
| `aitod/diagnostics/` | AI-TOD-v2 diagnostics (`scored/` FP32 scoring, `diag/`) | Tables 3, 5, 10(c) |
| `aitod/controls/` | AI-TOD-v2 architecture controls (narrow dense P2, same-width dense branch) | text (dependence on the dataset) |
| `aitod/apm/` | lightweight stride-32 stage (`p5sem/`) and resampling of medium-object images (`resample/`) | text (dependence on the dataset, limitations) |
| `copypaste_distill/` | P5 distillation and copy-paste of large boxes on VisDrone (`scored/`, `boxcp/`) | text (limitations) |
| `r1_weights/` | weights trained at r=1 evaluated over r (`eval_*.csv`); tiny-object metrics of the r=1 weights at r=0.25 and of OWS-YOLO with the stride-4 branch disabled (r=0) (`budget_swap_metrics.json`) | text (window budgets) |
