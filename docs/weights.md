# Weights and prediction files

Not stored in git (size). They are attached to the GitHub Release `v1.0`
(https://github.com/verseiris-cloud/OWS-YOLO/releases/tag/v1.0), one zip per model and dataset, each holding the
`best.pt` of seeds 0-2 renamed to `<run>.pt` (run names as in `configs/train/`).

- SHA-256 of every zip: `SHA256SUMS_assets.txt`; SHA-256 of every `.pt` inside: `SHA256SUMS_weights.txt` (both attached to the Release).
- Coverage: YOLOv8s / v10s / 11s / 12s / 26s and OWS-YOLO on VisDrone, AI-TOD-v2 and TT100K-45 (Tables 2-4), and the VisDrone
  controls and plug-ins of Tables 5, 6(a), 8-10 and the window-size section (dense branches, narrow dense P2, narrow window branch, random windows,
  W_s = 4 / 16, 16-pixel occupancy size limit, halo h = 2, IoU-aware branch, OSHP plug-ins, YOLO26s + dense P2, FBRT-YOLO-S).
  105 weights, about 1.4 GB.
- The training arguments stored in each checkpoint (`train_args`) use the same relative paths as `configs/train/`
  (`datasets/`, `weights/`, `runs/detect/`, `third_party/ultralytics`); all tensors are those of the trained checkpoints.
- A few tools and fine-tuning configs load checkpoints by short names (`ckpt/<name>.pt` or `--ckpt-dir`): `vis_ows_s{0,1,2}` =
  `vis_y26s_dshp_nop5_w_coco_e100_b16_s{0,1,2}`, `vis_y26s_s{0,1,2}` = `vis_y26s_coco_e100_b16_s{0,1,2}`, `vis_dense_w_s0` =
  `vis_y26s_dshp_nop5_w_dense_coco_e100_b16_s0`, `vis_fbrt_s0` = `vis_fbrt_s_coco_e100_b16_s0`, `vis_ws4_s0` / `vis_ws16_s0` =
  `vis_y26s_dshp_nop5_w_ws4/ws16_coco_e100_b16_s0`, `aitod_ows_s0` / `tt100k_ows_s0` = `aitod/tt100k_y26s_dshp_nop5_w_coco_e150_b16_s0`;
  copy or link the released file under that name.
- Not in the Release (available on request): RT-DETR-l, TPH-YOLOv5, ESOD and QueryDet weights.
- Prediction exports (`<run>/predictions.json`, VisDrone test-dev, FP32, max_det 500) for the main tables are attached as
  `predictions_<group>.zip` (14 zips, 42 runs, about 0.54 GB; SHA-256 in `SHA256SUMS_predictions.txt`): every model of Tables 2, 8(b)
  and the top of Table 9. Table 7 reports latency and has no predictions; the inference-selector swaps at the bottom of Table 9 are regenerated from the
  released OWS-YOLO and random-window weights with `tools/reeval/gen_preds.py --select random|p3cls|oracle`. The other prediction files (about 10 GB in total) are available on request.
  Re-score them with `python tools/eval/tiny_metrics_report.py --data datasets/VisDrone --split test --pred-root <unzipped dir> --max-dets 500 --deltas 1.0`.

| Prediction asset | Runs | Size |
|---|---|---|
| `predictions_vis_fbrt_s_coco_e100_b16.zip` | vis_fbrt_s_coco_e100_b16_s0/s1/s2 | 41 MB |
| `predictions_vis_eqdense_200.zip` | vis_eqdense_200_s0/s1/s2 | 40 MB |
| `predictions_vis_eqdense_206.zip` | vis_eqdense_206_s0/s1/s2 | 40 MB |
| `predictions_vis_eqdense_212.zip` | vis_eqdense_212_s0/s1/s2 | 40 MB |
| `predictions_vis_v10s_coco_e100_b16.zip` | vis_v10s_coco_e100_b16_s0/s1/s2 | 38 MB |
| `predictions_vis_v8s_coco_e100_b16.zip` | vis_v8s_coco_e100_b16_s0/s1/s2 | 39 MB |
| `predictions_vis_y11s_coco_e100_b16.zip` | vis_y11s_coco_e100_b16_s0/s1/s2 | 38 MB |
| `predictions_vis_y12s_coco_e100_b16.zip` | vis_y12s_coco_e100_b16_s0/s1/s2 | 38 MB |
| `predictions_vis_y26s_coco_e100_b16.zip` | vis_y26s_coco_e100_b16_s0/s1/s2 | 36 MB |
| `predictions_vis_y26s_dshp_nop5_coco_e100_b16.zip` | vis_y26s_dshp_nop5_coco_e100_b16_s0/s1/s2 | 43 MB |
| `predictions_vis_y26s_dshp_nop5_w_coco_e100_b16.zip` | vis_y26s_dshp_nop5_w_coco_e100_b16_s0/s1/s2 | 43 MB |
| `predictions_vis_y26s_dshp_nop5_w_dense_coco_e100_b16.zip` | vis_y26s_dshp_nop5_w_dense_coco_e100_b16_s0/s1/s2 | 42 MB |
| `predictions_vis_y26s_dshp_nop5_w_rand_coco_e100_b16.zip` | vis_y26s_dshp_nop5_w_rand_coco_e100_b16_s0/s1/s2 | 38 MB |
| `predictions_vis_y26s_p2nop5_coco_e100_b16.zip` | vis_y26s_p2nop5_coco_e100_b16_s0/s1/s2 | 43 MB |


| Asset | Runs | Size |
|---|---|---|
| `weights_aitod_v10s_coco_e150_b16.zip` | aitod_v10s_coco_e150_b16_s0/s1/s2 | 50 MB |
| `weights_aitod_v8s_coco_e150_b16.zip` | aitod_v8s_coco_e150_b16_s0/s1/s2 | 68 MB |
| `weights_aitod_y11s_coco_e150_b16.zip` | aitod_y11s_coco_e150_b16_s0/s1/s2 | 58 MB |
| `weights_aitod_y12s_coco_e150_b16.zip` | aitod_y12s_coco_e150_b16_s0/s1/s2 | 57 MB |
| `weights_aitod_y26s_coco_e150_b16.zip` | aitod_y26s_coco_e150_b16_s0/s1/s2 | 61 MB |
| `weights_aitod_y26s_dshp_nop5_w_coco_e150_b16.zip` | aitod_y26s_dshp_nop5_w_coco_e150_b16_s0/s1/s2 | 20 MB |
| `weights_tt100k_v10s_coco_e150_b16.zip` | tt100k_v10s_coco_e150_b16_s0/s1/s2 | 50 MB |
| `weights_tt100k_v8s_coco_e150_b16.zip` | tt100k_v8s_coco_e150_b16_s0/s1/s2 | 68 MB |
| `weights_tt100k_y11s_coco_e150_b16.zip` | tt100k_y11s_coco_e150_b16_s0/s1/s2 | 58 MB |
| `weights_tt100k_y12s_coco_e150_b16.zip` | tt100k_y12s_coco_e150_b16_s0/s1/s2 | 57 MB |
| `weights_tt100k_y26s_coco_e150_b16.zip` | tt100k_y26s_coco_e150_b16_s0/s1/s2 | 61 MB |
| `weights_tt100k_y26s_dshp_nop5_w_coco_e150_b16.zip` | tt100k_y26s_dshp_nop5_w_coco_e150_b16_s0/s1/s2 | 20 MB |
| `weights_vis_fbrt_s_coco_e100_b16.zip` | vis_fbrt_s_coco_e100_b16_s0/s1/s2 | 18 MB |
| `weights_vis_eqdense_200.zip` | vis_eqdense_200_s0/s1/s2 | 19 MB |
| `weights_vis_eqdense_206.zip` | vis_eqdense_206_s0/s1/s2 | 19 MB |
| `weights_vis_eqdense_212.zip` | vis_eqdense_212_s0/s1/s2 | 19 MB |
| `weights_vis_halo2.zip` | vis_halo2_s0/s1/s2 | 20 MB |
| `weights_vis_iou_aw.zip` | vis_iou_aw_s0/s1/s2 | 20 MB |
| `weights_vis_v10s_coco_e100_b16.zip` | vis_v10s_coco_e100_b16_s0/s1/s2 | 50 MB |
| `weights_vis_v8s_coco_e100_b16.zip` | vis_v8s_coco_e100_b16_s0/s1/s2 | 68 MB |
| `weights_vis_y11s_coco_e100_b16.zip` | vis_y11s_coco_e100_b16_s0/s1/s2 | 58 MB |
| `weights_vis_y11s_dshp_coco_e100_b16.zip` | vis_y11s_dshp_coco_e100_b16_s0/s1/s2 | 59 MB |
| `weights_vis_y12s_coco_e100_b16.zip` | vis_y12s_coco_e100_b16_s0/s1/s2 | 57 MB |
| `weights_vis_y26s_coco_e100_b16.zip` | vis_y26s_coco_e100_b16_s0/s1/s2 | 61 MB |
| `weights_vis_y26s_dshp_coco_e100_b16.zip` | vis_y26s_dshp_coco_e100_b16_s0/s1/s2 | 62 MB |
| `weights_vis_y26s_dshp_nop5_coco_e100_b16.zip` | vis_y26s_dshp_nop5_coco_e100_b16_s0/s1/s2 | 18 MB |
| `weights_vis_y26s_dshp_nop5_w_coco_e100_b16.zip` | vis_y26s_dshp_nop5_w_coco_e100_b16_s0/s1/s2 | 20 MB |
| `weights_vis_y26s_dshp_nop5_w_dense_coco_e100_b16.zip` | vis_y26s_dshp_nop5_w_dense_coco_e100_b16_s0/s1/s2 | 20 MB |
| `weights_vis_y26s_dshp_nop5_w_occ16_coco_e100_b16.zip` | vis_y26s_dshp_nop5_w_occ16_coco_e100_b16_s0/s1/s2 | 20 MB |
| `weights_vis_y26s_dshp_nop5_w_rand_coco_e100_b16.zip` | vis_y26s_dshp_nop5_w_rand_coco_e100_b16_s0/s1/s2 | 20 MB |
| `weights_vis_y26s_dshp_nop5_w_ws16_coco_e100_b16.zip` | vis_y26s_dshp_nop5_w_ws16_coco_e100_b16_s0/s1/s2 | 20 MB |
| `weights_vis_y26s_dshp_nop5_w_ws4_coco_e100_b16.zip` | vis_y26s_dshp_nop5_w_ws4_coco_e100_b16_s0/s1/s2 | 20 MB |
| `weights_vis_y26s_p2_coco_e100_b16.zip` | vis_y26s_p2_coco_e100_b16_s0/s1/s2 | 60 MB |
| `weights_vis_y26s_p2nop5_coco_e100_b16.zip` | vis_y26s_p2nop5_coco_e100_b16_s0/s1/s2 | 18 MB |
| `weights_vis_y8s_dshp_coco_e100_b16.zip` | vis_y8s_dshp_coco_e100_b16_s0/s1/s2 | 69 MB |
