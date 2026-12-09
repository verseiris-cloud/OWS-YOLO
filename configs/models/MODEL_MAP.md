# Paper row -> model YAML -> run names

Names in the code: `DSHP`/`DSHPDetect` = OSHP, "density head" (`DSHPDetect.dens`) = occupancy head,
`nop5` = no P5 (backbone ends at stride 16), `w` = wide window branch (C_w = C_3 = 128 at scale s).
Runs are named `<dataset>_<model>_coco_e<epochs>_b16_s<seed>` (dataset: vis / aitod / tt100k).
Table and section numbers refer to the manuscript (11 tables).

| Paper row | YAML (`configs/models/`) | Run name stem | Where in the paper |
|---|---|---|---|
| OWS-YOLO | `yolo26-dshp-nop5-w.yaml` (scale s) | `*_y26s_dshp_nop5_w_coco_*` | Tables 2-11 |
| Same-width dense branch | `yolo26-dshp-nop5-w-dense.yaml` | `vis_y26s_dshp_nop5_w_dense_coco_e100_b16_s*` | Tables 7, 9, 10(a) |
| Equal-GFLOPs dense, C_w = 72 / 76 / 82 | `yolo26-dshp-nop5-dense-200/206/212.yaml` | `vis_eqdense_200/206/212_s*` | Table 9, Figure 7 |
| Dense P2, no P5 (narrow dense P2) | `yolo26-p2-nop5.yaml` | `*_y26s_p2nop5_coco_*` | Tables 4, 7(b), 8(b), 10 |
| OSHP, no P5 (narrow window branch) | `yolo26-dshp-nop5.yaml` | `*_y26s_dshp_nop5_coco_*` | Tables 4, 8(b) |
| Random windows (train + inference) | `yolo26-dshp-nop5-w-rand.yaml` | `*_y26s_dshp_nop5_w_rand_coco_*` | Tables 8(b), 9, 10, 11(a) |
| W_s = 4 / 16 | `yolo26-dshp-nop5-w-ws4.yaml` / `-ws16.yaml` | `vis_y26s_dshp_nop5_w_ws4/ws16_*` | Section "Window Size and Occupancy Size Limit" (text) |
| 16-pixel occupancy size limit | `yolo26-dshp-nop5-w-occ16.yaml` | `vis_y26s_dshp_nop5_w_occ16_*` | same section (text) |
| halo h = 2 | `yolo26-dshp-nop5-w-h2.yaml` | `vis_halo2_s*` | Table 6(a) |
| IoU-aware branch | `yolo26-dshp-nop5-w-iou.yaml` | `vis_iou_aw_s*` | Table 6(a) |
| YOLOv8s / YOLO11s / YOLO26s + OSHP (plug-in) | `yolov8-dshp.yaml`, `yolo11-dshp.yaml`, `yolo26-dshp.yaml` | `vis_y8s_dshp`, `vis_y11s_dshp`, `vis_y26s_dshp` | Table 8(a) |
| YOLO26s + dense P2 | Ultralytics `yolo26-p2.yaml` | `vis_y26s_p2_coco_*` | Table 8(a) |
| FBRT-YOLO-S (reproduction) | `yolov8-fbrt.yaml` (+ `nn/modules/fbrt.py`) | `vis_fbrt_s_coco_e100_b16_s*` | Tables 5, 7(a), 9 |
| YOLOv8s / v10s / 11s / 12s / 26s | Ultralytics `yolov8s/yolov10s/yolo11s/yolo12s/yolo26s.yaml` | `*_v8s_`, `*_v10s_`, `*_y11s_`, `*_y12s_`, `*_y26s_` | Tables 2-6 |
| AI-TOD-v2 architecture controls | `yolo26-p2-nop5.yaml`, `-w-dense.yaml`, `yolo26-dshp-nop5-w.yaml` (plain) | `aitod_ctrl_{p2nop5,densew,plain}_s*` | Section "Dependence on the Dataset" (text) |

Runs cited in the text: r = 1 training (`vis_y26s_dshp_nop5_w_r1_*`), the lightweight stride-32 stage (`yolo26-dshp-nop5-w-p5sem.yaml`,
`vis_ows_p5sem_*`, `aitod_ows_p5sem_*`), P5 distillation (`vis_ows_p5distill_*`), copy-paste of large boxes (`vis_ows_cp03_*`,
`vis_y26s_cp03_*`) and AI-TOD-v2 resampling of medium-object images (`aitod_apm_resample_*`).
