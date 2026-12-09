
### Response concentration (test, tiny objects: original sqrt(area) < 16)

| model | seeds | mAP50-95 | EPG | Lift | AUROC | peak (mean over tiny GT) |
|---|---|---|---|---|---|---|
| aitod_y26s_coco_e150_b16 | 3 | 0.2783±0.0021 | 0.2409±0.0024 | 462.04±6.63 | 0.9946±0.0002 | 0.5627±0.0022 |
| aitod_y26s_dshp_nop5_w_coco_e150_b16 | 3 | 0.2758±0.0055 | 0.4426±0.0168 | 931.91±52.09 | 0.9935±0.0006 | 0.5268±0.0022 |

### Selection quality (window recall %; uniform random selection always equals r)

| model | bin | ground truths | r=0.05 | r=0.1 | r=0.15 | r=0.25 | r=0.5 | actual coverage |
|---|---|---|---|---|---|---|---|---|
| aitod_y26s_dshp_nop5_w_coco_e150_b16 | tiny | 324077 | 63.3±0.1 | 83.0±0.0 | 91.5±0.0 | 97.3±0.1 | 99.6±0.1 | 97.3±0.1 |
| aitod_y26s_dshp_nop5_w_coco_e150_b16 | vt | 47448 | 63.2±0.2 | 82.0±0.1 | 90.6±0.3 | 96.6±0.2 | 99.2±0.3 | 96.6±0.2 |
| aitod_y26s_dshp_nop5_w_coco_e150_b16 | t | 276629 | 63.3±0.1 | 83.1±0.1 | 91.7±0.0 | 97.4±0.0 | 99.7±0.0 | 97.4±0.0 |
| aitod_y26s_dshp_nop5_w_coco_e150_b16 | s | 45171 | 58.2±0.2 | 80.2±0.2 | 89.7±0.1 | 96.3±0.0 | 99.6±0.0 | 96.3±0.0 |
| aitod_y26s_dshp_nop5_w_coco_e150_b16 | m | 6868 | 29.2±0.3 | 53.1±0.1 | 69.5±0.4 | 86.9±0.4 | 97.9±0.0 | 86.9±0.4 |
