
### Response concentration (test, tiny objects: original sqrt(area) < 16)

| model | seeds | mAP50-95 | EPG | Lift | AUROC | peak (mean over tiny GT) |
|---|---|---|---|---|---|---|
| tt100k_y26s_coco_e150_b16 | 3 | 0.6618±0.0068 | 0.1023±0.0008 | 512.90±2.93 | 0.9969±0.0007 | 0.6594±0.0232 |
| tt100k_y26s_dshp_nop5_w_coco_e150_b16 | 3 | 0.6842±0.0024 | 0.2922±0.0297 | 1544.18±158.71 | 0.9990±0.0004 | 0.6691±0.0134 |
| tt100k_y26s_p2nop5_coco_e150_b16 | 3 | 0.6651±0.0049 | 0.3139±0.0014 | 1644.13±21.61 | 0.9993±0.0002 | 0.6351±0.0172 |

### Selection quality (window recall %; uniform random selection always equals r)

| model | bin | ground truths | r=0.05 | r=0.1 | r=0.15 | r=0.25 | r=0.5 | actual coverage |
|---|---|---|---|---|---|---|---|---|
| tt100k_y26s_dshp_nop5_w_coco_e150_b16 | tiny | 2223 | 99.5±0.0 | 99.6±0.1 | 99.7±0.0 | 99.7±0.1 | 99.9±0.0 | 99.7±0.1 |
| tt100k_y26s_dshp_nop5_w_coco_e150_b16 | vt | 41 | 95.9±1.4 | 95.9±1.4 | 96.7±1.4 | 96.7±1.4 | 98.4±1.4 | 96.7±1.4 |
| tt100k_y26s_dshp_nop5_w_coco_e150_b16 | t | 2182 | 99.6±0.1 | 99.7±0.1 | 99.7±0.1 | 99.8±0.1 | 99.9±0.1 | 99.8±0.1 |
| tt100k_y26s_dshp_nop5_w_coco_e150_b16 | s | 3197 | 99.8±0.1 | 99.9±0.1 | 99.9±0.0 | 99.9±0.0 | 99.9±0.0 | 99.9±0.0 |
| tt100k_y26s_dshp_nop5_w_coco_e150_b16 | m | 2278 | 92.3±0.6 | 93.8±0.6 | 94.4±0.7 | 95.3±0.7 | 96.9±0.8 | 95.3±0.7 |
