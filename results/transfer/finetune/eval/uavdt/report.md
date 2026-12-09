
### Summary (UAVDT test, maxDets 500, percent; NA with δ=1)

| model | mAP50 | mAP50-95 | AP^tiny → NA-AP^tiny | AP_vt → NA | NA-AP | DS-AP sparse/medium/dense | DRR | DB-AP |
|---|---|---|---|---|---|---|---|---|
| vis_ows_ref_s0 | 38.9 | 20.5 | 2.88 → 2.98 | 0.0 → 0.1 | 20.6 | 26.3 / 6.1 / 9.2 | 0.350 | 13.9 |
| vis_halo2_s0 | 39.7 | 21.0 | 2.94 → 3.02 | 0.1 → 0.1 | 21.1 | 26.9 / 6.4 / 10.5 | 0.389 | 14.6 |
| vis_halo2_s1 | 38.6 | 20.0 | 3.00 → 3.17 | 0.2 → 0.3 | 20.1 | 25.9 / 6.8 / 7.8 | 0.300 | 13.5 |
| vis_halo2_s2 | 38.2 | 19.8 | 2.67 → 2.75 | 0.0 → 0.1 | 19.9 | 26.0 / 6.4 / 8.1 | 0.311 | 13.5 |
| vis_iou_aw_s0 | 39.6 | 20.6 | 2.99 → 3.07 | 2.5 → 5.2 | 20.7 | 26.3 / 7.2 / 9.6 | 0.366 | 14.4 |
| vis_iou_aw_s1 | 38.7 | 20.2 | 2.80 → 2.89 | 0.2 → 0.3 | 20.3 | 26.0 / 6.6 / 9.9 | 0.382 | 14.2 |
| vis_iou_aw_s2 | 39.1 | 20.3 | 2.94 → 3.03 | 0.3 → 0.7 | 20.4 | 26.4 / 6.4 / 7.1 | 0.267 | 13.3 |

### Multi-seed summary (mean ± std, percent; DRR is a ratio)

| model | seeds | mAP50-95 | NA-AP^tiny | AP_vt | DS dense | DRR |
|---|---|---|---|---|---|---|
| vis_ows_ref | 1 | 20.52±0.00 | 2.98±0.00 | 0.05±0.00 | 9.21±0.00 | 0.350±0.000 |
| vis_halo2 | 3 | 20.27±0.64 | 2.98±0.21 | 0.10±0.07 | 8.77±1.47 | 0.333±0.049 |
| vis_iou_aw | 3 | 20.39±0.22 | 3.00±0.09 | 0.99±1.27 | 8.88±1.58 | 0.338±0.062 |

### Ranking agreement (vs mAP50-95, Kendall τ)

- NA-AP: τ = 1.000, 0 pairs swapped: none
- DB-AP: τ = 0.619, 4 pairs swapped: vis_ows_ref_s0 vs vis_iou_aw_s1; vis_halo2_s1 vs vis_iou_aw_s2; vis_halo2_s2 vs vis_iou_aw_s2; vis_iou_aw_s1 vs vis_iou_aw_s2
- NA-AP^tiny: τ = 0.238, 8 pairs swapped: vis_ows_ref_s0 vs vis_halo2_s1; vis_ows_ref_s0 vs vis_iou_aw_s2; vis_halo2_s0 vs vis_halo2_s1; vis_halo2_s0 vs vis_iou_aw_s0; vis_halo2_s0 vs vis_iou_aw_s2; vis_halo2_s1 vs vis_iou_aw_s0; vis_halo2_s1 vs vis_iou_aw_s1; vis_halo2_s1 vs vis_iou_aw_s2
- AP^tiny (COCO protocol, reference): τ = 0.333, 7 pairs swapped: vis_ows_ref_s0 vs vis_halo2_s1; vis_ows_ref_s0 vs vis_iou_aw_s2; vis_halo2_s0 vs vis_halo2_s1; vis_halo2_s0 vs vis_iou_aw_s0; vis_halo2_s1 vs vis_iou_aw_s0; vis_halo2_s1 vs vis_iou_aw_s1; vis_halo2_s1 vs vis_iou_aw_s2
- DRR: τ = 0.429, 6 pairs swapped: vis_ows_ref_s0 vs vis_iou_aw_s1; vis_halo2_s1 vs vis_halo2_s2; vis_halo2_s1 vs vis_iou_aw_s2; vis_halo2_s2 vs vis_iou_aw_s2; vis_iou_aw_s0 vs vis_iou_aw_s1; vis_iou_aw_s1 vs vis_iou_aw_s2
- DS-AP dense: τ = 0.429, 6 pairs swapped: vis_ows_ref_s0 vs vis_iou_aw_s1; vis_halo2_s1 vs vis_halo2_s2; vis_halo2_s1 vs vis_iou_aw_s2; vis_halo2_s2 vs vis_iou_aw_s2; vis_iou_aw_s0 vs vis_iou_aw_s1; vis_iou_aw_s1 vs vis_iou_aw_s2
- NA-AP_vt: τ = 0.048, 10 pairs swapped: vis_ows_ref_s0 vs vis_halo2_s1; vis_ows_ref_s0 vs vis_halo2_s2; vis_ows_ref_s0 vs vis_iou_aw_s1; vis_ows_ref_s0 vs vis_iou_aw_s2; vis_halo2_s0 vs vis_halo2_s1; vis_halo2_s0 vs vis_halo2_s2; vis_halo2_s0 vs vis_iou_aw_s0; vis_halo2_s0 vs vis_iou_aw_s1; vis_halo2_s0 vs vis_iou_aw_s2; vis_halo2_s1 vs vis_iou_aw_s1
- AP_vt: τ = 0.333, 7 pairs swapped: vis_ows_ref_s0 vs vis_halo2_s1; vis_ows_ref_s0 vs vis_iou_aw_s1; vis_ows_ref_s0 vs vis_iou_aw_s2; vis_halo2_s0 vs vis_halo2_s1; vis_halo2_s0 vs vis_iou_aw_s0; vis_halo2_s0 vs vis_iou_aw_s1; vis_halo2_s0 vs vis_iou_aw_s2

### δ sensitivity (NA-AP / NA-AP_vt, mean over models)

- δ=0.0: NA-AP 20.36, NA-AP_vt 0.47
- δ=1.0: NA-AP 20.44, NA-AP_vt 0.96
