
### Summary (VisDrone test, maxDets 500, percent; NA with δ=1)

| model | mAP50 | mAP50-95 | AP^tiny → NA-AP^tiny | AP_vt → NA | NA-AP | DS-AP sparse/medium/dense | DRR | DB-AP |
|---|---|---|---|---|---|---|---|---|
| querydet_640_s1 | 21.9 | 11.6 | 1.20 → 1.47 | 1.2 → 1.7 | 11.6 | 15.0 / 7.3 / 3.6 | 0.240 | 8.6 |
| querydet_640_s2 | 22.0 | 11.7 | 0.84 → 1.13 | 0.2 → 0.5 | 11.8 | 15.3 / 7.1 / 3.5 | 0.228 | 8.6 |

### Multi-seed summary (mean ± std, percent; DRR is a ratio)

| model | seeds | mAP50-95 | NA-AP^tiny | AP_vt | DS dense | DRR |
|---|---|---|---|---|---|---|
| querydet_640 | 2 | 11.64±0.09 | 1.30±0.24 | 0.72±0.73 | 3.55±0.07 | 0.234±0.008 |

### Ranking agreement (vs mAP50-95, Kendall τ)

- NA-AP: τ = 1.000, 0 pairs swapped: none
- DB-AP: τ = 1.000, 0 pairs swapped: none
- NA-AP^tiny: τ = -1.000, 1 pairs swapped: querydet_640_s1 vs querydet_640_s2
- AP^tiny (COCO protocol, reference): τ = -1.000, 1 pairs swapped: querydet_640_s1 vs querydet_640_s2
- DRR: τ = -1.000, 1 pairs swapped: querydet_640_s1 vs querydet_640_s2
- DS-AP dense: τ = -1.000, 1 pairs swapped: querydet_640_s1 vs querydet_640_s2
- NA-AP_vt: τ = -1.000, 1 pairs swapped: querydet_640_s1 vs querydet_640_s2
- AP_vt: τ = -1.000, 1 pairs swapped: querydet_640_s1 vs querydet_640_s2

### δ sensitivity (NA-AP / NA-AP_vt, mean over models)

- δ=0.0: NA-AP 11.64, NA-AP_vt 0.72
- δ=1.0: NA-AP 11.70, NA-AP_vt 1.08
