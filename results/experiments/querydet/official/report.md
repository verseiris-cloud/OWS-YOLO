
### Summary (VisDrone test, maxDets 500, percent; NA with δ=1)

| model | mAP50 | mAP50-95 | AP^tiny → NA-AP^tiny | AP_vt → NA | NA-AP | DS-AP sparse/medium/dense | DRR | DB-AP |
|---|---|---|---|---|---|---|---|---|
| querydet_official_s0 | 42.6 | 24.0 | 9.46 → 13.70 | 4.2 → 11.0 | 25.3 | 27.4 / 21.5 / 15.3 | 0.560 | 21.4 |
| querydet_official_s1 | 42.4 | 23.9 | 9.57 → 13.93 | 5.0 → 12.1 | 25.3 | 27.3 / 21.6 / 15.6 | 0.573 | 21.5 |
| querydet_official_s2 | 42.3 | 23.8 | 9.51 → 13.75 | 4.5 → 11.6 | 25.2 | 27.2 / 21.4 / 15.3 | 0.563 | 21.3 |

### Multi-seed summary (mean ± std, percent; DRR is a ratio)

| model | seeds | mAP50-95 | NA-AP^tiny | AP_vt | DS dense | DRR |
|---|---|---|---|---|---|---|
| querydet_official | 3 | 23.88±0.08 | 13.79±0.12 | 4.57±0.40 | 15.43±0.15 | 0.565±0.007 |

### Ranking agreement (vs mAP50-95, Kendall τ)

- NA-AP: τ = 1.000, 0 pairs swapped: none
- DB-AP: τ = 0.333, 1 pairs swapped: querydet_official_s0 vs querydet_official_s1
- NA-AP^tiny: τ = -0.333, 2 pairs swapped: querydet_official_s0 vs querydet_official_s1; querydet_official_s0 vs querydet_official_s2
- AP^tiny (COCO protocol, reference): τ = -0.333, 2 pairs swapped: querydet_official_s0 vs querydet_official_s1; querydet_official_s0 vs querydet_official_s2
- DRR: τ = -0.333, 2 pairs swapped: querydet_official_s0 vs querydet_official_s1; querydet_official_s0 vs querydet_official_s2
- DS-AP dense: τ = 0.333, 1 pairs swapped: querydet_official_s0 vs querydet_official_s1
- NA-AP_vt: τ = -0.333, 2 pairs swapped: querydet_official_s0 vs querydet_official_s1; querydet_official_s0 vs querydet_official_s2
- AP_vt: τ = -0.333, 2 pairs swapped: querydet_official_s0 vs querydet_official_s1; querydet_official_s0 vs querydet_official_s2

### δ sensitivity (NA-AP / NA-AP_vt, mean over models)

- δ=0.0: NA-AP 23.88, NA-AP_vt 4.57
- δ=1.0: NA-AP 25.27, NA-AP_vt 11.55
