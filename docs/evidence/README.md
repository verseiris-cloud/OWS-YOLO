# Paper numbers -> evidence map

All files refer to the manuscript (11 tables, 15 figures). Table labels are the LaTeX labels of the manuscript; several labels
name sub-tables of one printed table:

| Printed table | Labels |
|---|---|
| Table 1 | `tab:datasets` |
| Table 2 / 3 / 4 | `tab:visdrone` / `tab:aitod` / `tab:tt100k` |
| Table 5 | `tab:external` |
| Table 6 (a) UAVDT, (b) TinyPerson at training size, (c) TinyPerson at 1280 | `tab:transfer` |
| Table 7 (a) RTX 4090, (b) EPYC CPU | `tab:latency_retest`, `tab:budget_latency` |
| Table 8 (a) OSHP as a plug-in, (b) backbone without P5 | `tab:plugin`, `tab:ablation` |
| Table 9 capacity controls (top), window selection (bottom) | `tab:capacity`, `tab:selectors` |
| Table 10 (a) bootstrap intervals, (b) NA-AP tolerance, (c) DRR variants | `tab:bootstrap`, `tab:delta`, `tab:drr_check` |
| Table 11 (a) window coverage, (b) budget levels, (c) per-image budget | `tab:window`, `tab:budget_levels`, `tab:adaptive` |

Files:

- `evidence_tables.csv`: one row per numeric cell of every table. Columns:
  - `table`, `line`: LaTeX label and line number in the manuscript source;
  - `row`, `column`, `kind`: row, column, and whether the number is a value, mean or sd; columns whose header is only a macro are
    written `NA-AP_tiny` (i.e. \naap) and `Delta NA-AP_tiny`;
  - `paper`: value printed in the paper; `recomputed`: value recomputed and rounded to the printed decimals;
  - `match`: yes / last-digit / NO / not covered;
  - `seeds`: seeds used; `sources`: output files, all relative to `results/`, separated by `;`; `rule`: how the value is computed.
- `evidence_pointers.csv`: the figures, and the table cells that are traced at table level instead of being recomputed cell by
  cell, with source files and generating scripts.
- `paper_cells.csv`: the numbers printed in the tables (table label, line, row, column, value); the recomputation reads the paper
  values from here, since the manuscript source is not in the repository. To check against the manuscript itself, put its main.tex
  at `paper/main.tex` and run with `--tex paper/main.tex` instead of `--cells docs/evidence/paper_cells.csv`; the output is the same.
- `metrics_files.txt`, `eval_files.txt`, `uni_files.txt`: lists of the files read by the recomputation.

Recomputation command (from the repository root):

```bash
python tools/paper_numbers/verify_tables.py --cells docs/evidence/paper_cells.csv --root results --metrics-list docs/evidence/metrics_files.txt --eval-list docs/evidence/eval_files.txt --uni-list docs/evidence/uni_files.txt --out docs/evidence/evidence_tables.csv
```

Result: **1162 cells, 1059 reproduced exactly, 4 off in the last digit, 0 not reproduced, 99 traced at table
level** (`evidence_pointers.csv`). The four last-digit cells are the TPH-YOLOv5 AI-TOD-v2 NA-AP^tiny mean and sd of Table 5 (scored
separately from the other rows), the AP70 sd of the halo row of Table 6(a) and the "Both" DRR of OWS-YOLO on VisDrone in
Table 10(c) (rounding boundaries).
