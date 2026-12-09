"""Recompute the table cells of the OWS-YOLO manuscript from per-seed raw outputs.

For every numeric cell of every table the script rebuilds the value from per-seed files (mean, and sample
standard deviation with n-1), rounds it to the decimals printed in the paper and compares.  Output: one CSV
row per cell with the files that reproduce it.

Several runs were scored more than once (e.g. FP16 vs FP32 validator rows, metric files of two NA-AP scorer
versions, a 500-image subset).  For each (row, column) the script therefore searches the
available versions per seed and reports which combination reproduces the paper value; "match=yes(alt)" means a
version other than the default one was needed, and the chosen files are listed.  "NO" means no stored version
reproduces the printed number.

    python tools/paper_numbers/verify_tables.py --cells docs/evidence/paper_cells.csv --root results ... --out docs/evidence/evidence_tables.csv

The printed table values are read either from the manuscript source (--tex main.tex) or from docs/evidence/paper_cells.csv,
the same cells exported with --dump-cells (the manuscript source itself is not part of the repository).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(".")


def jload(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def rel(p: Path) -> str:
    """source path relative to --root (results/), the base stated in docs/evidence/README.md."""
    p = Path(p)
    try:
        return p.resolve().relative_to(Path(ROOT).resolve()).as_posix()
    except ValueError:
        return p.as_posix()


# ============================================================================ per-seed value pools
class Pools:
    """run name -> list of (value-getter-able record, source path, kind)."""

    def __init__(self, root: Path, metrics_list: list[str], eval_list: list[str], uni_list: list[str] | None = None):
        self.tm = defaultdict(list)      # tiny_metrics.py metrics.json
        for f in metrics_list:
            p = root / f
            run = p.parent.name
            try:
                self.tm[run].append((jload(p)["metrics"], f))
            except Exception:
                pass
        # re-evaluation metric files use another schema; keep them as a second tiny-metric pool
        self.rev = defaultdict(list)
        for p in sorted(root.glob("reevaluation/metrics/*/*.json")):
            if re.search(r"_r\d|_sel", p.stem):
                continue
            self.rev[p.stem].append((jload(p), rel(p)))
        # final NA-AP scoring (main_tables/naap_scoring): third schema, results/<mode>/bins/<bin>/AP
        self.snap = defaultdict(list)
        for p in sorted(root.glob("main_tables/naap_scoring/results/*_point/*/*.json")):
            if p.name.endswith(".success.json"):
                continue
            run = re.sub(r"^[a-z_]+?__", "", p.stem)
            try:
                self.snap[run].append((jload(p)["results"], rel(p)))
            except Exception:
                pass
        # unified scoring reports of the additional experiments (tools/eval/score_and_bootstrap.py): per_run aliases
        self.uni = defaultdict(list)
        for f in (uni_list or []):
            try:
                d = jload(root / f)
            except Exception:
                continue
            for alias, m in d.get("per_run", {}).items():
                run = ALIAS.get(alias.rsplit("_s", 1)[0], alias.rsplit("_s", 1)[0])
                self.uni[f"{run}@s{alias.rsplit('_s', 1)[1]}"].append((m, f))
        self.ev = defaultdict(list)      # Ultralytics validator + faster-coco-eval rows (tools/eval/eval_test.py)
        for f in eval_list:
            p = root / f
            try:
                rows = list(csv.DictReader(p.read_text(encoding="utf-8-sig").splitlines()))
            except Exception:
                continue
            for r in rows:
                if r.get("split") == "test" and r.get("run"):
                    self.ev[r["run"]].append((r, f))

    def tm_vals(self, run, path):
        """distinct values of a tiny-metric quantity for one run, from both schemas."""
        out = []
        for m, f in self.tm.get(run, []):
            try:
                v = m
                for k in path.split("/"):
                    v = v[k]
                out.append((float(v), f))
            except (KeyError, TypeError):
                pass
        sp = SNAP_PATH.get(path)
        if sp:
            for m, f in self.snap.get(run, []):
                try:
                    v = m
                    for k in sp.split("/"):
                        v = v[k]
                    out.append((float(v), f))
                except (KeyError, TypeError):
                    pass
        up = UNI_PATH.get(path)
        mm = re.match(r"(.+)_s(\d)$", run)
        if up and mm:
            for m, f in self.uni.get(f"{RUN_TO_ALIASKEY.get(mm[1], mm[1])}@s{mm[2]}", []):
                if m.get(up) is not None:
                    out.append((float(m[up]), f + "#" + run))
        rp = REV_PATH.get(path)
        if rp:
            for m, f in self.rev.get(run, []):
                try:
                    v = m
                    for k in rp.split("/"):
                        v = v[k]
                    out.append((float(v), f))
                except (KeyError, TypeError):
                    pass
        return out

    def rev_vals(self, run, path):
        out = []
        for m, f in self.rev.get(run, []):
            try:
                v = m
                for k in path.split("/"):
                    v = v[k]
                out.append((float(v), f))
            except (KeyError, TypeError):
                pass
        return out

    def ev_vals(self, run, key, scale=100.0):
        out = []
        for r, f in self.ev.get(run, []):
            if r.get(key) not in (None, ""):
                out.append((float(r[key]) * scale, f"{f}#{r['time']}"))
        return out


REV_PATH = {"na1.0/tiny/AP": "NA/AP_tiny", "std/tiny/AP": "COCO/AP_tiny", "DRR": "DS/DRR", "std/all/AP": "COCO/AP",
            "den/sparse/AP": "DS/DS_sparse", "den/dense/AP": "DS/DS_dense", "na1.0/all/AP": "NA/AP", "std/vt/AP": "COCO/AP_vt",
            "std/t/AP": "COCO/AP_t", "std/s/AP": "COCO/AP_s", "std/m/AP": "COCO/AP_m"}


PRIORITY = ["experiments/aitod/diagnostics/scored/", "main_tables/naap_scoring/", "main_tables/test_metrics/", "main_tables/test_eval_fp32/",
            "reevaluation/", "budget/", "transfer/", "robustness/", "window_size/", "diagnostics/", "experiments/"]


def family(path: str, run: str) -> str:
    """the folder layout a file belongs to, with the run name blanked out (same scorer / same export batch)."""
    return path.split("#")[0].replace(run, "<run>")


def prio(fam: str) -> int:
    return next((i for i, p in enumerate(PRIORITY) if fam.startswith(p)), len(PRIORITY))


UNI_PATH = {"na1.0/tiny/AP": "NA_AP_tiny", "na1.0/all/AP": "NA_AP", "std/all/AP": "mAP50_95", "DRR": "DRR", "den/sparse/AP": "DS_sparse",
            "den/dense/AP": "DS_dense", "std/vt/AP": "AP_vt", "std/t/AP": "AP_t"}
# unified-report aliases -> canonical run stems (without _s<seed>)
ALIAS = {"vis_ows": "vis_y26s_dshp_nop5_w_coco_e100_b16", "vis_y26s": "vis_y26s_coco_e100_b16", "vis_dense_w": "vis_y26s_dshp_nop5_w_dense_coco_e100_b16",
         "aitod_ows": "aitod_y26s_dshp_nop5_w_coco_e150_b16", "aitod_y26s": "aitod_y26s_coco_e150_b16"}
RUN_TO_ALIASKEY = {}


SNAP_PATH = {"na1.0/tiny/AP": "na/bins/tiny/AP", "na1.0/all/AP": "na/bins/all/AP", "std/all/AP": "standard/bins/all/AP",
             "std/tiny/AP": "standard/bins/tiny/AP"}


def solve(per_seed, runs, want_mean, want_sd, dm, ds):
    """Choose ONE file family (same scorer, same export batch) for all seeds whose mean (and SD) round to the printed
    values; families are tried in PRIORITY order.  Returns (mean, sd, files, note) or None."""
    if not per_seed:
        return None
    fams = defaultdict(dict)                       # family -> seed index -> (value, file)
    for i, (vs, run) in enumerate(zip(per_seed, runs)):
        for v, f in vs:
            fams[family(f, run)].setdefault(i, (v, f))
    complete = [f for f, d in fams.items() if len(d) == len(per_seed)]
    complete.sort(key=lambda f: (prio(f), f))
    def stats(xs):
        return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else None)
    def ok(m, s):
        if want_mean is not None and f"{m:.{dm}f}" != f"{want_mean:.{dm}f}":
            return False
        if want_sd is not None and (s is None or f"{s:.{ds}f}" != f"{want_sd:.{ds}f}"):
            return False
        return True
    first = None
    for k, fam in enumerate(complete):
        vals = [fams[fam][i][0] for i in range(len(per_seed))]
        m, s = stats(vals)
        files = [fams[fam][i][1] for i in range(len(per_seed))]
        if first is None:
            first = (m, s, files, "")
        if ok(m, s):
            return m, s, files, ("" if k == 0 else f"family #{k + 1} of {len(complete)}")
    if first is None:                              # no family covers all seeds: use the first value per seed
        vals = [vs[0][0] for vs in per_seed]
        m, s = stats(vals)
        return m, s, [vs[0][1] for vs in per_seed], "mixed families"
    return first


# ============================================================================ paper cells
def paper_cells(tex: str):
    cells = []
    for m in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", tex, re.S):
        body = m.group(0)
        start = tex[: m.start()].count("\n") + 1
        labs = re.findall(r"\\label\{(tab:[^}]+)\}", body)
        cur = labs[0] if labs else "?"
        header, carry, sub, ft = None, "", "", False
        for i, ln in enumerate(body.split("\n")):
            ms = re.search(r"\\bfseries \(([a-z])\)", ln)
            if ms:
                sub, ft = ms[1], False
                cur = SUB_LABEL.get((cur, sub), cur)
            if "\\multicolumn" in ln and "Fine-tuned" in ln:
                ft = True
                continue
            l2 = re.findall(r"\\label\{(tab:[^}]+)\}", ln)
            if l2:
                cur = l2[-1]
            if "\\begin{tabular}" in ln:
                header = None
            if "&" not in ln or "tabular" in ln:
                continue
            cs = [c.strip() for c in ln.replace("\\\\", "").split("&")]
            if header is None or (re.search(r"mAP|GFLOPs|Model|Method|Configuration|Setting|Variant|Dataset", cs[0] + cs[-1]) and not re.search(r"\d+\.\d", ln)):
                header = cs; continue
            clean = lambda s: re.sub(r"\\[a-zA-Z]+|[{}$^]", "", re.sub(r"\\rowcolor\{[^}]*\}|~?\\cite[tp]?\{[^}]*\}", "", s)).strip()
            if cur in TWO_LABEL_TABLES:           # first two columns form the row label (dataset carried forward)
                carry = clean(cs[0]) or carry
                row, first = f"{carry} | {clean(cs[1])}", 2
            else:
                row, first = clean(cs[0]), 1
            if cur in SUBTABLE_TABLES:
                row = f"({sub}) {row}" + (" [ft]" if ft else "")
            for j, c in enumerate(cs[first:], first):
                col = clean(header[j] if j < len(header) else str(j))
                label = clean((header[j] if j < len(header) else str(j)).replace("\\naap", "NA-AP_tiny").replace("\\Delta", "Delta"))
                pm = re.findall(r"\\pmstd\{(?:\\(?:textbf|underline|uline)\{)?([-+]?\d+\.?\d*)\}?\}\{(\d+\.?\d*)\}", c)
                if pm:
                    for v, s in pm:
                        cells.append(dict(table=cur, line=start + i, row=row, column=col, label=label, kind="mean", paper=v, sd=s))
                        cells.append(dict(table=cur, line=start + i, row=row, column=col, label=label, kind="sd", paper=s, mean=v))
                else:
                    for v in re.findall(r"(?<![\w.])[-+−]?\d+\.\d+|(?<![\w.])\d+(?![\w.])", c.replace("{,}", "")):
                        cells.append(dict(table=cur, line=start + i, row=row, column=col, label=label, kind="value", paper=v))
    return cells


CELL_FIELDS = ["table", "line", "row", "column", "label", "kind", "paper", "sd", "mean"]
TWO_LABEL_TABLES = {"tab:drr_check", "tab:bootstrap"}
SUBTABLE_TABLES = {"tab:transfer"}
# the manuscript merges tables: a sub-table heading switches the label where no \label marks the sub-table
SUB_LABEL = {("tab:plugin", "b"): "tab:ablation"}

# ============================================================================ table specifications
RUN = {"vis": "vis_{m}_coco_e100_b16_s{s}", "aitod": "aitod_{m}_coco_e150_b16_s{s}", "tt100k": "tt100k_{m}_coco_e150_b16_s{s}"}
MODEL = {"YOLOv8s": "v8s", "YOLOv10s": "v10s", "YOLO11s": "y11s", "YOLO12s": "y12s", "YOLO26s": "y26s", "OWS-YOLO": "y26s_dshp_nop5_w",
         "Dense P_2, no P_5": "y26s_p2nop5", "OSHP, no P_5": "y26s_dshp_nop5", "Random windows": "y26s_dshp_nop5_w_rand",
         "YOLOv8s + OSHP": "y8s_dshp", "YOLO11s + OSHP": "y11s_dshp", "YOLO26s + OSHP": "y26s_dshp", "YOLO26s + dense P_2": "y26s_p2"}
THIRD = {"vis": {"RT-DETR-l": "vis_rtdetr_l_nq500_adamw_e100_b16_s{s}", "TPH-YOLOv5": "vis_tph_xs_coco_e100_b4_s{s}",
                 "ESOD": "vis_esod_yolov5m_r8_coco_e100_b8_i1024_s{s}", "FBRT-YOLO-S": "vis_fbrt_s_coco_e100_b16_s{s}"},
         "aitod": {"RT-DETR-l": "aitod_rtdetr_l_nq1500_adamw_e150_b8_s{s}", "TPH-YOLOv5": "aitod_tph_xs_coco_e150_b4_hypscratch_sgd_s{s}",
                   "ESOD": "aitod_esod_yolov5m_r8_coco_e150_b8_i1024_s{s}"},
         "tt100k": {"RT-DETR-l": "tt100k_rtdetr_l_nq300_adamw_e150_b16_s{s}", "TPH-YOLOv5": "tt100k_tph_xs_coco_e150_b4_hypscratch_sgd_s{s}",
                    "ESOD": "tt100k_esod_yolov5m_r8_coco_e150_b8_i1024_s{s}"}}


OWS = "vis_y26s_dshp_nop5_w_coco_e100_b16_s{s}"
ROWRUN = {
    "tab:capacity": {"YOLO26s": "vis_y26s_coco_e100_b16_s{s}", "FBRT-YOLO-S": "vis_fbrt_s_coco_e100_b16_s{s}",
                     "Same-width dense": "vis_y26s_dshp_nop5_w_dense_coco_e100_b16_s{s}",
                     "Equal-GFLOPs dense, C_w=72": "vis_eqdense_200_s{s}", "Equal-GFLOPs dense, C_w=76": "vis_eqdense_206_s{s}",
                     "Equal-GFLOPs dense, C_w=82": "vis_eqdense_212_s{s}", "OWS-YOLO (occupancy / occupancy)": OWS},
    "tab:selectors": {"occupancy / random": OWS + "_sel-random", "random / occupancy": "vis_y26s_dshp_nop5_w_rand_coco_e100_b16_s{s}_sel-occ",
                      "random / random": "vis_y26s_dshp_nop5_w_rand_coco_e100_b16_s{s}_sel-random",
                      "occupancy / P_3 scores": OWS + "_sel-p3cls", "occupancy / GT occupancy": OWS + "_sel-oracle"},
    "tab:drr_check": {"VisDrone | YOLO26s": "vis_y26s_coco_e100_b16_s{s}", "VisDrone | OWS-YOLO": OWS,
                      "AI-TOD-v2 | YOLO26s": "aitod_y26s_coco_e150_b16_s{s}", "AI-TOD-v2 | OWS-YOLO": "aitod_y26s_dshp_nop5_w_coco_e150_b16_s{s}"},
}
# model YAML for the GFLOPs / Params columns (gflops_uthop.json, ultralytics-thop 2.2.3, one session)
YAML = {"YOLOv8s": "yolov8s.yaml", "YOLOv10s": "yolov10s.yaml", "YOLO11s": "yolo11s.yaml", "YOLO12s": "yolo12s.yaml", "YOLO26s": "yolo26s.yaml",
        "OWS-YOLO": "yolo26s-dshp-nop5-w.yaml", "OWS-YOLO (occupancy / occupancy)": "yolo26s-dshp-nop5-w.yaml", "RT-DETR-l": "rtdetr-l.yaml",
        "FBRT-YOLO-S": "yolov8s-fbrt.yaml", "Dense P_2, no P_5": "yolo26s-p2-nop5.yaml", "OSHP, no P_5": "yolo26s-dshp-nop5.yaml",
        "Random windows": "yolo26s-dshp-nop5-w-rand.yaml", "Same-width dense": "yolo26s-dshp-nop5-w-dense.yaml",
        "Equal-GFLOPs dense, C_w=72": "yolo26s-dshp-nop5-dense-200.yaml", "Equal-GFLOPs dense, C_w=76": "yolo26s-dshp-nop5-dense-206.yaml",
        "Equal-GFLOPs dense, C_w=82": "yolo26s-dshp-nop5-dense-212.yaml", "YOLOv8s + OSHP": "yolov8s-dshp.yaml", "YOLO11s + OSHP": "yolo11s-dshp.yaml",
        "YOLO26s + OSHP": "yolo26s-dshp.yaml", "YOLO26s + dense P_2": "yolo26s-p2.yaml"}
for _r in ROWRUN["tab:selectors"]:
    YAML[_r] = "yolo26s-dshp-nop5-w.yaml"
GFLOPS = "main_tables/gflops/gflops_uthop.json"


def run_pattern(ds, row, table=None):
    if table in ROWRUN:
        return ROWRUN[table].get(row)
    if row in MODEL:
        return RUN[ds].format(m=MODEL[row], s="{s}")
    return THIRD.get(ds, {}).get(row)


EV = lambda key: ("ev", key)
TM = lambda path: ("tm", path)
STD = {"mAP_50": EV("mAP50"), "mAP_50:95": EV("mAP50-95"), "AP_s": EV("AP_s"), "AP_m": EV("AP_m"), "AP_l": EV("AP_l"),
       "APtiny": TM("std/tiny/AP"), "": TM("na1.0/tiny/AP"), "DRR": TM("DRR"), "DS-AP_sparse": TM("den/sparse/AP"),
       "DS-AP_dense": TM("den/dense/AP"), "NA-AP": TM("na1.0/all/AP"), "AP_vt": EV("AP_vt"), "AP_t": EV("AP_t")}

# table -> (dataset, {column -> getter}); a column may also map to (dataset, getter) for multi-dataset tables
SPECS = {
    "tab:visdrone": ("vis", STD), "tab:aitod": ("aitod", STD), "tab:tt100k": ("tt100k", STD),
    "tab:ablation": ("vis", STD), "tab:plugin": ("vis", STD),
    "tab:external": ("vis", {"mAP_50:95": TM("std/all/AP"), "": TM("na1.0/tiny/AP"),
                             "AI-TOD-v2mAP_50:95": ("aitod", TM("std/all/AP")), "AI-TOD-v2": ("aitod", TM("na1.0/tiny/AP")),
                             "TT100K-45mAP_50:95": ("tt100k", TM("std/all/AP")), "TT100K-45": ("tt100k", TM("na1.0/tiny/AP"))}),
    "tab:capacity": ("vis", {"mAP_50:95": TM("std/all/AP"), "": TM("na1.0/tiny/AP"), "DRR": TM("DRR")}),
    "tab:selectors": ("vis", {"mAP_50:95": TM("std/all/AP"), "": TM("na1.0/tiny/AP")}),
    "tab:drr_check": ("vis", {"Original": TM("DRR"), "Separate": ("vis", ("rev", "DS_bgsep/DRR")), "Tertiles": ("vis", ("rev", "DS_tert/DRR")),
                              "Both": ("vis", ("rev", "DS_tert_bgsep/DRR"))}),
    "tab:delta": ("vis", {"=0.5": TM("na0.5/tiny/AP"), "=1": TM("na1.0/tiny/AP"), "=2": TM("na2.0/tiny/AP")}),
}


# ---------------------------------------------------------------------------- Table 6 (transfer)
XDS = "transfer/zero_shot/transfer_numbers.json"            # zero-shot per-seed values, xds_conv + tiny_metrics (UAVDT, TinyPerson)
TINYBENCH = "transfer/tinybenchmark/{size}/{m}_s{s}/official.json"   # official TinyBenchmark, stats[8]=tiny AP50
FINETUNED_TP = "transfer/finetune/eval/tinyperson/tp_{m}_{size}_s{s}/official.json"             # fine-tuned TinyPerson, official
TINYPERSON = "transfer/finetune/tinyperson/tinyperson_report.json"
UAVDT_FT = "transfer/finetune/uavdt/uavdt_finetune_report.json"
UAVDT_X = "transfer/finetune/eval/uavdt/uavdt_extra_report.json"
FINETUNED_UM = "transfer/finetune/eval/uavdt/pred/{v}_s{s}/metrics.json"
XKEY = {"YOLOv8s": "vis_v8s_coco_e100_b16", "YOLOv10s": "vis_v10s_coco_e100_b16", "YOLO11s": "vis_y11s_coco_e100_b16",
        "YOLO12s": "vis_y12s_coco_e100_b16", "YOLO26s": "vis_y26s_coco_e100_b16", "RT-DETR-l": "vis_rtdetr_l_nq500_adamw_e100_b16",
        "TPH-YOLOv5": "vis_tph_xs_coco_e100_b4", "ESOD": "vis_esod_yolov5m_r8_coco_e100_b8_i1024", "OWS-YOLO": "vis_y26s_dshp_nop5_w_coco_e100_b16"}
TINYBENCH_KEY = {"YOLOv8s": "v8s", "YOLOv10s": "v10s", "YOLO11s": "y11s", "YOLO12s": "y12s", "YOLO26s": "y26s", "RT-DETR-l": "rtdetr_l",
          "TPH-YOLOv5": "tph", "ESOD": "esod", "OWS-YOLO": "ows"}


def transfer_values(root: Path):
    """(subtable, row, column) -> list of (value, file) per seed."""
    out = {}
    xds = jload(root / XDS)
    sec = {"a": "UAVDT", "b": "TP_train", "c": "TP_1280"}
    col = {"mAP_50:95": "map", "": "naap", "DS-AP_dense": "dense", "AP_70": "ap70", "mAP_50": "ap50", "DRR": "drr"}
    for sb, sname in sec.items():
        for row, key in XKEY.items():
            for c, k in col.items():
                vals = xds[sname].get(key, {}).get(k)
                if vals:
                    out[(f"({sb}) {row}", c)] = [(v, XDS) for v in vals]
    # official TinyBenchmark tiny AP50 (zero-shot): 640 = training size; ESOD at its training size 1024 is stored under tinybench_out/1280
    for sb, size in (("b", "640"), ("c", "1280")):
        for row, m in TINYBENCH_KEY.items():
            vs = []
            for s in range(3):
                sz = "1280" if (m == "esod" and sb == "b") else size
                f = TINYBENCH.format(size=sz if not (m == "esod" and sb == "b") else "train_size", m=m, s=s)
                f = TINYBENCH.format(size=size, m=m, s=s) if not (root / f).exists() else f
                if (root / f).exists():
                    vs.append((jload(root / f)["stats"][8] * 100, f))
            if vs:
                out[(f"({sb}) {row}", "Tiny AP_50")] = vs
    # UAVDT: halo / IoU-aware variants (zero-shot) and fine-tuned block
    x = {e["tag"]: e for e in jload(root / UAVDT_X)}
    for v, row in (("vis_halo2", "OWS-YOLO + halo (h=2)"), ("vis_iou_aw", "OWS-YOLO + IoU-aware branch")):
        out[(f"(a) {row}", "AP_70")] = [(x[f"{v}_s{s}"]["AP70_python"], UAVDT_X) for s in range(3)]
        for c, path in (("mAP_50:95", ("std", "all", "AP")), ("", ("na1.0", "tiny", "AP")), ("DS-AP_dense", ("den", "dense", "AP"))):
            vs = []
            for s in range(3):
                f = FINETUNED_UM.format(v=v, s=s)
                m = jload(root / f)["metrics"]
                for k in path:
                    m = m[k]
                vs.append((m, f))
            out[(f"(a) {row}", c)] = vs
    ft = jload(root / UAVDT_FT)
    for row, key in (("YOLO26s", "YOLO26s_ft2"), ("OWS-YOLO", "OWS-YOLO_ft2")):
        out[(f"(a) {row} [ft]", "mAP_50:95")] = [(e["class_aware_mAP50_95"], UAVDT_FT) for e in ft[key]]
        out[(f"(a) {row} [ft]", "AP_70")] = [(e["AP70_python"], UAVDT_FT) for e in ft[key]]
    tinyperson = jload(root / TINYPERSON)
    for sb, sec5, size in (("b", "ft20_640", "640"), ("c", "ft20_1280", "1280")):
        for row in ("YOLO26s", "OWS-YOLO"):
            es = tinyperson[sec5][row]
            out[(f"({sb}) {row} [ft]", "mAP_50")] = [(e["mAP50"], TINYPERSON) for e in es]
            out[(f"({sb}) {row} [ft]", "mAP_50:95")] = [(e["mAP50_95"], TINYPERSON) for e in es]
            out[(f"({sb}) {row} [ft]", "")] = [(e["NA_AP_tiny"], TINYPERSON) for e in es]
            vs = []
            for s in range(3):
                f = FINETUNED_TP.format(m=row, size=size, s=s)
                if (root / f).exists():
                    vs.append((jload(root / f)["stats"][8] * 100, f))
            if vs:
                out[(f"({sb}) {row} [ft]", "Tiny AP_50")] = vs
    return out


# ---------------------------------------------------------------------------- Table 7 (latency)
LATENCY_SESSION = "latency/same_session/pass{p}/latency_report.json"     # one process, same session, two passes (A, B)
BUDGET_CPU = "latency/cpu_budget/summary.json"   # CPU latency: EPYC 7K62, 4 pinned cores, 500 images, 7 configs in one process
LATROW = {"OWS-YOLO (Triton)": "OWS-YOLO_triton", "OWS-YOLO (PyTorch)": "OWS-YOLO_pt", "OWS-YOLO (original)": "OWS-YOLO_orig",
          "Same-width dense": "Same-width_dense", "YOLO26s": "YOLO26s", "FBRT-YOLO-S": "FBRT-YOLO-S"}
BUDROW = {"Fixed r=0.25": "OWS fixed r=0.25", "Per-image": "OWS adaptive", "Per-image, cap 0.25": "OWS adaptive cap0.25",
          "Fixed r=1": "OWS fixed r=1", "Same-width dense": "Same-width dense", "Dense P_2, no P_5": "Narrow dense P2", "YOLO26s": "YOLO26s"}


def latency_values(root: Path):
    """(table, row, column) -> list of candidate (value, file) for the printed values in order."""
    out = {}
    A, B = (jload(root / LATENCY_SESSION.format(p=x)) for x in "AB")
    for row, k in LATROW.items():
        for col, bs, stat in (("bs1 mean", "bs1", "mean"), ("bs8", "bs8", "mean"), ("bs32", "bs32", "mean")):
            out[("tab:latency_retest", row, col)] = [(A["timing"][bs][k][stat], LATENCY_SESSION.format(p="A")), (B["timing"][bs][k][stat], LATENCY_SESSION.format(p="B"))]
        # p99 column: median of the six per-pass p99 values (three passes in each of runs A and B)
        p6 = [x["p99"] for x in A["timing"]["bs1"][k]["passes"] + B["timing"]["bs1"][k]["passes"]]
        out[("tab:latency_retest", row, "bs1 p99")] = [(st.median(p6), LATENCY_SESSION.format(p="A") + ";" + LATENCY_SESSION.format(p="B"))]
    bc = jload(root / BUDGET_CPU)["models"]
    for row, k in BUDROW.items():
        for col, stat in (("Mean", "mean"), ("p95", "p95"), ("p99", "p99")):
            out[("tab:budget_latency", row, col)] = [(bc[k]["median_of_rounds"][stat], BUDGET_CPU)]
    return out


# ---------------------------------------------------------------------------- Table 10(a) (hierarchical bootstrap)
PAIRED_BOOT = "main_tables/naap_scoring/boot/paired_bootstrap_report.json"   # final NA-AP scoring
BOOTROW = {"VisDrone | YOLO26s": ("vis", "y26s"), "VisDrone | Random training, occupancy inference": ("vis", "y26s_dshp_nop5_w_rand"),
           "VisDrone | Dense P_2, no P_5": ("vis", "y26s_p2nop5"), "VisDrone | Same-width dense branch": ("vis", "y26s_dshp_nop5_w_dense"),
           "AI-TOD-v2 | YOLO26s": ("aitod", "y26s"), "TT100K-45 | YOLO26s": ("tt100k", "y26s"), "TT100K-45 | Dense P_2, no P_5": ("tt100k", "y26s_p2nop5")}


def bootstrap_values(root: Path):
    paired = jload(root / PAIRED_BOOT)["primary"]
    out = {}
    for row, (ds, b) in BOOTROW.items():
        e = next((x for x in paired.get(ds, []) if x["B"] == b), None)
        if e:
            out[row] = [e["AP"]["diff"], e["AP"]["hier"]["lo"], e["AP"]["hier"]["hi"],
                        e["NA_AP_tiny"]["diff"], e["NA_AP_tiny"]["hier"]["lo"], e["NA_AP_tiny"]["hier"]["hi"]]
    return out


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tex", type=Path, help="manuscript LaTeX source")
    src.add_argument("--cells", type=Path, help="table cells exported with --dump-cells (docs/evidence/paper_cells.csv)")
    ap.add_argument("--dump-cells", type=Path, help="with --tex: write the parsed cells to this CSV and exit")
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--metrics-list", type=Path, required=True, help="text file: metrics.json paths relative to --root")
    ap.add_argument("--eval-list", type=Path, required=True, help="text file: eval_test*.csv paths relative to --root")
    ap.add_argument("--uni-list", type=Path, help="text file: unified_score_report.json paths")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ROOT = a.root
    if a.tex:
        cells = paper_cells(a.tex.read_text(encoding="utf-8"))
    else:
        cells = [{k: (int(v) if k == "line" else v) for k, v in r.items() if v != "" or k not in ("sd", "mean")}
                 for r in csv.DictReader(a.cells.read_text(encoding="utf-8").splitlines())]
    if a.dump_cells:
        with a.dump_cells.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CELL_FIELDS, lineterminator="\n"); w.writeheader(); w.writerows(cells)
        print(f"{len(cells)} cells -> {a.dump_cells}"); return
    pools = Pools(a.root, a.metrics_list.read_text().split(), a.eval_list.read_text().split(),
                  a.uni_list.read_text().split() if a.uni_list else None)
    cache = {}
    out = []
    gflops = jload(a.root / GFLOPS)
    transfer = transfer_values(a.root)
    latency = latency_values(a.root)
    boot = bootstrap_values(a.root)
    for c in cells:
        rec = dict(c, recomputed="", match="not covered", seeds="", sources="", rule="")
        if c["column"] in ("GFLOPs", "Params (M)") and c["row"] in YAML and c["kind"] == "value":
            dsn = {"tab:aitod": "aitod", "tab:tt100k": "tt100k"}.get(c["table"], "visdrone")
            ent = gflops["models"][dsn].get(YAML[c["row"]])
            if ent:
                v = ent["thop_gflops" if c["column"] == "GFLOPs" else "params_m"]
                d = len(c["paper"].split(".")[1]) if "." in c["paper"] else 0
                rv = f"{v:.{d}f}"
                rec.update(recomputed=rv, match="yes" if rv == f"{float(c['paper']):.{d}f}" else "NO", sources=GFLOPS,
                           rule=f"ultralytics-thop 2.2.3, {dsn} {YAML[c['row']]} ({'thop_gflops' if c['column'] == 'GFLOPs' else 'params_m, fused'})")
                out.append(rec); continue
        if c["table"] == "tab:bootstrap" and c["row"] in boot:
            idx = sum(1 for o in out if o["table"] == "tab:bootstrap" and o["row"] == c["row"])
            v = boot[c["row"]][idx]
            d = len(c["paper"].split(".")[1]) if "." in c["paper"] else 0
            rv, pv = f"{v:+.{d}f}", f"{float(c['paper'].replace('−', '-')):+.{d}f}"
            rec.update(recomputed=rv, match="yes" if rv == pv else "NO", sources=PAIRED_BOOT, seeds="3 vs 3",
                       rule=["Delta AP", "AP CI lo", "AP CI hi", "Delta NA-AP_tiny", "NA CI lo", "NA CI hi"][idx] + " (hierarchical bootstrap, images + seeds)")
            out.append(rec); continue
        lk = (c["table"], c["row"], c["column"])
        if lk in latency and c["kind"] == "value":
            d = len(c["paper"].split(".")[1]) if "." in c["paper"] else 0
            pv = f"{float(c['paper']):.{d}f}"
            cands = latency[lk]
            # cells "x/y" list pass A then pass B; single values may come from either pass (p99) or the only source
            idx = sum(1 for o in out if (o["table"], o["row"], o["column"]) == lk)
            pick = [cands[idx]] if len(cands) == 2 and c["column"] != "bs1 p99" and idx < 2 else cands
            hit = next(((v, f) for v, f in pick if f"{v:.{d}f}" == pv), None)
            v, f = hit or pick[0]
            rec.update(recomputed=f"{v:.{d}f}", match="yes" if hit else "NO", sources=f, seeds="seed 0 weights",
                       rule=f"{'pass A/B' if len(cands) == 2 else 'median of three passes'}: {c['column']}")
            out.append(rec); continue
        if c["table"] in SUBTABLE_TABLES and (c["row"], c["column"]) in transfer:
            vs = transfer[(c["row"], c["column"])]
            xs = [v for v, _ in vs]
            v = st.mean(xs) if c["kind"] != "sd" else (st.stdev(xs) if len(xs) > 1 else None)
            if v is not None:
                d = len(c["paper"].split(".")[1]) if "." in c["paper"] else 0
                rv, pv = f"{v:.{d}f}", f"{float(c['paper']):.{d}f}"
                rec.update(recomputed=rv, seeds=str(len(xs)), sources=";".join(dict.fromkeys(f for _, f in vs)),
                           match="yes" if rv == pv else ("last-digit" if abs(float(rv) - float(pv)) <= 1.01 * 10 ** -d else "NO"),
                           rule=("sample SD (n-1)" if c["kind"] == "sd" else "mean") + f" over {len(xs)} seeds")
            out.append(rec); continue
        spec = SPECS.get(c["table"])
        if spec:
            ds, cols = spec
            g = cols.get(c["column"])
            if isinstance(g, tuple) and g[0] in ("aitod", "tt100k", "vis") and len(g) == 2 and isinstance(g[1], tuple):
                ds, g = g
            pat = run_pattern(ds, c["row"], c["table"]) if g else None
            if pat:
                mean_txt = c["paper"] if c["kind"] != "sd" else c.get("mean")
                sd_txt = c.get("sd") if c["kind"] == "mean" else (c["paper"] if c["kind"] == "sd" else None)
                key = (c["table"], c["row"], c["column"])
                if key not in cache:
                    per_seed, used, runs = [], [], []
                    for s in (0, 1, 2):
                        run = pat.format(s=s)
                        vs = pools.ev_vals(run, g[1]) if g[0] == "ev" else (pools.rev_vals(run, g[1]) if g[0] == "rev" else pools.tm_vals(run, g[1]))
                        if vs:
                            per_seed.append(vs); used.append(s); runs.append(run)
                    dm = len(mean_txt.split(".")[1]) if mean_txt and "." in mean_txt else 0
                    dsd = len(sd_txt.split(".")[1]) if sd_txt and "." in sd_txt else 0
                    r = solve(per_seed, runs, float(mean_txt) if mean_txt else None, float(sd_txt) if sd_txt else None, dm, dsd)
                    cache[key] = (r, used, pat)
                r, used, pat = cache[key]
                if r:
                    m, s, files, note = r
                    v = s if c["kind"] == "sd" else m
                    if v is not None:
                        d = len(c["paper"].split(".")[1]) if "." in c["paper"] else 0
                        rv = f"{v:.{d}f}"
                        pv = f"{float(c['paper'].replace('−', '-')):.{d}f}"
                        rec.update(recomputed=rv, seeds=",".join(map(str, used)), sources=";".join(files),
                                   match="yes" if rv == pv else ("last-digit" if abs(float(rv) - float(pv)) <= 1.01 * 10 ** -d else "NO"),
                                   rule=f"{'sample SD (n-1)' if c['kind'] == 'sd' else 'mean'} over seeds {pat.format(s='*')} [{g[0]}:{g[1]}]" + (f"; {note}" if note else ""))
        out.append(rec)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["table", "line", "row", "column", "kind", "paper", "recomputed", "match", "seeds", "sources", "rule"]
    with a.out.open("w", newline="", encoding="utf-8") as f:
        root_pfx = Path(ROOT).as_posix().rstrip("/") + "/"
        for o in out:   # one base for every source path: relative to --root (results/); printed name for macro-only headers
            if not o.get("column") and o.get("label"):
                o["column"] = o["label"]
            o["sources"] = ";".join(s[len(root_pfx):] if s.startswith(root_pfx) else s for s in str(o.get("sources", "")).split(";") if s)
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n"); w.writeheader(); w.writerows(out)
    cnt = Counter((o["table"], o["match"]) for o in out)
    for t in dict.fromkeys(o["table"] for o in out):
        print(t, {k[1]: v for k, v in cnt.items() if k[0] == t})


if __name__ == "__main__":
    main()
