"""TIDE-style error decomposition (own implementation of the definitions of Bolya et al., ECCV 2020, no dependency on tidecv): VisDrone test-dev, AP50.
Each false positive is assigned to one type (foreground threshold t_f=0.5, background threshold t_b=0.1, IoU always with original-image ground truth):
- Cls: IoU >= t_f with a ground truth of another class;
- Loc: t_b <= IoU < t_f with a ground truth of the same class;
- Both: t_b <= IoU < t_f with a ground truth of another class (not Loc);
- Dupe: IoU >= t_f with a same-class ground truth that is already matched by a higher-scoring box;
- Bkg: IoU < t_b with every ground truth.
Miss: ground truths that are neither matched nor "claimed" by a Cls / Loc false positive.
Delta AP: each error type is fixed separately by an oracle and AP50 recomputed (Cls corrected to the right class, Loc replaced by the ground-truth box, removed if that ground truth is already matched; Both, Dupe, Bkg removed; Miss removed from the ground truth); Delta AP = after - before.
The evaluation uses the multi_label NMS output (as in the main table), so one box can carry several classes; hence many Cls false positives, and a large Delta AP for Cls is a property of this protocol.
Also counts false positives and misses per type at score >= 0.3 by sqrt(area) bin (<8, 8-16, 16-32, >=32 original pixels), and records the (predicted class, true class) pairs of Cls false positives.
Usage: python tools/eval/tide_err.py --pred-root results/err_analysis/pred --data datasets/VisDrone --out results/err_analysis/tide
"""
import argparse
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from coco_eval import build_gt  # noqa: E402

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
TF, TB, MAXDET, SHOW = 0.5, 0.1, 500, 0.3
TYPES = ["Cls", "Loc", "Both", "Dupe", "Bkg", "Miss"]
BINS = [(0, 8, "<8"), (8, 16, "8-16"), (16, 32, "16-32"), (32, 1e9, ">=32")]


def iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt, rb = np.maximum(a[:, None, :2], b[:, :2]), np.minimum(a[:, None, 2:], b[:, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    ar = lambda x: (x[:, 2:] - x[:, :2]).prod(-1)
    return inter / (ar(a)[:, None] + ar(b) - inter + 1e-12)


def ap101(scores, tp, n_gt):
    if n_gt == 0:
        return None
    if len(scores) == 0:
        return 0.0
    o = np.argsort(-scores, kind="stable")
    tp = tp[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-12)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    q = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in q]))


def evaluate(imgs):
    """imgs: per image (gb, gc, keep_gt, db, ds, dc). Standard greedy matching (per class by descending score, to the unmatched same-class ground truth with the largest IoU); returns mAP50."""
    per = {c: ([], [], 0) for c in range(len(NAMES))}
    S, T, N = {c: [] for c in per}, {c: [] for c in per}, Counter()
    for gb, gc, keep, db, ds, dc in imgs:
        for c in np.unique(np.concatenate([gc[keep], dc])).astype(int):
            g = gb[(gc == c) & keep]
            m = dc == c
            d, s = db[m], ds[m]
            N[c] += len(g)
            o = np.argsort(-s, kind="stable")
            d, s = d[o], s[o]
            M = iou(d, g)
            used = np.zeros(len(g), bool)
            tp = np.zeros(len(d), bool)
            if len(g):
                for i in np.flatnonzero(M.max(1) >= TF):  # the other predictions have IoU < t_f with every same-class ground truth, so they are false positives
                    cand = np.where(used, -1, M[i])
                    j = int(cand.argmax())
                    if cand[j] >= TF:
                        used[j] = tp[i] = True
            S[c].append(s)
            T[c].append(tp)
    aps = [ap101(np.concatenate(S[c]) if S[c] else np.zeros(0), np.concatenate(T[c]) if T[c] else np.zeros(0, bool), N[c]) for c in per]
    aps = [a for a in aps if a is not None]
    return float(np.mean(aps)) * 100


def classify(gb, gc, db, ds, dc):
    """Label each prediction per image as TP / error type; also return the ground truths claimed by Cls/Loc, the ground truths actually matched, and the target ground truths for the Loc/Cls fixes."""
    n = len(db)
    lab = np.array(["Bkg"] * n, dtype=object)
    tgt = np.full(n, -1)
    matched = np.zeros(len(gb), bool)
    if n == 0 or len(gb) == 0:
        return lab, tgt, matched, matched.copy()
    M = iou(db, gb)
    S = dc[:, None] == gc[None, :]
    sM, oM = np.where(S, M, -1), np.where(~S, M, -1)
    smax, omax = sM.max(1), oM.max(1)
    for i in sorted(np.flatnonzero(smax >= TF), key=lambda i: -ds[i]):  # standard matching: by descending score to the unmatched same-class ground truth with the largest IoU
        cand = np.where(matched, -1, sM[i])
        j = int(cand.argmax())
        if cand[j] >= TF:
            matched[j] = True
            lab[i], tgt[i] = "TP", j
        else:
            lab[i] = "Dupe"
    rest = smax < TF
    cls = rest & (omax >= TF)
    loc = rest & ~cls & (smax >= TB)
    both = rest & ~cls & ~loc & (omax >= TB)
    lab[cls], tgt[cls] = "Cls", oM[cls].argmax(1)
    lab[loc], tgt[loc] = "Loc", sM[loc].argmax(1)
    lab[both] = "Both"
    claimed = matched.copy()
    m = (lab == "Cls") | (lab == "Loc")
    claimed[tgt[m]] = True
    return lab, tgt, matched, claimed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-root", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    gt, name2id = build_gt(a.data, "test")
    id2name = {v: k for k, v in name2id.items()}
    G = {}
    for an in gt["annotations"]:
        x, y, w, h = an["bbox"]
        G.setdefault(an["image_id"], []).append((x, y, x + w, y + h, an["category_id"] - 1))
    res = {}
    for d in sorted(p for p in a.pred_root.iterdir() if (p / "predictions.json").exists()):
        P = {}
        for q in json.loads((d / "predictions.json").read_text()):
            iid = name2id[q.get("file_name") or f"{q['image_id']}.jpg"]
            x, y, w, h = q["bbox"]
            P.setdefault(iid, []).append((x, y, x + w, y + h, q["score"], q["category_id"] - 1))
        base, fixes = [], {t: [] for t in TYPES}
        cnt = {t: Counter() for t in TYPES}
        conf = Counter()
        for iid in id2name:
            g = np.array(G.get(iid, []), float).reshape(-1, 5)
            p = np.array(sorted(P.get(iid, []), key=lambda r: -r[4])[:MAXDET], float).reshape(-1, 6)
            gb, gc = g[:, :4], g[:, 4].astype(int)
            db, ds, dc = p[:, :4], p[:, 4], p[:, 5].astype(int)
            keep = np.ones(len(gb), bool)
            lab, tgt, matched, claimed = classify(gb, gc, db, ds, dc)
            base.append((gb, gc, keep, db, ds, dc))
            side_g = np.sqrt((gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])) if len(gb) else np.zeros(0)
            # oracle fixes
            # Cls / Loc: corrected class / replaced by the ground-truth box; removed if that ground truth is already matched (as in TIDE, so the fix does not create a duplicate)
            for t, col in (("Cls", "c"), ("Loc", "b")):
                m = lab == t
                drop = m & (tgt >= 0) & matched[np.clip(tgt, 0, None)] if len(gb) else m
                fb, fc = db.copy(), dc.copy()
                fix = m & ~drop
                if col == "c":
                    fc[fix] = gc[tgt[fix]]
                else:
                    fb[fix] = gb[tgt[fix]]
                k = ~drop
                fixes[t].append((gb, gc, keep, fb[k], ds[k], fc[k]))
            for t in ("Both", "Dupe", "Bkg"):
                k = lab != t
                fixes[t].append((gb, gc, keep, db[k], ds[k], dc[k]))
            fixes["Miss"].append((gb, gc, claimed, db, ds, dc))  # unclaimed ground truths removed from the evaluation
            # counts (score >= SHOW)
            vis = ds >= SHOW
            M = iou(db, gb)
            for i in np.flatnonzero(vis & (lab != "TP")):
                s = side_g[int(M[i].argmax())] if len(gb) else 0  # false positives binned by the size of the nearest ground truth (Bkg recorded as bkg)
                key = "bkg" if lab[i] == "Bkg" else next(b[2] for b in BINS if b[0] <= s < b[1])
                cnt[lab[i]][key] += 1
                if lab[i] == "Cls":
                    conf[(NAMES[dc[i]], NAMES[gc[tgt[i]]])] += 1
            _, _, matched_v, claimed_v = classify(gb, gc, db[vis], ds[vis], dc[vis])
            for j in np.flatnonzero(~claimed_v):
                cnt["Miss"][next(b[2] for b in BINS if b[0] <= side_g[j] < b[1])] += 1
        ap0 = evaluate(base)
        r = {"AP50": round(ap0, 3), "dAP50": {t: round(evaluate(fixes[t]) - ap0, 3) for t in TYPES},
             "counts_at_0.3": {t: dict(cnt[t]) for t in TYPES}, "cls_confusion_at_0.3": {f"{p}->{g}": v for (p, g), v in conf.most_common(15)}}
        res[d.name] = r
        print(d.name, r["AP50"], r["dAP50"], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    g = {}
    for n, r in res.items():
        g.setdefault(n[:-3], []).append(r)
    L = ["| method | AP50 | " + " | ".join(f"ΔAP {t}" for t in TYPES) + " |", "|---|---|" + "---|" * len(TYPES)]
    for b, rs in g.items():
        f = lambda xs: f"{st.mean(xs):.2f}±{st.stdev(xs):.2f}" if len(xs) > 1 else f"{xs[0]:.2f}"
        L.append(f"| {b} ({len(rs)}) | {f([r['AP50'] for r in rs])} | " + " | ".join(f([r['dAP50'][t] for r in rs]) for t in TYPES) + " |")
    L += ["", "counts at score >= 0.3 (mean over seeds):"]
    for b, rs in g.items():
        for t in TYPES:
            keys = sorted({k for r in rs for k in r["counts_at_0.3"][t]})
            L.append(f"- {b} {t}: " + ", ".join(f"{k} {st.mean(r['counts_at_0.3'][t].get(k, 0) for r in rs):.0f}" for k in keys))
        tot = Counter()
        for r in rs:
            tot.update(r["cls_confusion_at_0.3"])
        L.append(f"- {b} top 8 class confusions (sum over three seeds): " + ", ".join(f"{k} {v}" for k, v in tot.most_common(8)))
    a.out.with_suffix(".md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
