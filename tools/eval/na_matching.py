"""Noise-aware COCO matching with unchanged raw-overlap priority.

Eligibility is evaluated separately at each nominal IoU threshold. The C++
matcher receives raw overlaps for eligible pairs and -1 for other pairs, with
an internal threshold of zero. Its per-image records are joined along the
threshold dimension, so ordinary accumulation and image bootstrap reuse them.
"""

import copy
import time

import numpy as np
from faster_coco_eval import COCOeval_faster
import faster_coco_eval.faster_eval_api_cpp as _C
from faster_coco_eval.version import __version__ as _FCE_VERSION


NA_MATCHER_VERSION = "na_raw_priority_v1"
_SUPPORTED_FCE_VERSIONS = {"1.8.0"}
_THRESHOLD_FIELDS = (0, 1, 4, 5)


def iou_shift(w: np.ndarray, h: np.ndarray, delta: float) -> np.ndarray:
    """IoU of a w-by-h box with itself shifted by delta on both axes."""
    inter = np.clip(w - delta, 0, None) * np.clip(h - delta, 0, None)
    return inter / (2 * w * h - inter)


def _check_dependency():
    # ImageEvaluation's pickle layout is private: fail rather than silently
    # reinterpret a different dependency version's matching records.
    if _FCE_VERSION not in _SUPPORTED_FCE_VERSIONS:
        raise RuntimeError(
            f"{NA_MATCHER_VERSION} requires faster-coco-eval 1.8.0; found {_FCE_VERSION}."
        )
    empty = _C.ImageEvaluation().__getstate__()
    if empty != ([], [], [], [], [], []):
        raise RuntimeError("Unsupported faster-coco-eval ImageEvaluation state layout.")


def _record_state(record, threshold_count):
    state = record.__getstate__()
    if not isinstance(state, tuple) or len(state) != 6 or not all(isinstance(v, list) for v in state):
        raise RuntimeError("Unsupported faster-coco-eval ImageEvaluation state layout.")
    detections, ground_truths = len(state[2]), len(state[3])
    expected = (threshold_count * detections, threshold_count * ground_truths, threshold_count * detections)
    if (len(state[0]), len(state[1]), len(state[4])) != expected:
        raise RuntimeError("Unexpected faster-coco-eval matching-record dimensions.")
    if any(len(match) != 3 for match in state[5]):
        raise RuntimeError("Unexpected faster-coco-eval matched-overlap record layout.")
    return state


def _merge_records(merged, current, previous_thresholds):
    """Extend C++ records one at a time, without retaining Python states for a dataset."""
    if merged is None:
        for record in current:
            _record_state(record, 1)
        return current
    if len(merged) != len(current):
        raise RuntimeError("NA per-threshold record counts differ.")
    for index, record in enumerate(current):
        old = _record_state(merged[index], previous_thresholds)
        new = _record_state(record, 1)
        if old[2] != new[2] or old[3] != new[3]:
            raise RuntimeError("NA per-threshold detection ordering or GT ignore flags differ.")
        for field in _THRESHOLD_FIELDS:
            old[field].extend(new[field])
        joined = _C.ImageEvaluation.__new__(_C.ImageEvaluation)
        joined.__setstate__(old)
        merged[index] = joined
    return merged


def evaluate_na(ev, delta: float, floor: float = 0.0, *, image_batch_size: int = 32):
    """Populate COCO-compatible NA records, retaining the caller's nominal thresholds.

    Batching limits temporary masked matrices and one-threshold records. Raw
    matrices stay in ``ev.ious`` as in the base evaluator. Crowd overlap,
    ignore/area handling, stable ties, and maxDets are delegated to C++.
    """
    delta, floor = float(delta), float(floor)
    if not np.isfinite(delta) or delta < 0:
        raise ValueError("NA delta must be finite and nonnegative.")
    if not np.isfinite(floor) or not 0 <= floor <= 1:
        raise ValueError("NA floor must be between zero and one.")
    if delta == 0:
        return COCOeval_faster.evaluate(ev)
    _check_dependency()
    if ev.params.iouType != "bbox":
        raise ValueError("Noise-aware matching supports bbox evaluation only.")
    if isinstance(image_batch_size, bool) or not isinstance(image_batch_size, int) or image_batch_size < 1:
        raise ValueError("image_batch_size must be a positive integer.")

    tic = time.time()
    p = ev.params
    thresholds = np.asarray(p.iouThrs, dtype=float)
    if thresholds.ndim != 1 or not len(thresholds) or not np.all(np.isfinite(thresholds)) or np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError("NA nominal IoU thresholds must be a nonempty vector in [0, 1].")
    p.imgIds = list(np.unique(p.imgIds))
    if p.useCats:
        p.catIds = list(np.unique(p.catIds))
    p.maxDets = sorted(p.maxDets)
    p.iouThrs = thresholds.copy()
    ev._prepare()
    ev.ious = {}
    ev.eval = {}
    ev.matched = False
    ev._paramsEval = copy.deepcopy(p)
    ev.na_matcher_version = NA_MATCHER_VERSION
    cat_ids = p.catIds if p.useCats else [-1]
    n_images, n_areas, n_categories = len(p.imgIds), len(p.areaRng), len(cat_ids)
    records = [None] * (n_images * n_areas * n_categories)
    nonempty_pairs = getattr(ev, "_nonempty_iou_pairs", None)

    for begin in range(0, n_images, image_batch_size):
        image_ids = p.imgIds[begin:begin + image_batch_size]
        raw, caps = [], []
        for image_id in image_ids:
            image_raw, image_caps = [], []
            for category_id in cat_ids:
                pair = (image_id, category_id)
                overlaps = []
                if nonempty_pairs is None or pair in nonempty_pairs:
                    # Call the base implementation explicitly: no NA or NWD
                    # transformation may alter the priority matrix.
                    overlaps = COCOeval_faster.computeIoU(ev, image_id, category_id)
                ev.ious[pair] = overlaps
                overlaps = np.asarray(overlaps, dtype=float)
                cap = np.empty(0, dtype=float)
                if overlaps.size:
                    gt = ev.gt_dataset.get_instances(
                        [image_id], [category_id] if p.useCats else p.catIds, bool(p.useCats)
                    )[0][0]
                    wh = np.asarray([g["bbox"][2:4] for g in gt], dtype=float)
                    if np.any(~np.isfinite(wh)) or np.any(wh <= 0):
                        raise ValueError("NA matching requires finite positive GT box widths and heights.")
                    cap = np.maximum(iou_shift(wh[:, 0], wh[:, 1], delta), floor)
                    if overlaps.ndim != 2 or overlaps.shape[1] != len(cap) or not np.all(np.isfinite(overlaps)):
                        raise RuntimeError("NA raw overlaps do not align with GT annotations.")
                image_raw.append(overlaps)
                image_caps.append(cap)
            raw.append(image_raw)
            caps.append(image_caps)

        merged = None
        batch_count = len(image_ids)
        for threshold_index, nominal_threshold in enumerate(thresholds):
            masked = [
                [np.where(u >= np.minimum(nominal_threshold, cap)[None, :], u, -1.0) if u.size else []
                 for u, cap in zip(image_raw, image_caps)]
                for image_raw, image_caps in zip(raw, caps)
            ]
            current = _C.COCOevalEvaluateImages(
                p.areaRng, p.maxDets[-1], [0.0], masked,
                ev.gt_dataset, ev.dt_dataset, image_ids, p.catIds, bool(p.useCats),
            )
            del masked
            if len(current) != n_categories * n_areas * batch_count:
                raise RuntimeError("Unexpected NA per-image record count.")
            merged = _merge_records(merged, current, threshold_index)
            del current
        for category_area in range(n_categories * n_areas):
            source = category_area * batch_count
            target = category_area * n_images + begin
            records[target:target + batch_count] = merged[source:source + batch_count]
        del merged

    ev._evalImgs_cpp = records
    if not ev.separate_eval:
        ev.eval = _C.COCOevalAccumulate(ev._paramsEval, records)
    ev.print_function(f"NA evaluation ({NA_MATCHER_VERSION}) finished in {time.time() - tic:0.2f}s.")
