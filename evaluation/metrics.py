"""Ranking metrics. No published scores are stored here."""

from __future__ import annotations

import numpy as np


def auroc(y_true, y_score) -> float:
    """Area under the ROC curve by the Mann-Whitney statistic, with tie ranks."""
    labels = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=np.float64)
    if labels.shape[0] != scores.shape[0]:
        raise ValueError("labels and scores must have the same length.")
    if labels.size == 0 or not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must be 0 or 1.")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite.")
    positive = int(np.sum(labels == 1))
    negative = int(np.sum(labels == 0))
    if positive == 0 or negative == 0:
        raise ValueError("AUROC requires at least one positive and one negative label.")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(labels.shape[0], dtype=np.float64)
    start = 0
    while start < labels.shape[0]:
        end = start + 1
        while end < labels.shape[0] and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    positive_rank_sum = float(ranks[labels == 1].sum())
    return (positive_rank_sum - positive * (positive + 1) / 2.0) / (positive * negative)


def confusion_counts(labels, predictions) -> dict[str, int]:
    """Count true and false decisions. Predictions use 1 for anomaly."""
    labels = np.asarray(labels).astype(np.int64)
    predictions = np.asarray(predictions).astype(np.int64)
    if labels.shape != predictions.shape:
        raise ValueError("labels and predictions must have the same shape.")
    if labels.size == 0 or not np.isin(labels, (0, 1)).all() or not np.isin(predictions, (0, 1)).all():
        raise ValueError("labels and predictions must be 0 or 1.")
    true_positive = int(np.sum((labels == 1) & (predictions == 1)))
    false_positive = int(np.sum((labels == 0) & (predictions == 1)))
    true_negative = int(np.sum((labels == 0) & (predictions == 0)))
    false_negative = int(np.sum((labels == 1) & (predictions == 0)))
    return {
        "tp": true_positive,
        "fp": false_positive,
        "tn": true_negative,
        "fn": false_negative,
    }


def precision_recall_f1(counts: dict[str, int]) -> dict[str, float | None]:
    """Precision is undefined when nothing is predicted anomalous."""
    predicted_positive = counts["tp"] + counts["fp"]
    actual_positive = counts["tp"] + counts["fn"]
    precision = None if predicted_positive == 0 else counts["tp"] / predicted_positive
    recall = None if actual_positive == 0 else counts["tp"] / actual_positive
    if precision is None or recall is None or precision + recall == 0:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def best_f1_threshold(labels, scores) -> float:
    """Highest score at which predicting score >= threshold maximizes F1.

    The search uses the same labels it reports, so the threshold is optimistic
    and is not a held-out operating point.
    """
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isin(labels, (0, 1)).all() or int(np.sum(labels == 1)) == 0:
        raise ValueError("F1 threshold search needs anomalous labels.")
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    scores = scores[order]
    positive_total = int(np.sum(labels == 1))
    true_positive = 0
    false_positive = 0
    best_f1 = -1.0
    best_threshold = float(scores[0])
    index = 0
    while index < labels.shape[0]:
        end = index + 1
        while end < labels.shape[0] and scores[end] == scores[index]:
            end += 1
        true_positive += int(np.sum(labels[index:end] == 1))
        false_positive += int(np.sum(labels[index:end] == 0))
        rates = precision_recall_f1(
            {"tp": true_positive, "fp": false_positive, "tn": 0, "fn": positive_total - true_positive}
        )
        f1 = rates["f1"] if rates["f1"] is not None else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(scores[index])
        index = end
    return best_threshold


def decision_summary(labels, scores, threshold: float | None = None) -> dict:
    """AUROC plus thresholded precision, recall, F1, and a confusion matrix.

    AUROC does not use a threshold. Precision, recall, F1, and the confusion
    matrix do. When ``threshold`` is omitted, the threshold is the one that
    maximizes F1 on these same labels. That selection is reported in
    ``threshold_source`` and must not be treated as a deployment threshold.
    """
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positive = int(np.sum(labels == 1)) if labels.size else 0
    negative = int(np.sum(labels == 0)) if labels.size else 0
    if positive == 0 or negative == 0:
        return {
            "auroc": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "threshold": None,
            "threshold_source": None,
            "confusion_matrix": None,
            "unavailable_reason": (
                "Precision, recall, F1, AUROC, and the confusion matrix need "
                "both normal and anomalous ground-truth labels. "
                f"This split has {positive} anomalous and {negative} normal labels."
            ),
        }
    if threshold is None:
        chosen = best_f1_threshold(labels, scores)
        source = "f1_max_on_this_split"
        note = (
            "The threshold maximizes F1 on the same labels used for the report. "
            "It is an optimistic summary, not a threshold chosen on held-out data."
        )
    else:
        chosen = float(threshold)
        source = "configured_threshold"
        note = "The threshold comes from evaluation.image_threshold in the config."
    predictions = (scores >= chosen).astype(np.int64)
    counts = confusion_counts(labels, predictions)
    rates = precision_recall_f1(counts)
    reason = None
    if rates["precision"] is None:
        reason = "Precision and F1 are undefined because no sample was predicted anomalous at this threshold."
    return {
        "auroc": auroc(labels, scores),
        "precision": rates["precision"],
        "recall": rates["recall"],
        "f1": rates["f1"],
        "threshold": chosen,
        "threshold_source": source,
        "threshold_note": note,
        "confusion_matrix": {
            "labels": ["normal", "anomaly"],
            "matrix": [[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]],
            "counts": counts,
        },
        "unavailable_reason": reason,
    }


def stratified_subsample(labels, scores, max_count: int, seed: int):
    """Keep class balance when a pixel sample would exceed ``max_count``."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if labels.shape[0] <= max_count:
        return labels, scores, False
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if positive.size == 0 or negative.size == 0:
        raise ValueError("Cannot subsample pixel scores without both classes.")
    rng = np.random.default_rng(seed)
    positive_count = int(round(max_count * positive.size / labels.shape[0]))
    positive_count = min(max(positive_count, 1), positive.size, max_count - 1)
    negative_count = min(max_count - positive_count, negative.size)
    chosen = np.concatenate(
        [
            rng.choice(positive, size=positive_count, replace=False),
            rng.choice(negative, size=negative_count, replace=False),
        ]
    )
    return labels[chosen], scores[chosen], True


def label_regions(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 8-connected components. Background stays 0.

    The neighbourhood is the 3x3 block used by the MVTec evaluation scripts,
    not SciPy's default 4-connected cross.
    """
    binary = np.asarray(mask) != 0
    if binary.ndim != 2:
        raise ValueError("mask must be 2D.")
    height, width = binary.shape
    labels = np.zeros((height, width), dtype=np.int32)
    count = 0
    for y in range(height):
        for x in range(width):
            if not binary[y, x] or labels[y, x] != 0:
                continue
            count += 1
            stack = [(y, x)]
            labels[y, x] = count
            while stack:
                cy, cx = stack.pop()
                y0 = cy - 1 if cy else 0
                x0 = cx - 1 if cx else 0
                y1 = cy + 2 if cy + 1 < height else height
                x1 = cx + 2 if cx + 1 < width else width
                for ny in range(y0, y1):
                    for nx in range(x0, x1):
                        if binary[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = count
                            stack.append((ny, nx))
    return labels, count


def au_pro(anomaly_maps, ground_truth_masks, fpr_limit: float = 0.3) -> dict:
    """Normalised area under the per-region overlap curve up to ``fpr_limit``.

    For each threshold, PRO is the mean, over ground-truth regions, of the
    fraction of that region predicted anomalous. Regions are 8-connected
    components and each region has equal weight. The false positive rate is
    the fraction of normal pixels predicted anomalous, pooled over the images,
    including images with an empty mask.

    The curve follows every distinct anomaly score. Pixels that share a score
    are applied together. The curve starts at (0, 0) and ends at (1, 1). The
    reported value is the trapezoidal integral from FPR 0 to ``fpr_limit``,
    divided by ``fpr_limit``. A perfect localisation scores 1.
    """
    fprs, pros, info = pro_curve(anomaly_maps, ground_truth_masks)
    return {
        "pro": integrate_pro(fprs, pros, fpr_limit),
        "fpr_limit": float(fpr_limit),
        "regions": info["regions"],
        "ok_pixels": info["ok_pixels"],
        "connectivity": 8,
        "normalization": "trapezoid_integral_divided_by_fpr_limit",
    }


def pro_curve(anomaly_maps, ground_truth_masks) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return FPR, PRO, and region counts for the exact score sweep."""
    maps = _as_maps(anomaly_maps, "anomaly_maps")
    masks = _as_maps(ground_truth_masks, "ground_truth_masks")
    if len(maps) != len(masks):
        raise ValueError("anomaly maps and ground-truth masks must have the same length.")
    score_parts = []
    fp_parts = []
    pro_parts = []
    regions = 0
    ok_pixels = 0
    for anomaly, mask in zip(maps, masks):
        anomaly = np.asarray(anomaly, dtype=np.float64)
        if anomaly.shape != np.asarray(mask).shape:
            raise ValueError("Each anomaly map must match its ground-truth mask shape.")
        if not np.isfinite(anomaly).all():
            raise ValueError("Anomaly maps must be finite.")
        labels, n_components = label_regions(mask)
        regions += n_components
        background = labels == 0
        ok_pixels += int(np.count_nonzero(background))
        overlap = np.zeros(anomaly.shape, dtype=np.float64)
        for index in range(1, n_components + 1):
            region = labels == index
            overlap[region] = 1.0 / int(np.count_nonzero(region))
        score_parts.append(anomaly.ravel())
        fp_parts.append(background.ravel().astype(np.float64))
        pro_parts.append(overlap.ravel())
    if regions == 0:
        raise ValueError("PRO needs at least one ground-truth region.")
    if ok_pixels == 0:
        raise ValueError(
            "PRO needs at least one normal pixel so the false positive rate is defined."
        )
    scores = np.concatenate(score_parts)
    order = np.argsort(scores, kind="mergesort")[::-1]
    fpr = np.cumsum(np.concatenate(fp_parts)[order]) / ok_pixels
    pro = np.cumsum(np.concatenate(pro_parts)[order]) / regions
    scores = scores[order]
    keep = np.append(np.diff(scores) != 0, True)
    fpr = np.clip(fpr[keep], 0.0, 1.0)
    pro = np.clip(pro[keep], 0.0, 1.0)
    fpr = np.concatenate((np.array([0.0]), fpr, np.array([1.0])))
    pro = np.concatenate((np.array([0.0]), pro, np.array([1.0])))
    return fpr, pro, {"regions": regions, "ok_pixels": ok_pixels}


def integrate_pro(fprs, pros, fpr_limit: float = 0.3) -> float:
    """Trapezoidal integral of PRO over FPR, divided by ``fpr_limit``."""
    x = np.asarray(fprs, dtype=np.float64)
    y = np.asarray(pros, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1 or x.size < 2:
        raise ValueError("PRO curve must contain at least two points.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("PRO curve values must be finite.")
    if isinstance(fpr_limit, bool) or not isinstance(fpr_limit, (int, float)):
        raise ValueError("fpr_limit must be a number.")
    limit = float(fpr_limit)
    if not 0 < limit <= 1:
        raise ValueError("fpr_limit must be in the interval (0, 1].")
    if np.any(np.diff(x) < 0):
        raise ValueError("FPR values must be sorted in non-decreasing order.")
    correction = 0.0
    if not np.any(x == limit):
        insert_at = int(np.searchsorted(x, limit, side="left"))
        if insert_at <= 0 or insert_at >= x.size:
            raise ValueError(
                f"FPR limit {limit} lies outside the PRO curve [{float(x[0])}, {float(x[-1])}]."
            )
        span = x[insert_at] - x[insert_at - 1]
        y_limit = y[insert_at - 1] + (y[insert_at] - y[insert_at - 1]) * (
            (limit - x[insert_at - 1]) / span
        )
        correction = 0.5 * (y_limit + y[insert_at - 1]) * (limit - x[insert_at - 1])
    kept = x <= limit
    x_kept = x[kept]
    y_kept = y[kept]
    area = 0.0
    if x_kept.size >= 2:
        area = float(np.sum(0.5 * (y_kept[1:] + y_kept[:-1]) * (x_kept[1:] - x_kept[:-1])))
    return float((area + correction) / limit)


def _as_maps(value, name: str) -> list[np.ndarray]:
    if isinstance(value, np.ndarray) and value.ndim == 3:
        return [value[index] for index in range(value.shape[0])]
    if isinstance(value, np.ndarray) and value.ndim == 2:
        return [value]
    try:
        maps = [np.asarray(item) for item in value]
    except TypeError as exc:
        raise ValueError(f"{name} must be a 2D array or a sequence of 2D arrays.") from exc
    if not maps or any(item.ndim != 2 for item in maps):
        raise ValueError(f"{name} must be a non-empty sequence of 2D arrays.")
    return maps
