"""Box and pair metrics for RL rewards, vendored from Evaluation/eval_core/scoring.py
(valid_box, iou, matches, unique_boxes, match_to_regions; same thresholds and the same
"most matches, then highest IoU" Hungarian objective) so rewards measure what the
benchmarks measure. Polygon and text-spotting matching are not needed here. scipy is
used when installed; otherwise an exact pure-Python Hungarian (fine for <= ~200 boxes).
"""
from __future__ import annotations

import math

E2E_MATCH_IOU = 0.5   # predicted box <-> reference region
E2E_SAME_IOU = 0.9    # two predicted boxes are the same region (repeated in several pairs)


def valid_box(box):
    return (
        isinstance(box, list)
        and len(box) == 4
        and all(type(v) in (int, float) and math.isfinite(v) for v in box)
        and 0 <= box[0] < box[2] <= 1000
        and 0 <= box[1] < box[3] <= 1000
    )


def iou(a, b):
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return area / union if union else 0.0


def linear_sum_assignment_max(scores):
    """(rows, cols) maximizing the summed score of a one-to-one assignment."""
    try:
        from scipy.optimize import linear_sum_assignment
        return linear_sum_assignment(scores, maximize=True)
    except ImportError:
        pass
    n_rows = len(scores)
    n_cols = len(scores[0]) if n_rows else 0
    if not n_rows or not n_cols:
        return [], []
    transposed = n_rows > n_cols
    if transposed:
        scores = [list(col) for col in zip(*scores)]
        n_rows, n_cols = n_cols, n_rows
    top = max(max(row) for row in scores)
    cost = [[top - v for v in row] for row in scores]  # minimize; n_rows <= n_cols
    INF = float("inf")
    u, v = [0.0] * (n_rows + 1), [0.0] * (n_cols + 1)
    p, way = [0] * (n_cols + 1), [0] * (n_cols + 1)
    for i in range(1, n_rows + 1):
        p[0], j0 = i, 0
        minv, used = [INF] * (n_cols + 1), [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = sorted((p[j] - 1, j - 1) for j in range(1, n_cols + 1) if p[j])
    rows, cols = [r for r, _ in pairs], [c for _, c in pairs]
    return (cols, rows) if transposed else (rows, cols)


def matches(pred, gold, threshold):
    """Number of one-to-one matches with IoU >= threshold (most matches, then IoU)."""
    if not pred or not gold:
        return 0
    k = min(len(pred), len(gold)) + 1
    scores = [[(1 + o / k) if (o := iou(p, g)) >= threshold else 0 for g in gold] for p in pred]
    rows, cols = linear_sum_assignment_max(scores)
    return sum(scores[r][c] > 0 for r, c in zip(rows, cols))


def unique_boxes(boxes):
    """Merge repeated predictions of one region; returns (unique boxes, index per input)."""
    unique, index = [], []
    for box in boxes:
        j = next((k for k, u in enumerate(unique) if iou(box, u) >= E2E_SAME_IOU), None)
        if j is None:
            unique.append(box)
            j = len(unique) - 1
        index.append(j)
    return unique, index


def match_to_regions(boxes, regions):
    """Predicted box index -> reference region index (Hungarian, IoU >= E2E_MATCH_IOU)."""
    if not boxes or not regions:
        return {}
    scores = [[iou(b, r) for r in regions] for b in boxes]
    rows, cols = linear_sum_assignment_max(scores)
    return {r: c for r, c in zip(rows, cols) if scores[r][c] >= E2E_MATCH_IOU}


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0


def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def cer(prediction, reference):
    """Character error rate of one string pair (Levenshtein / reference length)."""
    return edit_distance(prediction, reference) / max(1, len(reference))
