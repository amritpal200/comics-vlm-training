"""RC reward: Perception-R1-style perception rewards adapted to comics
(post_training/RC_PERCEPTION_R1.md). Replaces the shared reward (rl/rewards.py) for
detection, grounded counting, identity retrieval and the page graphs; every other family
keeps the shared reward. Same strict parsing: an invalid answer scores 0.

    detection(_multi)          0.6 F1 + 0.3 matched_IoU + 0.1 count_accuracy
    counting_grounded          count x agreement + 0.3 F1, capped at 1
    identity_retrieval(_crop)  0.7 F1@0.5 + 0.3 matched_IoU
    graph_*                    0.3 node F1 + 0.1 node matched_IoU + 0.6 e2e pair F1

The weights are exploratory (the plan's), not from the paper.
"""
from __future__ import annotations

from data.comic_formats import ParseError, format_coordinates, parse_answer
from rl.metrics import iou, linear_sum_assignment_max
from rl.rewards import (EQUAL_IOU_WEIGHTS, RL_FAMILIES, NotRLFamily, Reward, _boxes, _family_reward, _nodes,
                        count_score, detection_f1, graph_reward)

RC_FAMILIES = ("detection", "detection_multi", "counting_grounded", "identity_retrieval", "identity_retrieval_crop",
               "graph_speaker", "graph_tail", "graph_groups")


def matched_iou(pred, gold):
    """Summed IoU of the 1:1 assignment that maximizes total IoU, / max(predicted, target):
    mean matched IoU x matches / max(predicted, target). Continuous in the boxes (no IoU
    threshold), duplicates and missing boxes lower it, few-but-tight answers are not rewarded."""
    pred, gold = _boxes(pred), list(gold)
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    scores = [[iou(p, g) for g in gold] for p in pred]
    rows, cols = linear_sum_assignment_max(scores)
    return sum(scores[r][c] for r, c in zip(rows, cols)) / max(len(pred), len(gold))


def _detection(pred, gold, weights):
    f1 = detection_f1(pred, gold, weights)
    m = matched_iou(pred, gold)
    count = count_score(len(pred), len(gold))
    return 0.6 * f1 + 0.3 * m + 0.1 * count, {"f1": f1, "matched_iou": m, "count_accuracy": count}


def _mean(parts):
    keys = parts[0].keys()
    return {k: sum(p[k] for p in parts) / len(parts) for k in keys}


def perception_family_reward(family, pred, gold, weights=EQUAL_IOU_WEIGHTS):
    """(reward, components) for an RC family; other families: the shared reward."""
    if family == "detection":
        return _detection(pred, gold, weights)
    if family == "detection_multi":
        if not isinstance(pred, dict) or set(pred) != set(gold):
            raise ValueError("categories differ")
        scored = [_detection(pred[k], gold[k], weights) for k in gold]
        return sum(s for s, _ in scored) / len(scored), _mean([c for _, c in scored])
    if family == "counting_grounded":
        if not isinstance(pred, dict) or set(pred) != {"boxes", "count"}:
            raise ValueError('expected "boxes" and "count"')
        f1 = detection_f1(pred["boxes"], gold["boxes"], weights)
        count = count_score(pred["count"], gold["count"])
        # The agreement factor only scales the count reward: a consistent but wrong answer
        # (count == len(boxes), both wrong) keeps the low count reward.
        agreement = 1.0 if pred["count"] == len(pred["boxes"]) else 0.5
        return min(1.0, count * agreement + 0.3 * f1), {"count": count, "agreement": agreement, "f1": f1}
    if family in ("identity_retrieval", "identity_retrieval_crop"):
        f1 = detection_f1(pred, gold, (1.0, 0.0, 0.0))
        m = matched_iou(pred, gold)
        return 0.7 * f1 + 0.3 * m, {"f1": f1, "matched_iou": m}
    if family in ("graph_speaker", "graph_tail", "graph_groups"):
        _, shared = graph_reward(pred, gold)   # validates the graph; node F1 and e2e pair F1
        node_keys = [k for k in ("texts", "characters", "tails") if k in gold]
        m = sum(matched_iou([n["bbox"] for n in _nodes(pred[k])], [n["bbox"] for n in gold[k]])
                for k in node_keys) / len(node_keys)
        total = 0.3 * shared["node_f1"] + 0.1 * m + 0.6 * shared["pair_f1"]
        return total, {"node_f1": shared["node_f1"], "node_matched_iou": m, "pair_f1": shared["pair_f1"]}
    return _family_reward(family, pred, gold, weights)


def perception_reward(task, spec, response, *, iou_weights=EQUAL_IOU_WEIGHTS):
    """RC reward of one response; signature and failure behaviour as rl.rewards.reward."""
    family = task["family"]
    if family not in RL_FAMILIES:
        raise NotRLFamily(family)
    try:
        pred = parse_answer(response, spec)
    except ParseError as error:
        return Reward(0.0, False, {"error": f"format: {error}"})
    gold = format_coordinates(task["output"], family, spec.get("coordinate_format", ""))
    try:
        total, components = perception_family_reward(family, pred, gold, iou_weights)
    except (ValueError, TypeError, KeyError, IndexError) as error:
        return Reward(0.0, False, {"error": f"content: {error}"})
    return Reward(min(1.0, max(0.0, float(total))), True, components)
