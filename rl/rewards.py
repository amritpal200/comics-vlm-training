"""Shared RL reward (post_training/00_RL_GENERAL.md, R0.2): a response is parsed strictly
against its format spec, then scored against the task's reference answer.

reward(task, spec, response) -> Reward(total in [0, 1], valid, components). An answer
that does not follow the requested format (prose, Markdown fence, wrong key, truncated
JSON) is invalid and scores 0. Families without a verifiable reward (captions, page /
sequence structure, ...) raise NotRLFamily.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

from data.comic_formats import ParseError, format_coordinates, is_box, parse_answer
from rl.metrics import cer, f1, iou, match_to_regions, matches, unique_boxes, valid_box

EQUAL_IOU_WEIGHTS = (1 / 3, 1 / 3, 1 / 3)  # detection F1 at IoU 0.5, 0.75, 0.9
IOU_THRESHOLDS = (0.5, 0.75, 0.9)


class NotRLFamily(KeyError):
    """The family has no verifiable reward and is not used in RL."""


@dataclass
class Reward:
    total: float
    valid: bool
    components: dict = field(default_factory=dict)


def iou_schedule(progress, start=(0.6, 0.3, 0.1), end=(0.2, 0.4, 0.4)):
    """Optional detection weights moving linearly from `start` to `end` over training."""
    p = min(1.0, max(0.0, progress))
    return tuple(a + (b - a) * p for a, b in zip(start, end))


def _boxes(value):
    if not isinstance(value, list) or not all(valid_box(b) for b in value):
        raise ValueError("invalid boxes")
    return value


def detection_f1(pred, gold, weights=EQUAL_IOU_WEIGHTS):
    """Weighted F1 over IoU thresholds; 1:1 Hungarian matching, so duplicates are FPs."""
    pred, gold = _boxes(pred), list(gold)
    if not pred and not gold:
        return 1.0
    score = 0.0
    for w, threshold in zip(weights, IOU_THRESHOLDS):
        tp = matches(pred, gold, threshold)
        score += w * f1(tp, len(pred) - tp, len(gold) - tp)
    return score


def pair_f1(pred, gold):
    pred, gold = set(pred), set(gold)
    tp = len(pred & gold)
    return f1(tp, len(pred - gold), len(gold - pred))


def count_score(pred, target):
    if not isinstance(pred, int) or isinstance(pred, bool):
        raise ValueError("count must be an integer")
    return 1.0 if pred == target else math.exp(-abs(pred - target) / max(1.0, 0.15 * target))


def _texts(value):
    """All text of an OCR/transcription answer, in order."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value["text"] if isinstance(value.get("text"), str) else ""
    if isinstance(value, list):
        return "\n".join(_texts(v) for v in value)
    raise ValueError("no text")


def _group_pairs(groups, boxes_key=None):
    """Same-identity pairs of indices from groups of boxes (helper for identity groupings)."""
    flat = [b for g in groups for b in g]
    labels = [k for k, g in enumerate(groups) for _ in g]
    return flat, labels


def groups_f1(pred_groups, gold_groups):
    """Identity grouping as pairs (Evaluation e2e_groups): predicted boxes are merged,
    matched 1:1 to reference boxes (IoU >= 0.5); only matched ones form pairs."""
    if not isinstance(pred_groups, list) or not all(isinstance(g, list) and g and all(valid_box(b) for b in g)
                                                   for g in pred_groups):
        raise ValueError("invalid groups")
    gold_flat, gold_labels = _group_pairs(gold_groups)
    gold = {(i, j) for i in range(len(gold_flat)) for j in range(i + 1, len(gold_flat))
            if gold_labels[i] == gold_labels[j]}
    flat, labels = _group_pairs(pred_groups)
    unique, index = unique_boxes(flat)
    label = {index[i]: labels[i] for i in range(len(flat))}
    ids = match_to_regions(unique, gold_flat)
    matched = sorted((ids[b], label[b]) for b in ids)
    pred = {(min(a, b), max(a, b)) for i, (a, la) in enumerate(matched) for b, lb in matched[i + 1:] if la == lb}
    return pair_f1(pred, gold)


def box_pairs_reward(pred, gold):
    """End-to-end links written as box pairs (e2e_speaker_pairs / e2e_tail_pairs, the benchmark
    layout): predicted boxes are merged, matched 1:1 to the reference boxes (IoU >= 0.5) and the
    pairs translated to reference IDs; a pair whose ends do not both match is a false positive.
    0.85 x pair F1 + 0.15 x box F1 (texts and targets found), so a model that finds the regions
    but links few of them still gets a signal."""
    if not gold:
        raise ValueError("empty reference")
    keys = list(gold[0])
    if not isinstance(pred, list) or not all(isinstance(x, dict) and list(x) == keys and all(valid_box(x[k]) for k in keys)
                                             for x in pred):
        raise ValueError("expected box pairs with the requested keys")
    a, b = keys
    gold_sources, gold_s = unique_boxes([g[a] for g in gold])
    gold_targets, gold_t = unique_boxes([g[b] for g in gold])
    reference = {(gold_s[i], gold_t[i]) for i in range(len(gold))}
    sources, s_index = unique_boxes([x[a] for x in pred])
    targets, t_index = unique_boxes([x[b] for x in pred])
    s_id, t_id = match_to_regions(sources, gold_sources), match_to_regions(targets, gold_targets)
    predicted = {(s_index[i], t_index[i]) for i in range(len(pred))}
    translated = {(s_id[s], t_id[t]) for s, t in predicted if s in s_id and t in t_id}
    unmatched = sum(1 for s, t in predicted if s not in s_id or t not in t_id)
    tp = len(translated & reference)
    pairs = f1(tp, len(translated - reference) + unmatched, len(reference - translated))
    found = f1(len(s_id) + len(t_id), len(sources) + len(targets) - len(s_id) - len(t_id),
               len(gold_sources) + len(gold_targets) - len(s_id) - len(t_id))
    return 0.85 * pairs + 0.15 * found, {"pair_f1": pairs, "box_f1": found}


def _nodes(value):
    if not isinstance(value, list) or not all(isinstance(n, dict) and set(n) == {"id", "bbox"}
                                             and isinstance(n["id"], int) and valid_box(n["bbox"]) for n in value):
        raise ValueError("invalid nodes")
    ids = [n["id"] for n in value]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate node ids")
    return value


def _node_score(pred, gold):
    pb, gb = [n["bbox"] for n in pred], [n["bbox"] for n in gold]
    return detection_f1(pb, gb, (0.5, 0.5, 0.0))  # mean of F1 at IoU 0.5 and 0.75


def _translate(pred, gold):
    """Predicted node id -> reference node id (Hungarian, IoU >= 0.5)."""
    mapping = match_to_regions([n["bbox"] for n in pred], [n["bbox"] for n in gold])
    return {pred[p]["id"]: gold[g]["id"] for p, g in mapping.items()}


def graph_reward(pred, gold):
    """0.4 x node F1 (mean IoU 0.5/0.75) + 0.6 x end-to-end pair F1."""
    if not isinstance(pred, dict) or set(pred) != set(gold):
        raise ValueError("graph keys differ")
    node_keys = [k for k in ("texts", "characters", "tails") if k in gold]
    nodes = {k: _nodes(pred[k]) for k in node_keys}
    node = sum(_node_score(nodes[k], gold[k]) for k in node_keys) / len(node_keys)
    if "groups" in gold:
        mapping = _translate(nodes["characters"], gold["characters"])
        if not isinstance(pred["groups"], list) or not all(isinstance(g, list) and all(isinstance(i, int) for i in g)
                                                          for g in pred["groups"]):
            raise ValueError("invalid groups")
        group_of = {i: k for k, g in enumerate(pred["groups"]) for i in g}
        matched = sorted((mapping[i], group_of[i]) for i in mapping if i in group_of)
        predicted = {(min(a, b), max(a, b)) for n, (a, ga) in enumerate(matched) for b, gb in matched[n + 1:] if ga == gb}
        reference = {(min(a, b), max(a, b)) for g in gold["groups"] for n, a in enumerate(g) for b in g[n + 1:]}
        pairs = pair_f1(predicted, reference)
    else:
        link_key = next(k for k in gold if k.endswith("_links"))
        source_key, target_key = "texts", next(k for k in node_keys if k != "texts")
        if not isinstance(pred[link_key], list) or not all(isinstance(p, list) and len(p) == 2 and all(isinstance(i, int)
                                                           for i in p) for p in pred[link_key]):
            raise ValueError("invalid links")
        source, target = _translate(nodes[source_key], gold[source_key]), _translate(nodes[target_key], gold[target_key])
        predicted = {(a, b) for a, b in map(tuple, pred[link_key])}
        translated = {(source[a], target[b]) for a, b in predicted if a in source and b in target}
        unmatched = sum(1 for a, b in predicted if a not in source or b not in target)
        reference = {tuple(p) for p in gold[link_key]}
        tp = len(translated & reference)
        pairs = f1(tp, len(translated - reference) + unmatched, len(reference - translated))
    return 0.4 * node + 0.6 * pairs, {"node_f1": node, "pair_f1": pairs}


def kendall_tau(pred, gold):
    position = {item: i for i, item in enumerate(gold)}
    order = [position[item] for item in pred]
    n = len(order)
    if n < 2:
        return 1.0
    discordant = sum(order[i] > order[j] for i in range(n) for j in range(i + 1, n))
    return 1 - 4 * discordant / (n * (n - 1))


def _family_reward(family, pred, gold, weights):
    if family in ("detection", "identity_retrieval", "identity_retrieval_crop", "speaker_links", "tail_links"):
        if family in ("detection",):
            return detection_f1(pred, gold, weights), {}
        return detection_f1(pred, gold, (1.0, 0.0, 0.0)), {}  # F1 at IoU 0.5
    if family == "detection_multi":
        if not isinstance(pred, dict) or set(pred) != set(gold):
            raise ValueError("categories differ")
        scores = {k: detection_f1(pred[k], gold[k], weights) for k in gold}
        return sum(scores.values()) / len(scores), scores
    if family in ("graph_speaker", "graph_tail", "graph_groups"):
        return graph_reward(pred, gold)
    if family in ("e2e_speaker_pairs", "e2e_tail_pairs"):
        return box_pairs_reward(pred, gold)
    if family == "e2e_character_groups":   # groups of boxes, scored as same-identity pairs
        return groups_f1(pred, gold), {}
    if family in ("speaker_pairs", "tail_pairs", "identity_pairs"):
        if not isinstance(pred, list) or not all(isinstance(p, list) and len(p) == 2 and all(isinstance(i, int) for i in p)
                                                 for p in pred):
            raise ValueError("invalid ID pairs")
        norm = (lambda p: tuple(sorted(p))) if family == "identity_pairs" else tuple
        return pair_f1(map(norm, pred), map(norm, gold)), {}
    if family in ("counting", "sequence_counting"):
        return count_score(pred, gold), {}
    if family == "sequence_page_counts":
        if not isinstance(pred, list) or len(pred) != len(gold):
            raise ValueError("one count per page")
        return sum(count_score(p, g) for p, g in zip(pred, gold)) / len(gold), {}
    if family == "counting_grounded":
        if not isinstance(pred, dict) or set(pred) != {"boxes", "count"}:
            raise ValueError('expected "boxes" and "count"')
        det = detection_f1(pred["boxes"], gold["boxes"], weights)
        count = count_score(pred["count"], gold["count"])
        bonus = 0.1 if pred["count"] == len(pred["boxes"]) else 0.0
        return min(1.0, 0.5 * det + 0.5 * count + bonus), {"detection": det, "count": count, "consistent": bonus > 0}
    if family == "character_identity":
        if isinstance(gold, bool):
            if not isinstance(pred, bool):
                raise ValueError("expected a boolean")
            return float(pred == gold), {}
        return groups_f1(pred, gold), {}
    if family in ("panel_selection", "panel_navigation", "caption_selection", "sequence_navigation"):
        if is_box(gold):
            return float(valid_box(pred) and iou(pred, gold) >= 0.5), {}
        if isinstance(gold, dict) and "bbox" in gold:
            if not isinstance(pred, dict) or set(pred) != set(gold):
                raise ValueError("keys differ")
            same = all(pred[k] == gold[k] for k in gold if k != "bbox")
            return float(same and valid_box(pred["bbox"]) and iou(pred["bbox"], gold["bbox"]) >= 0.5), {}
        return float(pred == gold), {}
    if family == "reading_order":
        if pred == gold:
            return 1.0, {}
        if not isinstance(pred, list) or sorted(map(str, pred)) != sorted(map(str, gold)) or len(set(map(str, pred))) != len(pred):
            return 0.0, {}
        return 0.5 * max(0.0, kendall_tau([str(p) for p in pred], [str(g) for g in gold])), {}
    if family in ("ocr", "transcription", "panel_text", "sequence_transcription"):
        return max(0.0, 1 - cer(_texts(pred), _texts(gold))), {}
    raise NotRLFamily(family)


RL_FAMILIES = (
    "detection", "detection_multi", "graph_speaker", "graph_tail", "graph_groups", "speaker_pairs",
    "tail_pairs", "identity_pairs", "speaker_links", "tail_links", "counting", "sequence_counting",
    "sequence_page_counts", "counting_grounded", "character_identity", "identity_retrieval",
    "identity_retrieval_crop", "panel_selection", "panel_navigation", "caption_selection",
    "sequence_navigation", "reading_order", "ocr", "transcription", "panel_text", "sequence_transcription",
    "e2e_speaker_pairs", "e2e_tail_pairs", "e2e_character_groups",   # e04 box-pair / group answers
)


def reward(task, spec, response, *, iou_weights=EQUAL_IOU_WEIGHTS):
    """Shared reward of one response. `task` holds family and the stored reference output;
    `spec` comes from render_answer_with_spec (format, layout, coordinate format)."""
    family = task["family"]
    if family not in RL_FAMILIES:
        raise NotRLFamily(family)
    try:
        pred = parse_answer(response, spec)
    except ParseError as error:
        return Reward(0.0, False, {"error": f"format: {error}"})
    gold = format_coordinates(task["output"], family, spec.get("coordinate_format", ""))
    try:
        total, components = _family_reward(family, pred, gold, iou_weights)
    except (ValueError, TypeError, KeyError, IndexError) as error:
        return Reward(0.0, False, {"error": f"content: {error}"})
    return Reward(min(1.0, max(0.0, float(total))), True, components)
