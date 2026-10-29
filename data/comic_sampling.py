"""Hierarchical task sampling and multi-turn compatibility rules (docs/COMIC_DATA_V2.md).

Levels: skill group -> family -> target category -> recipe -> question. Group shares
are fixed tables per phase ("main", then "late" in the last 15% of data progress);
a fitted per-group correction (utils/fit_comic_group_weights.py) compensates for
groups that are missing on many pages, so achieved shares stay near the targets.
No torch or model dependency; everything is a deterministic function of the page,
the rng and the phase, so exact resume holds.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

SINGLE_GROUPS = {
    "localization": ("detection",),
    "relations": ("speaker_links", "tail_links"),
    "identity": ("character_identity", "identity_retrieval"),
    "counting": ("counting",),
    "text": ("ocr", "transcription", "panel_text", "essential_text"),
    "structure": ("page_structure", "reading_order", "panel_selection", "panel_navigation",
                  "spatial_relations"),
    "captions": ("captioning", "caption_localization", "caption_selection"),
}
MULTI_GROUPS = {
    "localization": ("sequence_localization",),
    "counting": ("sequence_counting", "sequence_page_counts", "sequence_comparison"),
    "text": ("sequence_transcription", "sequence_all_transcription"),
    "structure": ("sequence_navigation", "sequence_structure"),
    "captions": ("sequence_captioning", "sequence_all_captions", "sequence_all_panel_captions"),
}
# Target group shares. Masked-caption families are in no group, so they are never sampled.
SHARES = {
    "main": {"localization": .22, "relations": .18, "identity": .12, "counting": .10,
             "text": .12, "structure": .12, "captions": .14},
    "late": {"localization": .30, "relations": .22, "identity": .10, "counting": .12,
             "text": .10, "structure": .06, "captions": .10},
}
LATE_FRACTION = 0.15  # same window as the LR decay (progress_decay_ratio)
# Family weights inside a group (others 1): large, redundant or solved families.
FAMILY_WEIGHTS = {"caption_selection": .5, "reading_order": .5, "spatial_relations": .5,
                  "essential_text": .5, "character_identity": .6}
# Detection / counting targets; tails and texts are where MAGI-v3 leads most.
CATEGORY_WEIGHTS = {"panels": .15, "characters": .35, "texts": .25, "tails": .25, "identities": .10}
# Whole-page detection/counting (benchmark style) vs partial "items 1-3" windows.
WHOLE_PAGE_SHARE = 0.7
DENSITY_GROUPS = ("localization", "relations", "counting")


def family_group(family, multi=False):
    for group, families in (MULTI_GROUPS if multi else SINGLE_GROUPS).items():
        if family in families:
            return group
    return None


def category_of(phrase):
    """Map a catalog category phrase (recipe parameter p0) to panels/characters/texts/tails."""
    phrase = (phrase or "").strip().lower()
    if not phrase:
        return "identities"  # "How many distinct character identities ..." has no p0
    # Catalog phrases: panels, character appearances, text regions/texts,
    # speech-bubble tails/tails (optionally followed by "1–3, sorted by ...").
    first = phrase.split()[0]
    return {"panels": "panels", "character": "characters", "text": "texts", "texts": "texts",
            "tails": "tails", "speech-bubble": "tails"}.get(first)


def is_whole_page(phrase):
    """'panels' is whole-page; 'panels 1–3, sorted by ...' is a partial window."""
    return not re.search(r"\d", phrase or "")


def recipe_phrase(resolver, recipe, question):
    parameters = resolver.tasks["recipes"][recipe].get("parameters")
    if isinstance(parameters, list):
        parameters = parameters[question] if question < len(parameters) else {}
    return (parameters or {}).get("p0")


def recipe_is_drawn(resolver, recipe):
    data = resolver.tasks["recipes"][recipe].get("data") or {}
    return bool((data.get("render") or {}).get("draw")) or data.get("reference_mode") == "marked"


def object_count(document):
    """Characters + texts + tails on the page (MAGI-v3 annotations); None if unknown."""
    magi = document.get("magi3")
    if not isinstance(magi, dict):
        return None
    return sum(len(magi.get(key) or []) for key in ("characters", "texts", "tails"))


CAPTION_FAMILIES = ("captioning", "caption_localization", "caption_selection")
SPARSE_EXCLUDED = ("detection",)


def panel_count(document):
    magi = document.get("magi3")
    return len(magi.get("panels") or []) if isinstance(magi, dict) else None


def is_sparse(document, max_panels):
    """A page with at most max_panels panels (0 disables the rule; unknown counts are not sparse)."""
    n = panel_count(document)
    return bool(max_panels) and n is not None and n <= max_panels


def density_multiplier(document):
    n = object_count(document)
    if n is None:
        return 1.0
    return min(3.0, max(0.5, (max(n, 1) / 15) ** 0.7))


def density_bucket(document):
    n = object_count(document)
    if n is None:
        return "unknown"
    return "0-5" if n <= 5 else "6-15" if n <= 15 else "16-30" if n <= 30 else ">30"


def weighted_pick(weights, rng):
    """Deterministic weighted choice over a dict in sorted key order."""
    keys = sorted(k for k, w in weights.items() if w > 0)
    if not keys:
        return None
    total = sum(weights[k] for k in keys)
    x = rng.random() * total
    for key in keys:
        x -= weights[key]
        if x < 0:
            return key
    return keys[-1]


class GroupCorrection:
    """Fitted per-group multipliers {kind: {phase: {group: m}}}, kind = single/multi."""

    def __init__(self, path=""):
        self.data = json.loads(Path(path).read_text()) if path else {}

    def get(self, kind, phase, group):
        return float(self.data.get("multipliers", {}).get(kind, {}).get(phase, {}).get(group, 1.0))


def group_weights(available, phase, kind, correction, density=1.0):
    """Sampling weight per available group: target share x fitted correction (x density)."""
    weights = {}
    for group in available:
        w = SHARES[phase].get(group, 0.) * correction.get(kind, phase, group)
        if group in DENSITY_GROUPS:
            w *= density
        weights[group] = w
    return weights


# ---- multi-turn leakage rules -------------------------------------------------------

def task_topics(task):
    """What a turn asks about or reveals. Two turns of one sample may not share a topic,
    so no answer can be copied from an earlier turn (counting X after detecting X, a
    transcript after OCR, links after a page structure, ...)."""
    family = task.get("family", "")
    category = task.get("category")
    if task.get("assoc"):
        # e04 graph draws (inline, edges, box pairs) reveal objects, links and identities.
        return {"objects:*", "links:speaker", "links:tail", "identity"}
    if family == "page_structure":
        return {"objects:*", "links:speaker", "links:tail", "identity", "order", "text"}
    if family in ("detection", "counting", "counting_grounded"):
        return {f"objects:{category or '*'}"}
    if family == "detection_multi":
        return {f"objects:{c}" for c in task.get("categories", ())} or {"objects:*"}
    if family in ("speaker_links", "speaker_pairs", "graph_speaker"):
        return {"links:speaker"}
    if family in ("tail_links", "tail_pairs", "graph_tail"):
        return {"links:tail"}
    if family in ("character_identity", "identity_retrieval", "identity_pairs", "graph_groups",
                  "identity_retrieval_crop"):
        return {"identity"}
    if family in ("ocr", "transcription", "panel_text", "essential_text"):
        return {"text"}
    if family in ("reading_order", "panel_selection", "panel_navigation"):
        return {"order"}
    if family in ("captioning", "caption_localization", "caption_selection"):
        return {"captions"}
    if family.startswith("sequence_"):
        return {family}
    return {family}


def conflicts(task, used_topics):
    topics = task_topics(task)
    if "objects:*" in topics:
        return any(t.startswith("objects:") for t in used_topics) or bool(topics & used_topics)
    if any(t == "objects:*" for t in used_topics) and any(t.startswith("objects:") for t in topics):
        return True
    return bool(topics & used_topics)


def modifies_image(task):
    """Drawn outlines or masks: the image differs from the shared page, so the task
    cannot share an image view with other turns."""
    render = task.get("render") or {}
    return bool(render.get("draw") or render.get("mask_pages") or render.get("mask_regions")
                or task.get("image_labels"))
