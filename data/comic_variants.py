"""Load-time task variants built from existing resolved tasks; stored data is unchanged.

- ``crop_query``: an ``identity_retrieval`` task whose reference character is
  given as a cropped second image instead of coordinates. The answer is every
  appearance of that character on the full page, including the cropped one.
- ``mark_references``: a coordinate-reference task converted to the catalog's
  drawn style (colored outlines named in the input), matching prepared
  ``reference_mode="marked"`` tasks.
"""
from __future__ import annotations

from copy import deepcopy
import math

from data.comic_formats import has_key, is_box, is_box_groups, is_box_list

COORDINATE_NOTE = " Reference boxes use [x1, y1, x2, y2]."
MARKED_NOTE = " Reference regions are outlined in the colors specified in the reference data."
PAGE_COORDINATES = " Coordinates are normalized to 0–1000 in the full page."
CROP_FAMILY = "identity_retrieval_crop"
MIN_CROP_PIXELS = 8

_CROP_INSTRUCTIONS = (
    "The second image is a crop of one character from the page. Locate every appearance "
    "of this character on the page, including the one the crop was taken from. Return a list of boxes.",
    "The second image shows one character cropped from the page. Find all appearances of the "
    "same character on the page, including the cropped one, and return their boxes.",
    "Using the character crop in the second image, locate every box on the page where this "
    "character appears, including the location of the crop itself.",
)


def answer_has_boxes(output):
    return (is_box(output) or (is_box_list(output) and output != []) or is_box_groups(output)
            or has_key(output, "bbox"))


def crop_query(task, page, rng):
    """Return (task, crop image) or None when the task is not an eligible retrieval."""
    reference = (task.get("input") or {}).get("reference_character")
    if (task.get("family") != "identity_retrieval" or task.get("reference_mode") != "coordinates"
            or not is_box(reference) or not is_box_list(task["output"])):
        return None
    width, height = page.size
    left, top = math.floor(reference[0] * width / 1000), math.floor(reference[1] * height / 1000)
    right, bottom = math.ceil(reference[2] * width / 1000), math.ceil(reference[3] * height / 1000)
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    if right - left < MIN_CROP_PIXELS or bottom - top < MIN_CROP_PIXELS:
        return None
    variant = deepcopy(task)
    variant.update(
        family=CROP_FAMILY, input={}, variant="crop_query",
        instruction=rng.choice(_CROP_INSTRUCTIONS) + PAGE_COORDINATES,
        output=sorted([reference, *task["output"]], key=lambda b: (b[1], b[0], b[3], b[2])),
        image_labels=["Page:", "Character crop:"],
    )
    return variant, page.crop((left, top, right, bottom))


def mark_references(task, palette, rng):
    """Draw the input's reference boxes and name them by color; None if ineligible."""
    if (task.get("reference_mode") != "coordinates" or COORDINATE_NOTE not in task["instruction"]
            or (task.get("render") or {}).get("draw") or (task.get("render") or {}).get("mask_regions")):
        return None
    references = []

    def collect(value):
        if is_box(value):
            references.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    collect(task.get("input") or {})
    if not references or len(references) > len(palette):
        return None
    colors = rng.sample(palette, len(references))
    assigned = iter(colors)

    def replace(value):
        if is_box(value):
            return {"color": next(assigned)["name"]}
        if isinstance(value, dict):
            return {k: replace(v) for k, v in value.items()}
        if isinstance(value, list):
            return [replace(v) for v in value]
        return value

    variant = deepcopy(task)
    variant["input"] = replace(task["input"])
    instruction = task["instruction"].replace(COORDINATE_NOTE, MARKED_NOTE)
    if not answer_has_boxes(task["output"]):
        instruction = instruction.replace(PAGE_COORDINATES, "")
    render = dict(task.get("render") or {})
    render.update(draw=True, regions=[{"color": c["name"], "hex": c["hex"], "bbox": b}
                                      for c, b in zip(colors, references)])
    variant.update(instruction=instruction, render=render, reference_mode="marked",
                   variant="marked_at_load")
    return variant


# Relations between numbered regions, answered as ID pairs. Built from the page's
# page_structure answer (character identity clusters and text links), so the stored
# data is unchanged. The chosen family keeps its meaning: same character, speaker or tail.
RELATION_FAMILIES = {"character_identity": "identity_pairs", "speaker_links": "speaker_pairs",
                     "tail_links": "tail_pairs"}
_REGION_NOTE = " Region boxes use [x1, y1, x2, y2], normalized to 0–1000 in the full page."
_RELATION_INSTRUCTIONS = {
    "identity_pairs": (
        "The reference data lists numbered character regions. Return every pair of region IDs "
        "[id_a, id_b], with id_a < id_b, that show the same character. Return [] if all characters differ.",
        "Which of the numbered character regions depict the same character? Answer with all ID pairs "
        "[id_a, id_b] where id_a < id_b; use [] when no two regions match.",
    ),
    "speaker_pairs": (
        "The reference data lists numbered text regions and numbered character regions. Link each text "
        "to the character who speaks it. Return [text_id, character_id] pairs; leave out texts without a speaker.",
        "Match the numbered texts to the numbered characters who say them. Answer with [text_id, character_id] "
        "pairs, one per link; return [] if no text has a speaker.",
    ),
    "tail_pairs": (
        "The reference data lists numbered text regions and numbered speech-bubble tails. Link each text "
        "to its tail. Return [text_id, tail_id] pairs; leave out texts without a tail.",
        "Which numbered tail belongs to which numbered text region? Answer with [text_id, tail_id] pairs, "
        "one per link; return [] if there are none.",
    ),
}


def _numbered(items, rng):
    """Shuffled IDs so the order does not reveal reading order; returns (regions, old->new id)."""
    ids = list(range(len(items)))
    rng.shuffle(ids)
    mapping = {item["index"]: new for item, new in zip(items, ids)}
    regions = sorted(({"id": mapping[item["index"]], "box": item["bbox"]} for item in items),
                     key=lambda r: r["id"])
    return regions, mapping


def region_relations(structure, family, rng):
    """ID-pair relation task for a single-page relation family, or None if ineligible."""
    kind = RELATION_FAMILIES.get(family)
    if kind is None:
        return None
    characters = structure.get("characters") or []
    if kind == "identity_pairs":
        clustered = [c for c in characters if isinstance(c.get("identity_cluster"), int) and c["identity_cluster"] >= 0]
        if len(clustered) < 2:
            return None
        regions, ids = _numbered(clustered, rng)
        cluster = {ids[c["index"]]: c["identity_cluster"] for c in clustered}
        output = [[a, b] for a in sorted(cluster) for b in sorted(cluster) if a < b and cluster[a] == cluster[b]]
        reference = {"characters": regions}
    else:
        targets = characters if kind == "speaker_pairs" else (structure.get("tails") or [])
        texts = structure.get("texts") or []
        links = (structure.get("text_links") or {}).get("characters" if kind == "speaker_pairs" else "tails") or []
        if not texts or not targets:
            return None
        text_regions, text_ids = _numbered(texts, rng)
        target_regions, target_ids = _numbered(targets, rng)
        if any(t not in text_ids or g not in target_ids for t, g in links):
            return None
        output = sorted([text_ids[t], target_ids[g]] for t, g in links)
        key = "characters" if kind == "speaker_pairs" else "tails"
        reference = {"texts": text_regions, key: target_regions}
    return {"family": kind, "instruction": rng.choice(_RELATION_INSTRUCTIONS[kind]) + _REGION_NOTE,
            "input": reference, "output": output, "reference_mode": "coordinates",
            "render": {"draw": False, "regions": []}, "variant": "region_relations"}


# ---- Data v2: grounded counting and page-graph relations (docs/COMIC_DATA_V2.md) ----

STRUCTURE_KEYS = {"panels": "panels", "characters": "characters", "texts": "texts", "tails": "tails"}
_GROUNDED_SUFFIX = (
    ' List the box of every counted region under "boxes", then give the number under "count".',
    ' Answer with a JSON object: "boxes" holds the box of each counted region, "count" their number.',
    ' First give all their boxes ("boxes"), then the total ("count"), in one JSON object.',
)


def _reading_key(box):
    return (box[1], box[0], box[3], box[2])


def grounded_count(task, structure, category, rng):
    """counting_grounded: the count question answered as {"boxes": [...], "count": n}.
    Only whole-page counts whose page-structure boxes match the stored count."""
    key = STRUCTURE_KEYS.get(category)
    if (task.get("family") != "counting" or key is None or task.get("input")
            or not isinstance(task.get("output"), int) or isinstance(task.get("output"), bool)):
        return None
    boxes = sorted((item["bbox"] for item in structure.get(key) or [] if is_box(item.get("bbox"))),
                   key=_reading_key)
    if len(boxes) != task["output"]:
        return None
    variant = deepcopy(task)
    variant.update(family="counting_grounded", variant="grounded_count",
                   instruction=task["instruction"] + rng.choice(_GROUNDED_SUFFIX) + PAGE_COORDINATES,
                   output={"boxes": boxes, "count": len(boxes)})
    return variant


GRAPH_FAMILIES = {"speaker_links": "graph_speaker", "tail_links": "graph_tail",
                  "character_identity": "graph_groups"}
_GRAPH_INSTRUCTIONS = {
    "graph_speaker": (
        'Find every text region and every character on this page and link each text to the character who '
        'speaks it. Return a JSON object: "texts" and "characters" are lists of numbered nodes '
        '{"id", "bbox"} (IDs start at 1, texts in reading order), and "speaker_links" lists '
        '[text_id, character_id] pairs.',
        'Build the speaker graph of this page: number the text regions (in reading order) and the characters '
        'from 1, give each node its box, and link texts to their speakers. Use the keys "texts", "characters" '
        '(nodes {"id", "bbox"}) and "speaker_links" ([text_id, character_id] pairs).',
    ),
    "graph_tail": (
        'Find every text region and every speech-bubble tail on this page and link each text to its tail. '
        'Return a JSON object: "texts" and "tails" are lists of numbered nodes {"id", "bbox"} (IDs start at 1, '
        'texts in reading order), and "tail_links" lists [text_id, tail_id] pairs.',
        'Build the tail graph of this page: number the text regions (in reading order) and the tails from 1, '
        'give each node its box, and link texts to their tails. Use the keys "texts", "tails" (nodes '
        '{"id", "bbox"}) and "tail_links" ([text_id, tail_id] pairs).',
    ),
    "graph_groups": (
        'Find every character appearance on this page and group them by identity. Return a JSON object: '
        '"characters" lists numbered nodes {"id", "bbox"} (IDs start at 1, in reading order), and "groups" '
        'lists the ID groups of the same character (a character seen once is a group of one).',
        'Number all character appearances on this page from 1 (reading order), give each its box under '
        '"characters" as {"id", "bbox"}, and list under "groups" the IDs that show the same character.',
    ),
}


def _panel_rank(structure):
    """Panel index -> reading position; geometric order when reading order is missing."""
    panels = structure.get("panels") or []
    order = (structure.get("reading_order") or {}).get("panels")
    if not order:
        order = [p["index"] for p in sorted(panels, key=lambda p: _reading_key(p["bbox"]))]
    return {index: rank for rank, index in enumerate(order)}, panels


def _ordered_characters(structure):
    """Characters in reading order: by the panel holding their center, then top-to-bottom."""
    ranks, panels = _panel_rank(structure)

    def panel_of(box):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        for panel in panels:
            b = panel["bbox"]
            if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
                return ranks.get(panel["index"], len(ranks))
        return len(ranks)
    characters = [c for c in structure.get("characters") or [] if is_box(c.get("bbox"))]
    return sorted(characters, key=lambda c: (panel_of(c["bbox"]), *_reading_key(c["bbox"])))


def _ordered_texts(structure):
    texts = [t for t in structure.get("texts") or [] if is_box(t.get("bbox"))]
    order = (structure.get("reading_order") or {}).get("texts")
    if order and sorted(order) == sorted(t["index"] for t in texts):
        position = {index: rank for rank, index in enumerate(order)}
        return sorted(texts, key=lambda t: position[t["index"]])
    return sorted(texts, key=lambda t: _reading_key(t["bbox"]))


def _nodes(items):
    ids = {item["index"]: i for i, item in enumerate(items, 1)}
    return [{"id": ids[item["index"]], "bbox": item["bbox"]} for item in items], ids


def graph_relations(structure, family, rng):
    """Page graph for a relation family: numbered nodes + ID links, no boxes in the prompt.
    None if the page lacks the needed regions or links point outside them."""
    kind = GRAPH_FAMILIES.get(family)
    if kind is None:
        return None
    characters = _ordered_characters(structure)
    if kind == "graph_groups":
        clustered = [c for c in characters if isinstance(c.get("identity_cluster"), int)
                     and c["identity_cluster"] >= 0]
        if len(clustered) < 2 or len(clustered) != len(characters):
            return None
        nodes, ids = _nodes(characters)
        groups = {}
        for c in characters:
            groups.setdefault(c["identity_cluster"], []).append(ids[c["index"]])
        output = {"characters": nodes, "groups": sorted(sorted(g) for g in groups.values())}
    else:
        texts = _ordered_texts(structure)
        if kind == "graph_speaker":
            targets, target_key, link_key = characters, "characters", "speaker_links"
        else:
            tails = [t for t in structure.get("tails") or [] if is_box(t.get("bbox"))]
            targets, target_key, link_key = sorted(tails, key=lambda t: _reading_key(t["bbox"])), "tails", "tail_links"
        links = (structure.get("text_links") or {}).get("characters" if kind == "graph_speaker" else "tails") or []
        if not texts or not targets:
            return None
        text_nodes, text_ids = _nodes(texts)
        target_nodes, target_ids = _nodes(targets)
        if any(t not in text_ids or g not in target_ids for t, g in links):
            return None
        output = {"texts": text_nodes, target_key: target_nodes,
                  link_key: sorted([text_ids[t], target_ids[g]] for t, g in links)}
    return {"family": kind, "instruction": rng.choice(_GRAPH_INSTRUCTIONS[kind]) + PAGE_COORDINATES,
            "input": {}, "output": output, "reference_mode": "coordinates",
            "render": {"draw": False, "regions": []}, "variant": "graph_relations"}
