"""Associations as an inline graph (experiment e04, Code_trainVLM/sft/d_assoc.md).

A graph draw (a speaker_links / tail_links / character_identity draw turned into a page
graph, data.comic_graph_relations_probability) is answered in one of three layouts
(data.comic_graph_layouts):

  inline     every link is written next to its object and points back to an ID that is
             already written: characters (+identity), then tails, then texts (+speaker,
             +tail). Families graph_inline_full / _speaker / _tail / _identity.
  edges      node lists, then ID-pair edges (data/comic_variants.graph_relations; e02).
  box_pairs  links written directly as box pairs, the layout of the end-to-end benchmark
             prompts (our own wording): e2e_speaker_pairs, e2e_tail_pairs,
             e2e_character_groups.

Everything is built at load time from the page's page_structure; no new data.
link_spans() finds the characters of link values in a rendered answer, for the
link-token loss weight (data.comic_link_token_weight).
"""
from __future__ import annotations

import re

from data.comic_formats import is_box
from data.comic_variants import (GRAPH_FAMILIES, PAGE_COORDINATES, _ordered_characters, _ordered_texts,
                                 _reading_key, graph_relations)

LAYOUTS = ("inline", "edges", "box_pairs")
INLINE_FAMILIES = ("graph_inline_full", "graph_inline_speaker", "graph_inline_tail", "graph_inline_identity")
BOX_PAIR_FAMILIES = {"speaker_links": "e2e_speaker_pairs", "tail_links": "e2e_tail_pairs",
                     "character_identity": "e2e_character_groups"}
_INLINE_OF = {"speaker_links": "graph_inline_speaker", "tail_links": "graph_inline_tail",
              "character_identity": "graph_inline_identity"}
EDGE_CONTAINERS = {"graph_speaker": "speaker_links", "graph_tail": "tail_links", "graph_groups": "groups"}
PAIR_FAMILIES = ("speaker_pairs", "tail_pairs", "identity_pairs")
ASSOC_FAMILIES = (*INLINE_FAMILIES, *BOX_PAIR_FAMILIES.values())

# Key names vary; a link key names the list it points to or the instruction says so.
_NAMES = {
    "characters": ("characters", "people", "figures"),
    "tails": ("tails", "bubble_tails"),
    "texts": ("texts", "text_regions", "text_boxes"),
    "speaker": ("speaker", "speaker_id", "said_by", "character"),
    "tail": ("tail", "tail_id", "tail_ref"),
    "identity": ("identity", "cluster", "person"),
}
_FIELDS = {"graph_inline_full": ("characters", "tails", "texts", "identity", "speaker", "tail"),
           "graph_inline_speaker": ("characters", "texts", "speaker"),
           "graph_inline_tail": ("tails", "texts", "tail"),
           "graph_inline_identity": ("characters", "identity")}

_INTROS = {
    "graph_inline_full": (
        "Describe this page as a graph of its characters, speech-bubble tails and text regions.",
        "Map out the dialogue structure of this page: who appears, which tails there are, what text "
        "is written, who says each text and which tail belongs to it.",
        "List every character, every bubble tail and every text region on this page, and connect them.",
        "Build the full association graph of this manga page.",
        "Find all characters, tails and texts on this page; say which character speaks each text, which "
        "tail each text has, and which character appearances are the same person.",
        "Turn this page into a structured record of characters, tails and texts with their links.",
        "Annotate the page: locate the characters, the tails and the text regions, and link texts to "
        "speakers and tails and characters to identities.",
        "Give a complete graph of this page, where each text points to its speaker and its tail and each "
        "character carries an identity number.",
    ),
    "graph_inline_speaker": (
        "Find the characters and the text regions on this page and say who speaks each text.",
        "Describe who says what on this page.",
        "List every character and every text region on this page and attach each text to its speaker.",
        "Build the speaker graph of this page, with the speaker written next to each text.",
        "Locate all characters and texts on this page; for every text, give the character who says it.",
        "Annotate this page with its characters and its texts, linking each text to the speaking character.",
        "Map the dialogue on this page: which character says each text?",
        "Write down the characters and the text regions of this page together with the speaker of each text.",
    ),
    "graph_inline_tail": (
        "Find the speech-bubble tails and the text regions on this page and say which tail belongs to "
        "each text.",
        "Describe the bubble tails of this page and the texts they come from.",
        "List every tail and every text region on this page and attach each text to its tail.",
        "Build the tail graph of this page, with the tail written next to each text.",
        "Locate all tails and texts on this page; for every text, give the tail that points from it.",
        "Annotate this page with its text regions and bubble tails, linking each text to its tail.",
        "Which tail does each text on this page have? Give the tails and the texts with their links.",
        "Write down the tails and the text regions of this page together with the tail of each text.",
    ),
    "graph_inline_identity": (
        "Find every character appearance on this page and say which appearances are the same person.",
        "List all characters on this page with an identity number for each.",
        "Locate the characters on this page and group their appearances by identity.",
        "Number the character appearances on this page and mark which of them show the same character.",
        "Describe who appears on this page: every appearance with its box and its identity.",
        "Annotate each character on this page with the person it shows.",
        "Find all characters on this page; appearances of the same character get the same identity number.",
        "Write down the character appearances of this page and their identities.",
    ),
}

_BOX_PAIR_INTROS = {
    "e2e_speaker_pairs": (
        "Find every text on this page that a character says, together with that character.",
        "Pair each spoken text on this page with the character who says it.",
        "For this page, link the text regions to their speakers.",
        "Which character says each text on this page? Give the text and speaker locations.",
        "Locate the dialogue on this page and the speaker of every line.",
        "Match the text regions of this page to the characters speaking them.",
        "List the spoken texts of this page with their speakers.",
        "Connect each text region on this page to the character who speaks it.",
    ),
    "e2e_tail_pairs": (
        "Find every text on this page that has a speech-bubble tail, together with that tail.",
        "Pair each text region on this page with its bubble tail.",
        "For this page, link the text regions to their tails.",
        "Which tail belongs to each text on this page? Give the text and tail locations.",
        "Locate the bubble tails of this page and the texts they belong to.",
        "Match the text regions of this page to their speech-bubble tails.",
        "List the texts with tails on this page together with their tails.",
        "Connect each text region on this page to the tail of its bubble.",
    ),
    "e2e_character_groups": (
        "Group all character appearances on this page by identity.",
        "Which character appearances on this page show the same person? Group their boxes.",
        "Cluster the characters on this page so that each group is one person.",
        "Find every character appearance on this page and group the boxes by character.",
        "Sort the characters of this page into identity groups.",
        "Group the boxes of the characters on this page, one group per person.",
        "Collect the appearances of each character on this page into groups.",
        "Locate all characters on this page and put the appearances of the same person together.",
    ),
}
_PAIR_KEYS = {"e2e_speaker_pairs": (("text_box", "speaker_box"), ("text", "speaker"), ("bubble_box", "character_box"),
                                    ("text_bbox", "speaker_bbox")),
              "e2e_tail_pairs": (("text_box", "tail_box"), ("text", "tail"), ("text_bbox", "tail_bbox"))}


def _names(family, rng):
    return {field: rng.choice(_NAMES[field]) for field in _FIELDS[family]}


def _describe(family, names, rng):
    lists = [names[k] for k in ("characters", "tails", "texts") if k in names]
    quoted = ", ".join(f'"{n}"' for n in lists)
    parts = [rng.choice((f"Return a JSON object with the lists {quoted}, in this order.",
                         f"Answer with one JSON object whose keys are {quoted} (in this order), each holding a list."))]
    parts.append(rng.choice(('Every element has an "id" (numbered from 1 within its list) and a "bbox" [x1, y1, x2, y2].',
                             'Each element is an object with "id" (1, 2, 3, ... within its list) and "bbox" '
                             '[x1, y1, x2, y2].')))
    if "identity" in names:
        parts.append(f'Each element of "{names["characters"]}" also has "{names["identity"]}": the number of the '
                     'person it shows, the same for every appearance of one character, numbered from 1 in order '
                     'of first appearance.')
    if "speaker" in names:
        parts.append(f'Each element of "{names["texts"]}" also has "{names["speaker"]}": the "id" in '
                     f'"{names["characters"]}" of the character who says it, or null if no character says it.')
    if "tail" in names:
        parts.append(f'Each element of "{names["texts"]}" also has "{names["tail"]}": the "id" in "{names["tails"]}" '
                     'of the tail that points from it, or null if it has no tail.')
    order = []
    if "characters" in names:
        order.append("characters")
    if "texts" in names:
        order.append("texts")
    sentence = " and ".join(order).capitalize() + " follow the reading order" if order else ""
    if "tails" in names:
        sentence += ("; tails" if sentence else "Tails") + " follow the order of the texts they belong to, unattached tails last"
    parts.append(sentence + ".")
    return " ".join(parts)


def _links(structure, kind):
    """{text index: target index} for 'characters' or 'tails'; None if a text has two."""
    links = (structure.get("text_links") or {}).get(kind) or []
    out = {}
    for text, target in links:
        if text in out and out[text] != target:
            return None
        out[text] = target
    return out


def _tails(structure, texts, tail_of):
    """Tails in the order of the texts they belong to, unattached tails last."""
    tails = [t for t in structure.get("tails") or [] if is_box(t.get("bbox"))]
    first = {}
    for position, text in enumerate(texts):
        target = tail_of.get(text["index"])
        if target is not None:
            first.setdefault(target, position)
    return sorted(tails, key=lambda t: (first.get(t["index"], len(texts)), *_reading_key(t["bbox"])))


def _identities(characters):
    """{character index: identity number}, numbered by first appearance; None if incomplete."""
    numbers, out = {}, {}
    for c in characters:
        cluster = c.get("identity_cluster")
        if not isinstance(cluster, int) or isinstance(cluster, bool) or cluster < 0:
            return None
        out[c["index"]] = numbers.setdefault(cluster, len(numbers) + 1)
    return out


def _inline_output(structure, family, names):
    characters = _ordered_characters(structure)
    texts = _ordered_texts(structure)
    fields = _FIELDS[family]
    speaker_of = tail_of = identity = None
    if "speaker" in fields:
        speaker_of = _links(structure, "characters")
        if not speaker_of or not characters or not texts:
            return None
    if "tail" in fields:
        tail_of = _links(structure, "tails")
        if not tail_of or not texts:
            return None
    if "identity" in fields:
        identity = _identities(characters)
        if not identity or len(characters) < 2:
            return None
    char_ids = {c["index"]: i for i, c in enumerate(characters, 1)}
    output = {}
    if "characters" in fields:
        output[names["characters"]] = [
            {"id": char_ids[c["index"]], "bbox": c["bbox"],
             **({names["identity"]: identity[c["index"]]} if identity else {})} for c in characters]
    if "tails" in fields:
        tails = _tails(structure, texts, tail_of)
        if not tails:
            return None
        tail_ids = {t["index"]: i for i, t in enumerate(tails, 1)}
        output[names["tails"]] = [{"id": tail_ids[t["index"]], "bbox": t["bbox"]} for t in tails]
    if "texts" in fields:
        rows = []
        for i, t in enumerate(texts, 1):
            row = {"id": i, "bbox": t["bbox"]}
            if speaker_of is not None:
                target = speaker_of.get(t["index"])
                if target is not None and target not in char_ids:
                    return None
                row[names["speaker"]] = None if target is None else char_ids[target]
            if tail_of is not None:
                target = tail_of.get(t["index"])
                if target is not None and target not in tail_ids:
                    return None
                row[names["tail"]] = None if target is None else tail_ids[target]
            rows.append(row)
        output[names["texts"]] = rows
    return output


def inline_graph(structure, trigger, rng, full_share=0.4):
    """Inline graph task for a speaker/tail/identity draw: the full graph with probability
    full_share (if the page has speaker links, tail links and identities), else the
    trigger's own variant. None if the page lacks the needed labels."""
    choices = [_INLINE_OF[trigger]]
    if rng.random() < full_share:
        choices.insert(0, "graph_inline_full")
    for family in choices:
        names = _names(family, rng)
        output = _inline_output(structure, family, names)
        if output is None:
            continue
        link_keys = [names[k] for k in ("speaker", "tail", "identity") if k in names]
        instruction = rng.choice(_INTROS[family]) + " " + _describe(family, names, rng) + PAGE_COORDINATES
        return {"family": family, "instruction": instruction, "input": {}, "output": output,
                "reference_mode": "coordinates", "render": {"draw": False, "regions": []},
                "variant": "assoc_inline", "assoc": {"layout": "inline", "trigger": trigger, "link_keys": link_keys}}
    return None


def box_pairs(structure, trigger, rng):
    """Links written as box pairs (speaker / tail) or identity groups as box lists."""
    family = BOX_PAIR_FAMILIES[trigger]
    characters = _ordered_characters(structure)
    texts = _ordered_texts(structure)
    if family == "e2e_character_groups":
        identity = _identities(characters)
        if not identity or len(characters) < 2:
            return None
        groups = {}
        for c in characters:
            groups.setdefault(identity[c["index"]], []).append(c["bbox"])
        output = [groups[k] for k in sorted(groups)]
        instruction = (rng.choice(_BOX_PAIR_INTROS[family]) + " " + rng.choice((
            "Return a list of groups; each group lists the [x1, y1, x2, y2] boxes of one character's "
            "appearances. A character seen once is a group of one.",
            "Give one group per character, each a list of boxes [x1, y1, x2, y2]; include characters that "
            "appear only once.")) + " Order the groups by first appearance and the boxes in reading order.")
    else:
        kind = "characters" if family == "e2e_speaker_pairs" else "tails"
        link = _links(structure, kind)
        targets = characters if kind == "characters" else [t for t in structure.get("tails") or []
                                                            if is_box(t.get("bbox"))]
        boxes = {t["index"]: t["bbox"] for t in targets}
        if not link or not texts or any(v not in boxes for v in link.values()):
            return None
        a, b = rng.choice(_PAIR_KEYS[family])
        output = [{a: t["bbox"], b: boxes[link[t["index"]]]} for t in texts if t["index"] in link]
        what = "the character who says it" if kind == "characters" else "its tail"
        leave = "texts without a speaker" if kind == "characters" else "texts without a tail"
        instruction = (rng.choice(_BOX_PAIR_INTROS[family]) + " " + rng.choice((
            f'Return a JSON list with one object per text: "{a}" holds the text box and "{b}" the box of {what}, '
            f'both as [x1, y1, x2, y2].',
            f'Answer with a JSON list of objects {{"{a}": [x1, y1, x2, y2], "{b}": [x1, y1, x2, y2]}}, where '
            f'"{b}" is the box of {what}.')) + f" Follow the reading order of the texts and leave out {leave}.")
    return {"family": family, "instruction": instruction + PAGE_COORDINATES, "input": {}, "output": output,
            "reference_mode": "coordinates", "render": {"draw": False, "regions": []},
            "variant": "assoc_box_pairs", "assoc": {"layout": "box_pairs", "trigger": trigger}}


def assoc_graph(structure, trigger, layouts, rng, full_share=0.4):
    """One graph draw in the layout drawn from `layouts` ({layout: weight})."""
    from data.comic_sampling import weighted_pick
    if trigger not in GRAPH_FAMILIES:
        return None
    layout = weighted_pick(layouts, rng)
    if layout == "inline":
        return inline_graph(structure, trigger, rng, full_share)
    if layout == "box_pairs":
        return box_pairs(structure, trigger, rng)
    task = graph_relations(structure, trigger, rng)
    if task is not None:
        task["assoc"] = {"layout": "edges", "trigger": trigger}
    return task


# ---- link-token loss weights ------------------------------------------------------------

_DIGITS = re.compile(r"\d+")


def _bracket_end(text, start):
    """Index after the bracket that closes the one at text[start]."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(text)


def link_spans(task, answer, link_weight=1.0, pair_weight=1.0):
    """[(start, end, weight)] character spans of link values in a rendered answer:
    inline link keys (numbers only: null keeps weight 1, missing labels are not always
    "no link"), the ID values in edge lists, and every ID in *_pairs answers."""
    family = task.get("family")
    spans = []
    if family in INLINE_FAMILIES and link_weight != 1:
        keys = "|".join(re.escape(k) for k in (task.get("assoc") or {}).get("link_keys", ()))
        if keys:
            for match in re.finditer(rf'"(?:{keys})":\s*(\d+)', answer):
                spans.append((match.start(1), match.end(1), link_weight))
    elif family in EDGE_CONTAINERS and link_weight != 1:
        for match in re.finditer(rf'"{EDGE_CONTAINERS[family]}":\s*\[', answer):
            start = match.end() - 1
            end = _bracket_end(answer, start)
            spans += [(start + m.start(), start + m.end(), link_weight) for m in _DIGITS.finditer(answer[start:end])]
    elif family in PAIR_FAMILIES and pair_weight != 1:
        spans = [(m.start(), m.end(), pair_weight) for m in _DIGITS.finditer(answer)]
    return spans
