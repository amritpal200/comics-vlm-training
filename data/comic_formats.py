"""Instruction-driven answer formats for comic tasks; no torch/model dependency.

Every format is lossless: the requested structure carries the canonical answer
unchanged. The instruction names every structural choice (key names, box layout,
list/line layout), so the model must read it instead of memorizing one layout
per task family. A list request never wraps an answer that is already a list.
"""
from __future__ import annotations

import json
from numbers import Real

FORMATS = ("normal", "list", "dictionary", "structured")
# Recorded in fixed-validation manifests; bump when rendered answers/prompts change.
# 3: load-time identity crop-query and marked-reference variants.
# 4: combined whole-page detection prompts.
# 5: question paraphrases.
# 6: relations between numbered regions as ID pairs.
FORMAT_VERSION = 6
LEGACY_FORMATS = ("json", "wrapped")

NO_FENCE = " Do not use a Markdown code block."


def dumps(value):
    if _has_coordinate_token(value):
        return _dumps_with_tokens(value)
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


# ---- coordinate formats (data v2; comic_coordinate_format) ----------------------------
# "" keeps stored coordinates (e.g. 123.5); "integer" rounds box coordinates; "tokens"
# rounds and writes each coordinate as one added token <cN>, N in 0..1000
# (utils/add_coordinate_tokens.py adds them to the tokenizer and embedding). Only box
# coordinates change: IDs, counts, page numbers and prompt reference boxes never do.
COORDINATE_FORMATS = ("", "integer", "tokens")
COORDINATE_TOKENS = [f"<c{i}>" for i in range(1001)]
# Families whose whole answer is a box, a box list or box groups.
BOX_ANSWER_FAMILIES = {"detection", "identity_retrieval", "identity_retrieval_crop", "speaker_links",
                       "tail_links", "caption_localization", "panel_navigation", "panel_selection",
                       "character_identity"}
_BOX_FIELDS = {"bbox", "box", "boxes"}
# Box pairs under varied key names (e04, data/comic_assoc.py): every box is rounded.
ANY_BOX_FAMILIES = {"e2e_speaker_pairs", "e2e_tail_pairs", "e2e_character_groups"}


class Coordinate(int):
    """A rounded box coordinate written as the added token <cN> by dumps()."""


def _has_coordinate_token(value):
    if isinstance(value, Coordinate):
        return True
    if isinstance(value, dict):
        return any(_has_coordinate_token(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_coordinate_token(v) for v in value)
    return False


def _dumps_with_tokens(value):
    if isinstance(value, Coordinate):
        return f"<c{int(value)}>"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(str(k), ensure_ascii=False)}: {_dumps_with_tokens(v)}"
                               for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(_dumps_with_tokens(v) for v in value) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _round(x, tokens):
    value = min(1000, max(0, int(x + 0.5) if x >= 0 else 0))
    return Coordinate(value) if tokens else value


def _boxes(value, tokens):
    """Round a box, a box list or box groups; anything else unchanged."""
    if is_box(value):
        return [_round(v, tokens) for v in value]
    if isinstance(value, list) and value and all(is_box(b) or isinstance(b, list) for b in value):
        return [_boxes(v, tokens) for v in value]
    return value


def _fields(value, tokens):
    """Round boxes stored under box fields (bbox/box/boxes) anywhere in the answer."""
    if isinstance(value, dict):
        return {k: (_boxes(v, tokens) if k in _BOX_FIELDS else _fields(v, tokens)) for k, v in value.items()}
    if isinstance(value, list):
        return [_fields(v, tokens) for v in value]
    return value


def _any_boxes(value, tokens):
    if is_box(value):
        return [_round(v, tokens) for v in value]
    if isinstance(value, dict):
        return {k: _any_boxes(v, tokens) for k, v in value.items()}
    if isinstance(value, list):
        return [_any_boxes(v, tokens) for v in value]
    return value


def format_coordinates(output, family, coordinate_format):
    """Answer with box coordinates in the requested format (unchanged for "")."""
    if not coordinate_format:
        return output
    if coordinate_format not in COORDINATE_FORMATS:
        raise ValueError(f"Unknown coordinate format: {coordinate_format}")
    tokens = coordinate_format == "tokens"
    if family in ANY_BOX_FAMILIES:
        return _any_boxes(output, tokens)
    if family in BOX_ANSWER_FAMILIES and isinstance(output, list):
        return _boxes(output, tokens) if all(not isinstance(v, dict) for v in output) else _fields(output, tokens)
    if family == "detection_multi" and isinstance(output, dict):
        return {k: _boxes(v, tokens) for k, v in output.items()}
    return _fields(output, tokens)


def is_number(x):
    return isinstance(x, Real) and not isinstance(x, bool)


def is_box(x):
    return isinstance(x, list) and len(x) == 4 and all(is_number(v) for v in x)


def is_box_list(x):
    return isinstance(x, list) and all(is_box(b) for b in x)


def is_box_groups(x):
    return isinstance(x, list) and bool(x) and all(isinstance(g, list) and g and is_box_list(g) for g in x)


def is_str_list(x):
    return isinstance(x, list) and all(isinstance(s, str) for s in x)


def has_key(value, key):
    if isinstance(value, dict):
        return key in value or any(has_key(v, key) for v in value.values())
    if isinstance(value, list):
        return any(has_key(v, key) for v in value)
    return False


def rename_key(value, old, new):
    if isinstance(value, dict):
        return {(new if k == old else k): rename_key(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [rename_key(v, old, new) for v in value]
    return value


# An empty list is a box list only for these families; otherwise a text list.
BOX_LIST_FAMILIES = {"detection", "identity_retrieval", "identity_retrieval_crop",
                     "speaker_links", "tail_links"}
# Integer lists here are page counts/numbers; four of them must not look like a box.
INTEGER_LIST_FAMILIES = {"sequence_page_counts", "sequence_comparison"}


def _kind(output, family=None):
    if isinstance(output, bool):
        return "bool"
    if isinstance(output, int):
        return "int"
    if isinstance(output, str):
        return "str"
    if family in INTEGER_LIST_FAMILIES:
        return "other"
    if output == []:
        return "boxes" if family in BOX_LIST_FAMILIES else "strings"
    if is_box(output):
        return "box"
    if is_box_list(output):
        return "boxes"
    if is_box_groups(output):
        return "box_groups"
    if is_str_list(output):
        return "strings"
    return "other"


_DICT_KEYS = {
    "int": ("answer", "count", "value", "total", "result"),
    "bool": ("answer", "result", "value"),
    "str": ("answer", "text", "result", "response"),
    "box": ("answer", "box", "bbox", "result"),
    "boxes": ("answer", "boxes", "bboxes", "results", "detections"),
    "box_groups": ("answer", "groups", "clusters", "result"),
    "strings": ("answer", "items", "texts", "result"),
    "other": ("answer", "result", "output", "data"),
}
_BOX_KEYS = ("box", "bbox", "bbox_2d", "bounding_box", "coordinates")
_CORNERS = (("x1", "y1", "x2", "y2"), ("xmin", "ymin", "xmax", "ymax"))
_GROUP_KEYS = ("boxes", "members", "appearances")
_TEXT_KEYS = ("text", "value", "item")
_RENAME_KEYS = ("box", "bbox_2d", "bounding_box")
# Format pools: "sft" is what supervised training uses; "rl" holds key names and layouts
# SFT never used (RL rewards following them); "heldout" is used only to evaluate
# generalization to unseen formats. Instruction wording is shared; only names differ.
POOLS = {
    "sft": {"dict": _DICT_KEYS, "box": _BOX_KEYS, "corners": _CORNERS, "group": _GROUP_KEYS,
            "text": _TEXT_KEYS, "rename": _RENAME_KEYS},
    "rl": {"dict": {"int": ("number", "n"), "bool": ("is_true", "flag"), "str": ("content", "reply"),
                    "box": ("region", "rect"), "boxes": ("regions", "rects"),
                    "box_groups": ("identities", "sets"), "strings": ("lines", "entries"),
                    "other": ("payload", "content")},
           "box": ("rect", "region", "bounds"), "corners": (("left", "top", "right", "bottom"),),
           "group": ("items", "instances"), "text": ("line", "string"), "rename": ("rect", "region")},
    "heldout": {"dict": {"int": ("quantity",), "bool": ("verdict",), "str": ("message",), "box": ("location",),
                         "boxes": ("locations",), "box_groups": ("characters",), "strings": ("records",),
                         "other": ("response",)},
                "box": ("location", "span"), "corners": (("x_min", "y_min", "x_max", "y_max"),),
                "group": ("occurrences",), "text": ("entry",), "rename": ("location",)},
}


def _normal(output, kind, rng):
    if kind == "str":
        return rng.choice(("Answer in plain text.", "Reply with plain text only, not JSON.",
                           "Give the answer as plain text.")), output
    if kind == "int":
        return rng.choice(("Answer with a single integer.", "Reply with just the number.",
                           "Give only the number, with no other text.")), dumps(output)
    if kind == "bool":
        return rng.choice(("Answer true or false.", "Reply with only true or false.",
                           "Answer with the JSON boolean true or false.")), dumps(output)
    return rng.choice(("Return the answer as JSON.", "Respond with a JSON value only.",
                       "Output valid JSON and nothing else.",
                       "Return the answer as a JSON value.")) + NO_FENCE, dumps(output)


def _list(output, kind, rng):
    if isinstance(output, list):
        return rng.choice(("Return a JSON list.", "Answer with a JSON array.",
                           "Respond with a JSON list only.")) + NO_FENCE, dumps(output)
    return rng.choice(("Return a JSON list with the answer as its only element.",
                       "Wrap the answer in a JSON array with one element.",
                       "Answer with a one-element JSON list.")), dumps([output])


def _dictionary(output, kind, rng, pool="sft"):
    key = rng.choice(POOLS[pool]["dict"][kind])
    instruction = rng.choice((
        f'Return a JSON object with the single key "{key}".',
        f'Respond with a JSON object of the form {{"{key}": ...}}.',
        f'Put the answer in a JSON object under the key "{key}", with no other keys.',
    ))
    return instruction, dumps({key: output}), {"key": key}


def _structured_options(output, kind, pool="sft"):
    """Shape-specific lossless layouts; each returns (instruction choices, answer, layout).
    ``layout`` names the structure so parse_answer can invert it exactly."""
    names = POOLS[pool]
    options = []
    if kind == "boxes":
        for key in names["box"]:
            options.append(((
                f'Return a JSON array of objects, each with the key "{key}" holding [x1, y1, x2, y2].',
                f'Format each box as an object {{"{key}": [x1, y1, x2, y2]}} inside a JSON list.',
                f'Answer with a JSON list where every element looks like {{"{key}": [x1, y1, x2, y2]}}.',
            ), dumps([{key: b} for b in output]), {"layout": "box_objects", "key": key}))
        for corners in names["corners"]:
            fields = ", ".join(f'"{n}"' for n in corners)
            options.append(((
                f"Return a JSON list of objects with the keys {fields} for each box.",
                f"Write every box as a JSON object with keys {fields}, inside a JSON list.",
            ), dumps([dict(zip(corners, b)) for b in output]), {"layout": "corner_objects", "names": list(corners)}))
        options.append(((
            "Return a JSON list of boxes, each written as [x1, y1, x2, y2].",
            "Answer with a JSON array of [x1, y1, x2, y2] boxes.",
        ), dumps(output), {"layout": "json"}))
    elif kind == "box":
        for key in names["box"]:
            options.append(((
                f'Return a JSON object {{"{key}": [x1, y1, x2, y2]}}.',
                f'Answer with a JSON object whose only key "{key}" holds [x1, y1, x2, y2].',
            ), dumps({key: output}), {"layout": "box_object", "key": key}))
        for corners in names["corners"]:
            fields = ", ".join(f'"{n}"' for n in corners)
            options.append(((f"Return the box as a JSON object with the keys {fields}.",),
                            dumps(dict(zip(corners, output))), {"layout": "corner_object", "names": list(corners)}))
        options.append((("Return the box as a JSON list [x1, y1, x2, y2].",), dumps(output), {"layout": "json"}))
    elif kind == "box_groups":
        for key in names["group"]:
            options.append(((
                f'Return a JSON list of groups, each an object {{"{key}": [[x1, y1, x2, y2], ...]}}.',
                f'Write each group as a JSON object with the key "{key}" listing its boxes, inside a JSON list.',
            ), dumps([{key: g} for g in output]), {"layout": "group_objects", "key": key}))
    elif kind == "bool":
        options.append((("Answer yes or no.", "Reply with only yes or no."),
                        "yes" if output else "no", {"layout": "yes_no"}))
    elif kind == "str":
        options.append((("Return the answer as a JSON string.",
                         "Answer with a single JSON string."), dumps(output), {"layout": "json"}))
    elif kind == "strings":
        # Line layouts are lossless only for nonempty single-line items.
        if output and all(s and "\n" not in s and s == s.strip() for s in output):
            options.append((("Write one item per line, with no numbering.",
                             "Put each item on its own line, without numbers or bullets."),
                            "\n".join(output), {"layout": "lines"}))
            options.append((('Write each item on its own line, numbered "1.", "2.", and so on.',),
                            "\n".join(f"{i}. {s}" for i, s in enumerate(output, 1)), {"layout": "numbered_lines"}))
        for key in names["text"]:
            options.append(((f'Return a JSON list of objects, each with the key "{key}".',
                             f'Answer with a JSON array whose elements look like {{"{key}": "..."}}.'),
                            dumps([{key: s} for s in output]), {"layout": "text_objects", "key": key}))
    if has_key(output, "bbox"):
        # Structured answers (page structure, captions/OCR with boxes, navigation).
        for key in names["rename"]:
            if not has_key(output, key):
                options.append(((f'Return the answer as JSON and name every bounding-box field "{key}".',
                                 f'Answer in JSON, using the key "{key}" for every box.'),
                                dumps(rename_key(output, "bbox", key)), {"layout": "renamed_bbox", "key": key}))
    return options


def render_answer_with_spec(output, answer_format, rng, family=None, coordinate_format="", pool="sft"):
    """render_answer plus the format spec that parse_answer needs to invert the answer.
    Uses the rng exactly like render_answer (same instruction and answer)."""
    output = format_coordinates(output, family, coordinate_format)
    if answer_format == "json":  # legacy fixed wording
        return ("Return the answer as a JSON value, without a Markdown code block.", dumps(output), "json",
                {"format": "json"})
    if answer_format == "wrapped":  # legacy fixed key
        return ('Return a JSON object with the single key "answer".', dumps({"answer": output}), "wrapped",
                {"format": "dictionary", "key": "answer"})
    if answer_format not in FORMATS:
        raise ValueError(f"Unsupported answer format: {answer_format}")
    kind = _kind(output, family)
    spec = {"kind": kind, "family": family, "coordinate_format": coordinate_format, "pool": pool}
    if answer_format == "structured":
        options = _structured_options(output, kind, pool)
        if not options:
            answer_format = "dictionary"  # no shape-specific layout for this answer
        else:
            instructions, answer, layout = rng.choice(options)
            return rng.choice(instructions), answer, "structured", {**spec, "format": "structured", **layout}
    if answer_format == "dictionary":
        instruction, answer, extra = _dictionary(output, kind, rng, pool)
        return instruction, answer, "dictionary", {**spec, "format": "dictionary", **extra}
    if answer_format == "list":
        instruction, answer = _list(output, kind, rng)
        return instruction, answer, "list", {**spec, "format": "list", "wrapped": not isinstance(output, list)}
    instruction, answer = _normal(output, kind, rng)
    return instruction, answer, "normal", {**spec, "format": "normal"}


def render_answer(output, answer_format, rng, family=None, coordinate_format=""):
    """Return (format instruction, assistant answer text, format actually used)."""
    instruction, answer, used, _ = render_answer_with_spec(output, answer_format, rng, family, coordinate_format)
    return instruction, answer, used


# ---- strict parsing (RL rewards): the exact inverse of render_answer_with_spec ----------

class ParseError(ValueError):
    """The answer does not follow the requested format (reward 0)."""


_TOKEN = None


def _json(text):
    global _TOKEN
    if _TOKEN is None:
        import re
        _TOKEN = re.compile(r"<c(\d{1,4})>")
    text = _TOKEN.sub(r"\1", text)  # coordinate tokens -> numbers
    if text != text.strip() and text.strip().startswith("```"):
        raise ParseError("Markdown fence")
    try:
        return json.loads(text)
    except (ValueError, TypeError) as error:
        raise ParseError(f"invalid JSON: {error}") from error


def _need(condition, message):
    if not condition:
        raise ParseError(message)


def _check_kind(value, kind):
    """Shape check against the answer kind of the reference."""
    if kind == "int":
        _need(isinstance(value, int) and not isinstance(value, bool), "expected an integer")
    elif kind == "bool":
        _need(isinstance(value, bool), "expected a boolean")
    elif kind == "str":
        _need(isinstance(value, str), "expected a string")
    elif kind == "box":
        _need(is_box(value), "expected a box")
    elif kind == "boxes":
        _need(isinstance(value, list) and all(is_box(b) for b in value), "expected a list of boxes")
    elif kind == "box_groups":
        _need(isinstance(value, list) and all(isinstance(g, list) and g and all(is_box(b) for b in g)
                                              for g in value), "expected groups of boxes")
    elif kind == "strings":
        _need(isinstance(value, list) and all(isinstance(s, str) for s in value), "expected a list of strings")
    return value


def parse_answer(text, spec):
    """Canonical answer from a model response, or ParseError if it does not follow `spec`
    (from render_answer_with_spec). Leading/trailing whitespace is ignored; anything else
    (prose, Markdown fences, other keys or layouts, truncation) is an error."""
    if not isinstance(text, str):
        raise ParseError("no text")
    text = text.strip()
    kind, fmt = spec.get("kind"), spec["format"]
    if fmt == "json":
        return _json(text)
    if fmt == "normal":
        if kind == "str":
            _need(text != "", "empty answer")
            return text
        return _check_kind(_json(text), kind)
    if fmt == "list":
        value = _json(text)
        _need(isinstance(value, list), "expected a JSON list")
        if spec.get("wrapped"):
            _need(len(value) == 1, "expected a one-element list")
            value = value[0]
        return _check_kind(value, kind)
    if fmt == "dictionary":
        value = _json(text)
        _need(isinstance(value, dict) and list(value) == [spec["key"]], f'expected only the key "{spec["key"]}"')
        return _check_kind(value[spec["key"]], kind)
    layout = spec.get("layout")
    if layout == "yes_no":
        _need(text in ("yes", "no"), "expected yes or no")
        return text == "yes"
    if layout in ("lines", "numbered_lines"):
        _need(text != "", "empty answer")
        lines = text.split("\n")
        if layout == "numbered_lines":
            items = []
            for i, line in enumerate(lines, 1):
                _need(line.startswith(f"{i}. "), "expected numbered lines")
                items.append(line[len(f"{i}. "):])
            lines = items
        _need(all(line and line == line.strip() for line in lines), "empty or padded line")
        return lines
    value = _json(text)
    if layout == "json":
        return _check_kind(value, kind)
    if layout in ("box_objects", "group_objects", "text_objects"):
        key = spec["key"]
        _need(isinstance(value, list) and all(isinstance(x, dict) and list(x) == [key] for x in value),
              f'expected a list of objects with only the key "{key}"')
        return _check_kind([x[key] for x in value], kind)
    if layout in ("corner_objects", "corner_object"):
        names = spec["names"]
        items = value if layout == "corner_objects" else [value]
        _need(isinstance(items, list) and all(isinstance(x, dict) and list(x) == names for x in items),
              f"expected objects with the keys {names}")
        boxes = [[x[n] for n in names] for x in items]
        return _check_kind(boxes if layout == "corner_objects" else boxes[0], kind)
    if layout == "box_object":
        _need(isinstance(value, dict) and list(value) == [spec["key"]], f'expected only the key "{spec["key"]}"')
        return _check_kind(value[spec["key"]], kind)
    if layout == "renamed_bbox":
        _need(not has_key(value, "bbox"), 'used "bbox" instead of the requested key')
        return rename_key(value, spec["key"], "bbox")
    raise ParseError(f"unknown layout {layout}")
