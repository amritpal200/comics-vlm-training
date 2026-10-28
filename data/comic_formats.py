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


def format_coordinates(output, family, coordinate_format):
    """Answer with box coordinates in the requested format (unchanged for "")."""
    if not coordinate_format:
        return output
    if coordinate_format not in COORDINATE_FORMATS:
        raise ValueError(f"Unknown coordinate format: {coordinate_format}")
    tokens = coordinate_format == "tokens"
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


def _dictionary(output, kind, rng):
    key = rng.choice(_DICT_KEYS[kind])
    instruction = rng.choice((
        f'Return a JSON object with the single key "{key}".',
        f'Respond with a JSON object of the form {{"{key}": ...}}.',
        f'Put the answer in a JSON object under the key "{key}", with no other keys.',
    ))
    return instruction, dumps({key: output})


def _structured_options(output, kind):
    """Shape-specific lossless layouts; each returns (instruction choices, answer)."""
    options = []
    if kind == "boxes":
        for key in _BOX_KEYS:
            options.append(((
                f'Return a JSON array of objects, each with the key "{key}" holding [x1, y1, x2, y2].',
                f'Format each box as an object {{"{key}": [x1, y1, x2, y2]}} inside a JSON list.',
                f'Answer with a JSON list where every element looks like {{"{key}": [x1, y1, x2, y2]}}.',
            ), dumps([{key: b} for b in output])))
        for names in _CORNERS:
            fields = ", ".join(f'"{n}"' for n in names)
            options.append(((
                f"Return a JSON list of objects with the keys {fields} for each box.",
                f"Write every box as a JSON object with keys {fields}, inside a JSON list.",
            ), dumps([dict(zip(names, b)) for b in output])))
        options.append(((
            "Return a JSON list of boxes, each written as [x1, y1, x2, y2].",
            "Answer with a JSON array of [x1, y1, x2, y2] boxes.",
        ), dumps(output)))
    elif kind == "box":
        for key in _BOX_KEYS:
            options.append(((
                f'Return a JSON object {{"{key}": [x1, y1, x2, y2]}}.',
                f'Answer with a JSON object whose only key "{key}" holds [x1, y1, x2, y2].',
            ), dumps({key: output})))
        for names in _CORNERS:
            fields = ", ".join(f'"{n}"' for n in names)
            options.append(((f"Return the box as a JSON object with the keys {fields}.",),
                            dumps(dict(zip(names, output)))))
        options.append((("Return the box as a JSON list [x1, y1, x2, y2].",), dumps(output)))
    elif kind == "box_groups":
        for key in ("boxes", "members", "appearances"):
            options.append(((
                f'Return a JSON list of groups, each an object {{"{key}": [[x1, y1, x2, y2], ...]}}.',
                f'Write each group as a JSON object with the key "{key}" listing its boxes, inside a JSON list.',
            ), dumps([{key: g} for g in output])))
    elif kind == "bool":
        options.append((("Answer yes or no.", "Reply with only yes or no."),
                        "yes" if output else "no"))
    elif kind == "str":
        options.append((("Return the answer as a JSON string.",
                         "Answer with a single JSON string."), dumps(output)))
    elif kind == "strings":
        # Line layouts are lossless only for nonempty single-line items.
        if output and all(s and "\n" not in s and s == s.strip() for s in output):
            options.append((("Write one item per line, with no numbering.",
                             "Put each item on its own line, without numbers or bullets."),
                            "\n".join(output)))
            options.append((('Write each item on its own line, numbered "1.", "2.", and so on.',),
                            "\n".join(f"{i}. {s}" for i, s in enumerate(output, 1))))
        for key in ("text", "value", "item"):
            options.append(((f'Return a JSON list of objects, each with the key "{key}".',
                             f'Answer with a JSON array whose elements look like {{"{key}": "..."}}.'),
                            dumps([{key: s} for s in output])))
    if has_key(output, "bbox"):
        # Structured answers (page structure, captions/OCR with boxes, navigation).
        for key in ("box", "bbox_2d", "bounding_box"):
            if not has_key(output, key):
                options.append(((f'Return the answer as JSON and name every bounding-box field "{key}".',
                                 f'Answer in JSON, using the key "{key}" for every box.'),
                                dumps(rename_key(output, "bbox", key))))
    return options


def render_answer(output, answer_format, rng, family=None, coordinate_format=""):
    """Return (format instruction, assistant answer text, format actually used)."""
    output = format_coordinates(output, family, coordinate_format)
    if answer_format == "json":  # legacy fixed wording
        return "Return the answer as a JSON value, without a Markdown code block.", dumps(output), "json"
    if answer_format == "wrapped":  # legacy fixed key
        return 'Return a JSON object with the single key "answer".', dumps({"answer": output}), "wrapped"
    if answer_format not in FORMATS:
        raise ValueError(f"Unsupported answer format: {answer_format}")
    kind = _kind(output, family)
    if answer_format == "structured":
        options = _structured_options(output, kind)
        if not options:
            answer_format = "dictionary"  # no shape-specific layout for this answer
        else:
            instructions, answer = rng.choice(options)
            return rng.choice(instructions), answer, "structured"
    render = {"normal": _normal, "list": _list, "dictionary": _dictionary}[answer_format]
    instruction, answer = render(output, kind, rng)
    return instruction, answer, answer_format
