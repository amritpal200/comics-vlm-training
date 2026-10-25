"""Load-time question paraphrases from a fixed table; dataset and catalog unchanged.

The table (assets/comic_question_paraphrases.json) maps each frozen catalog
template to meaning-preserving alternatives with the same placeholders. A task
is only paraphrased when its template and parameters reproduce its instruction
exactly, so a mismatch (other catalog, adapter wording) leaves it untouched.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import string

MULTI_PAGE_NOTE = " Pages are numbered from 1 in the supplied reading order."


def placeholders(template):
    return sorted(field for _, field, _, _ in string.Formatter().parse(template) if field)


def template_regex(template):
    """Full-match regex capturing each {name} placeholder of a multi-page template."""
    parts, names = [], set()
    for literal, field, _, _ in string.Formatter().parse(template):
        parts.append(re.escape(literal))
        if field:
            parts.append(f"(?P={field})" if field in names else f"(?P<{field}>.+?)")
            names.add(field)
    return re.compile("".join(parts), re.DOTALL)


class Paraphraser:
    def __init__(self, path, catalog):
        path = Path(path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
        table = json.loads(path.read_text())
        questions = {q["template"] for q in catalog["questions"].values()}
        self.single = table["single"]
        for template, options in self.single.items():
            if template not in questions:
                raise ValueError(f"Paraphrase key is not a catalog template: {template!r}")
            for option in options:
                if placeholders(option) != placeholders(template) or not option.endswith("{note}"):
                    raise ValueError(f"Paraphrase changes placeholders or note position: {option!r}")
        self.multi = {}
        catalog_multi = catalog["multi_page"]["templates"]
        for family, templates in table["multi"].items():
            for template, options in templates.items():
                if template not in catalog_multi.get(family, []):
                    raise ValueError(f"Paraphrase key is not a {family} template: {template!r}")
                if any(placeholders(o) != placeholders(template) for o in options):
                    raise ValueError(f"Paraphrase changes placeholders: {family} {template!r}")
                self.multi.setdefault(family, []).append((template_regex(template), options))
        self.catalog = catalog

    def single_page(self, task, resolver, recipe, question, rng):
        """Paraphrased instruction for a single-page catalog task, or None."""
        record = resolver.tasks["recipes"][recipe]
        entry = self.catalog["definitions"][record["task"]]["questions"][question]
        template = self.catalog["questions"][entry["id"]]["template"]
        options = self.single.get(template)
        parameters = (record.get("parameters") or [])
        if not options or question >= len(parameters):
            return None
        try:
            if template.format(**parameters[question]) != task["instruction"]:
                return None
            return rng.choice(options).format(**parameters[question])
        except (KeyError, IndexError, ValueError):
            return None

    def multi_page(self, task, rng):
        """Paraphrased instruction for a multi-page task (notes kept), or None."""
        head, note, rest = task["instruction"].partition(MULTI_PAGE_NOTE)
        for regex, options in self.multi.get(task.get("family"), []):
            match = regex.fullmatch(head)
            if match:
                return rng.choice(options).format(**match.groupdict()) + note + rest
        return None
