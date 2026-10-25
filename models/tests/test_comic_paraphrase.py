"""Load-time question paraphrases: exact-render guard, notes kept, table validation."""
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

from data.comic_paraphrase import MULTI_PAGE_NOTE, Paraphraser

REAL_CATALOG = Path("/data/151-3/comics/task_catalog/task_catalog_v1.json")
CATALOG = {
    "questions": {"q1": {"template": "How many {p0} are on this page?{note}"}},
    "definitions": {"d1": {"questions": [{"id": "q1", "variant": 0}]}},
    "multi_page": {"templates": {"sequence_transcription": [
        "Transcribe text regions {range} on page {page} in reading order."]}},
}
TABLE = {
    "single": {"How many {p0} are on this page?{note}": ["Count the {p0} on this page.{note}"]},
    "multi": {"sequence_transcription": {
        "Transcribe text regions {range} on page {page} in reading order.":
            ["On page {page}, read text regions {range} in reading order."]}},
}


def paraphraser(table=TABLE, catalog=CATALOG):
    path = Path(tempfile.mkdtemp()) / "table.json"
    path.write_text(json.dumps(table))
    return Paraphraser(path, catalog)


class ParaphraseTest(unittest.TestCase):
    def resolver(self, parameters):
        return SimpleNamespace(tasks={"recipes": [{"task": "d1", "parameters": [parameters]}]})

    def test_single_page_keeps_parameters_and_note(self):
        note = " Coordinates are normalized to 0–1000 in the full page."
        task = {"instruction": "How many panels are on this page?" + note}
        new = paraphraser().single_page(task, self.resolver({"p0": "panels", "note": note}), 0, 0, random.Random(0))
        self.assertEqual(new, "Count the panels on this page." + note)

    def test_single_page_requires_exact_render(self):
        task = {"instruction": "How many panels are on this page? (edited by a variant)"}
        new = paraphraser().single_page(task, self.resolver({"p0": "panels", "note": ""}), 0, 0, random.Random(0))
        self.assertIsNone(new)

    def test_multi_page_keeps_trailing_notes(self):
        rest = MULTI_PAGE_NOTE + " Boxes use [x1, y1, x2, y2]."
        task = {"family": "sequence_transcription",
                "instruction": "Transcribe text regions 4–6 on page 2 in reading order." + rest}
        new = paraphraser().multi_page(task, random.Random(0))
        self.assertEqual(new, "On page 2, read text regions 4–6 in reading order." + rest)
        self.assertIsNone(paraphraser().multi_page({**task, "instruction": "Something else." + rest},
                                                   random.Random(0)))

    def test_table_validation(self):
        bad_placeholder = {**TABLE, "single": {"How many {p0} are on this page?{note}": ["Count them.{note}"]}}
        with self.assertRaises(ValueError):
            paraphraser(bad_placeholder)
        unknown = {**TABLE, "single": {"Not a template.{note}": ["Still not.{note}"]}}
        with self.assertRaises(ValueError):
            paraphraser(unknown)

    @unittest.skipUnless(REAL_CATALOG.exists(), "frozen catalog not available")
    def test_shipped_table_matches_frozen_catalog(self):
        catalog = json.loads(REAL_CATALOG.read_text())
        loaded = Paraphraser("assets/comic_question_paraphrases.json", catalog)
        templates = {q["template"] for q in catalog["questions"].values()}
        self.assertEqual(set(loaded.single), templates)  # every catalog question has paraphrases
        self.assertEqual(sum(len(v) for v in loaded.multi.values()),
                         sum(len(v) for v in catalog["multi_page"]["templates"].values()))


if __name__ == "__main__":
    unittest.main()
