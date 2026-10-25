"""Instruction-driven comic answer formats: lossless, instruction-named, deterministic."""
import json
import random
import re
import unittest

from data.comic_formats import FORMATS, render_answer
from data.comic_tasks import messages_for, render_messages

BOXES = [[616.5, 507.5, 900.5, 659.5], [57.5, 405.5, 188.5, 527.5]]


def named_keys(instruction):
    return re.findall(r'"([A-Za-z0-9_]+)"', instruction)


class ComicFormatTest(unittest.TestCase):
    def render_all(self, output, answer_format, family=None, seeds=200):
        return [render_answer(output, answer_format, random.Random(s), family) for s in range(seeds)]

    def test_list_never_double_wraps(self):
        for output in (BOXES, [], ["a", "b"], [[BOXES[0]]]):
            for _, answer, used in self.render_all(output, "list", seeds=20):
                self.assertEqual(used, "list")
                self.assertEqual(json.loads(answer), output)
        for output in (7, "text", True, {"page": 2}):
            for _, answer, _ in self.render_all(output, "list", seeds=20):
                self.assertEqual(json.loads(answer), [output])

    def test_dictionary_key_is_named_in_instruction(self):
        keys = set()
        for output in (7, "text", BOXES, {"page": 2, "bbox": BOXES[0]}):
            for instruction, answer, used in self.render_all(output, "dictionary", seeds=50):
                (key, value), = json.loads(answer).items()
                self.assertEqual(value, output)
                self.assertIn(key, named_keys(instruction))
                keys.add(key)
        self.assertGreater(len(keys), 4)  # the key varies, so it must be read

    def test_normal_scalars_are_plain(self):
        for instruction, answer, _ in self.render_all(7, "normal", seeds=20):
            self.assertEqual(answer, "7")
        for _, answer, _ in self.render_all(False, "normal", seeds=20):
            self.assertEqual(answer, "false")
        for _, answer, _ in self.render_all("A door opens.", "normal", seeds=20):
            self.assertEqual(answer, "A door opens.")

    def test_structured_boxes_follow_named_layout(self):
        layouts = set()
        for instruction, answer, used in self.render_all(BOXES, "structured", "detection"):
            self.assertEqual(used, "structured")
            parsed = json.loads(answer)
            if all(isinstance(b, list) for b in parsed):
                self.assertEqual(parsed, BOXES)
                layouts.add("bare")
                continue
            keys = named_keys(instruction)
            restored = []
            for item in parsed:
                self.assertTrue(set(item) <= set(keys), (instruction, item))
                restored.append(next(iter(item.values())) if len(item) == 1 else list(item.values()))
            self.assertEqual(restored, BOXES)
            layouts.add(tuple(sorted(parsed[0])))
        self.assertIn(("box",), layouts)
        self.assertIn(("bbox_2d",), layouts)
        self.assertIn(("x1", "x2", "y1", "y2"), layouts)
        self.assertIn("bare", layouts)

    def test_empty_box_list_stays_empty_in_every_layout(self):
        for fmt in FORMATS:
            for _, answer, _ in self.render_all([], fmt, "detection", seeds=50):
                parsed = json.loads(answer)
                if isinstance(parsed, dict):
                    (parsed,) = parsed.values()
                self.assertEqual(parsed, [])

    def test_integer_page_lists_are_not_boxes(self):
        for instruction, answer, used in self.render_all([2, 0, 1, 3], "structured", "sequence_page_counts"):
            self.assertEqual(used, "dictionary")  # no box layout for page counts
            self.assertNotIn("x1", instruction)
            self.assertEqual(next(iter(json.loads(answer).values())), [2, 0, 1, 3])

    def test_structured_bool_strings_and_nested_boxes(self):
        answers = {a for _, a, _ in self.render_all(True, "structured", seeds=20)}
        self.assertEqual(answers, {"yes"})
        lines = ["Swile", "It's very becoming."]
        for instruction, answer, _ in self.render_all(lines, "structured", seeds=100):
            if answer.startswith("["):
                self.assertEqual([next(iter(o.values())) for o in json.loads(answer)], lines)
            elif "numbered" in instruction:
                self.assertEqual([l.split(". ", 1)[1] for l in answer.split("\n")], lines)
            else:
                self.assertEqual(answer.split("\n"), lines)
        # Multi-line items cannot use a line layout losslessly.
        for _, answer, _ in self.render_all(["a\nb", "c"], "structured", seeds=50):
            self.assertTrue(answer.startswith("["))
        nested = {"panels": [{"index": 0, "bbox": BOXES[0]}], "texts": []}
        for instruction, answer, _ in self.render_all(nested, "structured", "page_structure", seeds=50):
            key = named_keys(instruction)[0]
            self.assertNotIn('"bbox"', answer)
            self.assertEqual(json.loads(answer.replace(f'"{key}"', '"bbox"')), nested)

    def test_messages_are_deterministic_and_keep_images(self):
        task = {"instruction": "Locate all text regions.", "output": BOXES, "family": "detection"}
        a = render_messages(task, 1, "structured", random.Random(3))
        b = render_messages(task, 1, "structured", random.Random(3))
        self.assertEqual(a, b)
        labelled = set()
        for seed in range(40):
            messages, _ = render_messages(task, 1, "normal", random.Random(seed))
            content = messages[0]["content"]
            self.assertEqual(sum(p["type"] == "image" for p in content), 1)
            labelled.add(content[0]["type"] == "text")
            self.assertTrue(content[-1]["text"].startswith("Locate all text regions.\n"))
        self.assertEqual(labelled, {True, False})
        for seed in range(10):
            messages, _ = render_messages(task, 3, "normal", random.Random(seed))
            texts = [p["text"] for p in messages[0]["content"] if p["type"] == "text"]
            self.assertEqual(texts[:3], ["Page 1:", "Page 2:", "Page 3:"])
        # The legacy fixed wording is unchanged.
        legacy = messages_for(task, 1)
        self.assertEqual(json.loads(legacy[1]["content"][0]["text"]), BOXES)
        self.assertEqual(legacy[0]["content"][0], {"type": "text", "text": "Page 1:"})


if __name__ == "__main__":
    unittest.main()
