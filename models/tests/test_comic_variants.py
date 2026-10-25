"""Load-time identity crop queries, drawn references and identity balancing."""
from collections import Counter
import random
import unittest
from types import SimpleNamespace

from PIL import Image

from data.comic_tasks import TaskSelector, render_messages
from data.comic_variants import CROP_FAMILY, MARKED_NOTE, crop_query, mark_references

PALETTE = [{"name": n, "hex": h} for n, h in [("navy", "#000080"), ("dark red", "#8B0000"),
                                               ("teal", "#008080"), ("olive", "#666600")]]
RETRIEVAL = {
    "family": "identity_retrieval", "reference_mode": "coordinates",
    "instruction": "Locate all other appearances of the indicated character on this page. Return a "
                   "list of boxes. Coordinates are normalized to 0–1000 in the full page. "
                   "Reference boxes use [x1, y1, x2, y2].",
    "input": {"reference_character": [500.0, 100.0, 900.0, 400.0]},
    "output": [[100.0, 600.0, 300.0, 900.0]],
    "render": {"draw": False, "regions": []},
}


class VariantTest(unittest.TestCase):
    def test_crop_query_gives_crop_and_all_appearances(self):
        page = Image.new("RGB", (200, 400), "white")
        task, crop = crop_query(RETRIEVAL, page, random.Random(0))
        self.assertEqual(task["family"], CROP_FAMILY)
        self.assertEqual(task["input"], {})  # the crop replaces the coordinates
        self.assertEqual(task["output"], [[500.0, 100.0, 900.0, 400.0], [100.0, 600.0, 300.0, 900.0]])
        self.assertEqual(crop.size, (80, 120))  # 0.4 x 200 px, 0.3 x 400 px
        messages, _ = render_messages(task, 2, "normal", random.Random(0))
        content = messages[0]["content"]
        self.assertEqual([p.get("text") for p in content[:4:2]], ["Page:", "Character crop:"])
        self.assertEqual(sum(p["type"] == "image" for p in content), 2)
        self.assertNotIn("500.0", content[-1]["text"])  # no reference coordinates leak
        self.assertEqual(RETRIEVAL["family"], "identity_retrieval")  # original untouched

    def test_crop_query_rejects_ineligible(self):
        page = Image.new("RGB", (200, 400), "white")
        self.assertIsNone(crop_query({**RETRIEVAL, "reference_mode": "marked"}, page, random.Random(0)))
        self.assertIsNone(crop_query({**RETRIEVAL, "family": "detection"}, page, random.Random(0)))
        tiny = {**RETRIEVAL, "input": {"reference_character": [0.0, 0.0, 10.0, 10.0]}}
        self.assertIsNone(crop_query(tiny, page, random.Random(0)))  # 2 x 4 px crop

    def test_mark_references_matches_prepared_marked_style(self):
        pair = {"family": "character_identity", "reference_mode": "coordinates",
                "instruction": "Do these two regions show the same character? Coordinates are normalized "
                               "to 0–1000 in the full page. Reference boxes use [x1, y1, x2, y2].",
                "input": {"a": [1.0, 2.0, 3.0, 4.0], "b": [5.0, 6.0, 7.0, 8.0]}, "output": False,
                "render": {"draw": False, "style": "solid-color-v1", "regions": []}}
        marked = mark_references(pair, PALETTE, random.Random(1))
        # Same wording as prepared marked tasks: no coordinate note for a yes/no answer.
        self.assertEqual(marked["instruction"], "Do these two regions show the same character?" + MARKED_NOTE)
        colors = [marked["input"]["a"]["color"], marked["input"]["b"]["color"]]
        self.assertEqual(len(set(colors)), 2)
        self.assertEqual([(r["color"], r["bbox"]) for r in marked["render"]["regions"]],
                         list(zip(colors, [pair["input"]["a"], pair["input"]["b"]])))
        self.assertTrue(marked["render"]["draw"])
        self.assertEqual(marked["output"], False)
        # Box answers keep the coordinate sentence; nested region lists are converted.
        retrieval = mark_references(RETRIEVAL, PALETTE, random.Random(0))
        self.assertIn("Coordinates are normalized", retrieval["instruction"])
        order = {"reference_mode": "coordinates", "output": ["region_2", "region_1"],
                 "instruction": "Arrange the supplied panels region IDs. Reference boxes use [x1, y1, x2, y2].",
                 "input": {"regions": [{"id": "region_1", "bbox": [1.0, 2.0, 3.0, 4.0]},
                                       {"id": "region_2", "bbox": [5.0, 6.0, 7.0, 8.0]}]}}
        marked = mark_references(order, PALETTE, random.Random(0))
        self.assertEqual([r["id"] for r in marked["input"]["regions"]], ["region_1", "region_2"])
        self.assertTrue(all(set(r["bbox"]) == {"color"} for r in marked["input"]["regions"]))

    def test_mark_references_rejects_ineligible(self):
        no_refs = {**RETRIEVAL, "input": {}, "instruction": "Locate all panels on this page."}
        self.assertIsNone(mark_references(no_refs, PALETTE, random.Random(0)))
        self.assertIsNone(mark_references({**RETRIEVAL, "reference_mode": "marked"}, PALETTE, random.Random(0)))
        many = {**RETRIEVAL, "input": {"panels": [[1.0, 2.0, 3.0, 4.0]] * 5}}
        self.assertIsNone(mark_references(many, PALETTE, random.Random(0)))  # more boxes than colors


class FakeResolver:
    def __init__(self, outputs):
        self.outputs = outputs
        # Pair and grouping recipes use different catalog definitions.
        self.tasks = {"recipes": [{"task": "shared.pair" if isinstance(o, bool) else "shared.group"}
                                  for o in outputs]}

    def resolve(self, recipe, question):
        return {"family": "character_identity", "output": self.outputs[recipe]}


class IdentityBalanceTest(unittest.TestCase):
    def selector(self, pair_share=.5, positive_share=.5):
        selector = TaskSelector.__new__(TaskSelector)  # no catalog needed for this method
        selector.identity_pair_share, selector.identity_positive_share = pair_share, positive_share
        selector.identity_attempts = 16
        return selector

    def test_balances_pairs_groups_and_answers(self):
        # Local data: ~96% of entries are pairs, ~15% of pairs are "same"; ~4% grouping.
        outputs = [False] * 81 + [True] * 15 + [[[[1.0, 2.0, 3.0, 4.0]]]] * 4
        entries = [(i, 0, 100) for i in range(len(outputs))]
        rng, kinds = random.Random(0), Counter()
        for _ in range(2000):
            *_, task = self.selector()._balanced_identity(FakeResolver(outputs), entries, rng)
            out = task["output"]
            kinds["group" if not isinstance(out, bool) else ("same" if out else "different")] += 1
        self.assertAlmostEqual(kinds["group"] / 2000, .5, delta=.06)
        self.assertAlmostEqual(kinds["same"] / 2000, .25, delta=.06)
        self.assertAlmostEqual(kinds["different"] / 2000, .25, delta=.06)

    def test_falls_back_when_page_lacks_wanted_kind(self):
        entries = [(0, 0, 100)]
        for pair_share in (0., 1.):
            *_, task = self.selector(pair_share)._balanced_identity(FakeResolver([False]), entries,
                                                                    random.Random(0))
            self.assertIs(task["output"], False)


if __name__ == "__main__":
    unittest.main()


class DetectionResolver:
    """Whole-page detection for four categories plus one non-whole-page question."""
    CATEGORIES = {"panels": [[0.5, 0.5, 500.5, 500.5]], "character appearances": [[10.5, 10.5, 90.5, 90.5]],
                  "texts": [], "tails": [[1.5, 2.5, 3.5, 4.5]]}

    def __init__(self):
        self.items = [(f"Locate all {name} on this page. Return their bounding boxes.", out)
                      for name, out in self.CATEGORIES.items()]
        self.items.append(("Locate text regions 1–3, sorted by box top edge. Return their boxes.", []))
        self.tasks = {"recipes": [{"task": "shared.whole"}] * 4 + [{"task": "shared.ranged"}],
                      "context_index": {"4096": {"detection": [[i, 0, 1500] for i in range(5)]}}}

    def resolve(self, recipe, question):
        instruction, output = self.items[recipe]
        return {"family": "detection", "instruction": instruction, "input": {}, "output": output}


class CombinedDetectionTest(unittest.TestCase):
    def selector(self):
        selector = TaskSelector.__new__(TaskSelector)
        selector.context_weights = {4096: .5, 8192: .5}
        selector.sizer = SimpleNamespace(config={"image_tokens_per_page": 1024, "chat_tokens": 512,
                                                 "bucket_weights": {"4096": .1, "8192": .15, "12288": .5}})
        return selector

    def test_combined_prompt_names_keys_and_merges_answers(self):
        keys_seen = set()
        for seed in range(30):
            task, length = self.selector()._combined_detection(DetectionResolver(), random.Random(seed))
            self.assertEqual(task["family"], "detection_multi")
            keys = list(task["output"])
            self.assertGreaterEqual(len(keys), 2)
            for key in keys:
                self.assertIn(f'"{key}"', task["instruction"])
            expected = {"panels": "panels", "characters": "character appearances", "texts": "texts", "tails": "tails"}
            for key, boxes in task["output"].items():
                self.assertEqual(boxes, DetectionResolver.CATEGORIES[expected[key]])
            self.assertEqual(length, 1500 * len(keys) - 1536 * (len(keys) - 1))
            keys_seen.update(keys)
        self.assertEqual(keys_seen, {"panels", "characters", "texts", "tails"})

    def test_needs_two_categories(self):
        resolver = DetectionResolver()
        resolver.tasks["context_index"]["4096"]["detection"] = [[0, 0, 1500], [4, 0, 1500]]
        self.assertIsNone(self.selector()._combined_detection(resolver, random.Random(0)))


class RegionRelationsTest(unittest.TestCase):
    STRUCTURE = {
        "characters": [{"index": 0, "bbox": [0, 0, 10, 10], "identity_cluster": 0},
                       {"index": 1, "bbox": [20, 0, 30, 10], "identity_cluster": 1},
                       {"index": 2, "bbox": [40, 0, 50, 10], "identity_cluster": 0}],
        "texts": [{"index": 0, "bbox": [0, 50, 10, 60]}, {"index": 1, "bbox": [20, 50, 30, 60]}],
        "tails": [{"index": 0, "bbox": [0, 70, 5, 75]}],
        "text_links": {"characters": [[0, 2], [1, 1]], "tails": [[1, 0]]},
    }

    def test_pairs_follow_shuffled_ids(self):
        from data.comic_variants import region_relations
        for seed in range(20):
            task = region_relations(self.STRUCTURE, "character_identity", random.Random(seed))
            box_of = {r["id"]: r["box"] for r in task["input"]["characters"]}
            self.assertEqual(task["family"], "identity_pairs")
            self.assertEqual(len(task["output"]), 1)
            a, b = task["output"][0]
            self.assertLess(a, b)
            self.assertEqual(sorted([box_of[a], box_of[b]]), [[0, 0, 10, 10], [40, 0, 50, 10]])
            task = region_relations(self.STRUCTURE, "speaker_links", random.Random(seed))
            texts = {r["id"]: r["box"] for r in task["input"]["texts"]}
            chars = {r["id"]: r["box"] for r in task["input"]["characters"]}
            self.assertEqual(sorted((texts[t], chars[c]) for t, c in task["output"]),
                             [([0, 50, 10, 60], [40, 0, 50, 10]), ([20, 50, 30, 60], [20, 0, 30, 10])])
            task = region_relations(self.STRUCTURE, "tail_links", random.Random(seed))
            texts = {r["id"]: r["box"] for r in task["input"]["texts"]}
            tails = {r["id"]: r["box"] for r in task["input"]["tails"]}
            self.assertEqual([(texts[t], tails[g]) for t, g in task["output"]], [([20, 50, 30, 60], [0, 70, 5, 75])])

    def test_ineligible(self):
        from data.comic_variants import region_relations
        self.assertIsNone(region_relations(self.STRUCTURE, "detection", random.Random(0)))
        self.assertIsNone(region_relations({"characters": self.STRUCTURE["characters"][:1]},
                                           "character_identity", random.Random(0)))
        self.assertIsNone(region_relations({"texts": [], "tails": []}, "tail_links", random.Random(0)))
