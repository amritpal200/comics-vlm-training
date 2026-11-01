"""RL R0.2: strict parsing (exact inverse of rendering) and the shared reward.
CPU only; real catalog tasks from the synthetic fixture pages of test_comic_training.

    python -m pytest -q models/tests/test_rl_rewards.py
"""
import itertools
import json
from pathlib import Path
import random
import tempfile
import time
import unittest

from data.comic_formats import FORMATS, ParseError, format_coordinates, parse_answer, render_answer_with_spec
from rl.metrics import linear_sum_assignment_max, matches
from rl.rewards import RL_FAMILIES, NotRLFamily, reward


def spec_for(output, family, fmt="normal", coordinates="", seed=0):
    instruction, answer, used, spec = render_answer_with_spec(output, fmt, random.Random(seed), family, coordinates)
    return answer, spec


class HungarianTests(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = random.Random(0)
        for _ in range(300):
            n, m = rng.randint(1, 5), rng.randint(1, 5)
            scores = [[rng.choice([0, rng.random()]) for _ in range(m)] for _ in range(n)]
            rows, cols = linear_sum_assignment_max(scores)
            got = sum(scores[r][c] for r, c in zip(rows, cols))
            k = min(n, m)
            best = max(sum(scores[r][c] for r, c in zip(rs, cs))
                       for rs in itertools.combinations(range(n), k)
                       for cs in itertools.permutations(range(m), k))
            self.assertAlmostEqual(got, best, places=9)
            self.assertEqual(len(set(rows)), len(rows))
            self.assertEqual(len(set(cols)), len(cols))

    def test_duplicates_match_once(self):
        gold = [[0, 0, 100, 100]]
        self.assertEqual(matches([[0, 0, 100, 100], [0, 0, 100, 100]], gold, 0.5), 1)


class RoundTripTests(unittest.TestCase):
    """parse(render(x)) == x for every family x format x coordinate format, on real
    catalog tasks (synthetic fixture pages) and on load-time variant shapes."""

    @classmethod
    def setUpClass(cls):
        from comic_maestro.instructions.compact import TaskCatalog
        from data.comic_resolver import TrainingCompactResolver
        from data.comic_tasks import NoTask
        from models.tests.test_comic_training import fixture
        temporary = tempfile.TemporaryDirectory()
        cls.temporary = temporary
        root = Path(temporary.name)
        pages, _, catalog_path = fixture(root)
        catalog = TaskCatalog.load(catalog_path)
        cls.tasks = []
        for i in range(6):
            document = json.loads((pages / f"p{i:02d}.json").read_text())
            resolver = TrainingCompactResolver(document, catalog)
            for families in resolver.tasks["context_index"].values():
                for family, entries in families.items():
                    for recipe, question, _ in entries:
                        try:
                            task = resolver.resolve(recipe, question)
                        except NoTask:
                            continue
                        cls.tasks.append((family, task["output"]))
        boxes = [[10.5, 20.5, 300.5, 400.5], [500, 600, 700, 800.5]]
        cls.tasks += [
            ("detection_multi", {"panels": boxes, "tails": []}),
            ("counting_grounded", {"boxes": boxes, "count": 2}),
            ("graph_speaker", {"texts": [{"id": 1, "bbox": boxes[0]}], "characters": [{"id": 1, "bbox": boxes[1]}],
                               "speaker_links": [[1, 1]]}),
            ("graph_groups", {"characters": [{"id": 1, "bbox": boxes[0]}, {"id": 2, "bbox": boxes[1]}],
                              "groups": [[1], [2]]}),
            ("speaker_pairs", [[0, 1], [2, 0]]),
            ("sequence_page_counts", [2, 1, 5, 4]),
            ("sequence_navigation", {"page": 3, "bbox": boxes[0]}),
            ("character_identity", [[boxes[0], boxes[1]]]),
            ("transcription", ["first line", "second line"]),
        ]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_round_trip(self):
        checked = 0
        for family, output in self.tasks:
            for fmt in FORMATS:
                for coordinates in ("", "integer", "tokens"):
                    for seed in range(4):
                        answer, spec = spec_for(output, family, fmt, coordinates, seed)
                        expected = format_coordinates(output, family, coordinates)
                        parsed = parse_answer(answer, spec)
                        if isinstance(expected, str) and spec["format"] == "normal":
                            expected = expected.strip()
                        self.assertEqual(parsed, expected, (family, fmt, coordinates, answer))
                        checked += 1
        self.assertGreater(checked, 1000)

    def test_rl_families_score_one_on_the_reference(self):
        for family, output in self.tasks:
            if family not in RL_FAMILIES:
                continue
            for fmt in FORMATS:
                answer, spec = spec_for(output, family, fmt, "integer")
                result = reward({"family": family, "output": output}, spec, answer)
                self.assertTrue(result.valid, (family, fmt, result))
                self.assertAlmostEqual(result.total, 1.0, msg=(family, fmt, answer, result))


class RewardTests(unittest.TestCase):
    BOXES = [[100, 100, 300, 300], [500, 500, 700, 800], [50, 600, 200, 900]]

    def score(self, family, output, response, fmt="normal", **kw):
        _, spec = spec_for(output, family, fmt, "integer")
        return reward({"family": family, "output": output}, spec, response, **kw)

    def test_detection_boundaries(self):
        gold = self.BOXES
        self.assertEqual(self.score("detection", gold, json.dumps(gold)).total, 1.0)
        empty = self.score("detection", gold, "[]")
        self.assertTrue(empty.valid)
        self.assertEqual(empty.total, 0.0)
        self.assertEqual(self.score("detection", [], "[]").total, 1.0)
        duplicated = self.score("detection", gold, json.dumps(gold + [gold[0]])).total
        self.assertLess(duplicated, 1.0)
        previous = 1.0
        for shift in (2, 6, 12, 25, 60):
            moved = [[b[0] + shift, b[1], b[2] + shift, b[3]] for b in gold]
            value = self.score("detection", gold, json.dumps(moved)).total
            self.assertLessEqual(value, previous + 1e-9)
            previous = value
        self.assertLess(previous, 0.5)

    def test_format_errors_score_zero(self):
        gold = self.BOXES
        for response in ('```json\n' + json.dumps(gold) + '\n```', 'Here are the boxes: ' + json.dumps(gold),
                         json.dumps(gold)[:-3], ''):
            result = self.score("detection", gold, response)
            self.assertFalse(result.valid, response)
            self.assertEqual(result.total, 0.0)
        _, spec = spec_for(gold, "detection", "dictionary", "integer")
        wrong_key = json.dumps({"wrong": gold})
        self.assertEqual(reward({"family": "detection", "output": gold}, spec, wrong_key).total, 0.0)

    def test_counts(self):
        self.assertEqual(self.score("counting", 10, "10").total, 1.0)
        self.assertGreater(self.score("counting", 10, "11").total, self.score("counting", 10, "13").total)
        self.assertEqual(self.score("counting", 10, "ten").total, 0.0)
        self.assertAlmostEqual(self.score("sequence_page_counts", [2, 4], "[2, 4]").total, 1.0)

    def test_grounded_count_and_pairs(self):
        gold = {"boxes": self.BOXES, "count": 3}
        self.assertAlmostEqual(self.score("counting_grounded", gold, json.dumps(gold)).total, 1.0)
        wrong_count = self.score("counting_grounded", gold, json.dumps({"boxes": self.BOXES, "count": 2})).total
        self.assertLess(wrong_count, 1.0)
        self.assertEqual(self.score("speaker_pairs", [[0, 1], [2, 0]], "[[0, 1], [2, 0]]").total, 1.0)
        self.assertAlmostEqual(self.score("speaker_pairs", [[0, 1], [2, 0]], "[[0, 1]]").total, 2 / 3)
        self.assertEqual(self.score("identity_pairs", [[0, 1]], "[[1, 0]]").total, 1.0)

    def test_graph(self):
        gold = {"texts": [{"id": 1, "bbox": self.BOXES[0]}, {"id": 2, "bbox": self.BOXES[2]}],
                "characters": [{"id": 1, "bbox": self.BOXES[1]}], "speaker_links": [[1, 1], [2, 1]]}
        self.assertAlmostEqual(self.score("graph_speaker", gold, json.dumps(gold)).total, 1.0)
        # same graph, nodes numbered differently: links follow the boxes, still perfect
        renumbered = {"texts": [{"id": 7, "bbox": self.BOXES[2]}, {"id": 3, "bbox": self.BOXES[0]}],
                      "characters": [{"id": 5, "bbox": self.BOXES[1]}], "speaker_links": [[3, 5], [7, 5]]}
        self.assertAlmostEqual(self.score("graph_speaker", gold, json.dumps(renumbered)).total, 1.0)
        no_links = dict(gold, speaker_links=[])
        self.assertAlmostEqual(self.score("graph_speaker", gold, json.dumps(no_links)).total, 0.4)

    def test_text_and_order(self):
        self.assertEqual(self.score("transcription", "Hello world", "Hello world").total, 1.0)
        self.assertGreater(self.score("transcription", "Hello world", "Hello wrld").total, 0.8)
        self.assertEqual(self.score("reading_order", [0, 1, 2, 3], "[0, 1, 2, 3]").total, 1.0)
        self.assertAlmostEqual(self.score("reading_order", [0, 1, 2], "[1, 0, 2]").total, 0.5 * (1 / 3))
        self.assertEqual(self.score("reading_order", [0, 1, 2], "[2, 1, 0]").total, 0.0)

    def test_coordinate_tokens_are_read(self):
        gold = [[100, 100, 300, 300]]
        _, spec = spec_for(gold, "detection", "normal", "tokens")
        self.assertEqual(reward({"family": "detection", "output": gold}, spec, "[[<c100>, <c100>, <c300>, <c300>]]").total, 1.0)

    def test_not_rl_family(self):
        with self.assertRaises(NotRLFamily):
            self.score("captioning", "A page.", "A page.")

    def test_speed(self):
        gold = [[i * 30, i * 20, i * 30 + 25, i * 20 + 40] for i in range(30)]
        response = json.dumps([[b[0] + 1, b[1], b[2] + 1, b[3]] for b in gold])
        _, spec = spec_for(gold, "detection", "normal", "integer")
        start = time.perf_counter()
        for _ in range(20):
            reward({"family": "detection", "output": gold}, spec, response)
        per = (time.perf_counter() - start) / 20 * 1000
        self.assertLess(per, 50, f"{per:.1f} ms per 30-box detection reward")



class EndToEndRewardTests(unittest.TestCase):
    """e04 box-pair / box-group answers (rl/rewards.py box_pairs_reward, groups_f1)."""
    GOLD = [{"text_box": [0, 0, 100, 100], "speaker_box": [500, 0, 700, 300]},
            {"text_box": [200, 0, 300, 100], "speaker_box": [500, 0, 700, 300]},
            {"text_box": [0, 500, 100, 600], "speaker_box": [100, 600, 300, 900]}]

    def score(self, pred):
        from rl.rewards import box_pairs_reward
        return box_pairs_reward(pred, self.GOLD)

    def test_perfect_and_slightly_shifted(self):
        self.assertAlmostEqual(self.score(self.GOLD)[0], 1.0)
        shifted = [{k: [v[0] + 3, v[1] + 3, v[2] + 3, v[3] + 3] for k, v in g.items()} for g in self.GOLD]
        self.assertAlmostEqual(self.score(shifted)[0], 1.0)   # IoU >= 0.5 matches

    def test_wrong_speaker_missing_pair_and_extra(self):
        wrong = [dict(self.GOLD[0]), dict(self.GOLD[1]), {**self.GOLD[2], "speaker_box": [500, 0, 700, 300]}]
        value, parts = self.score(wrong)
        self.assertAlmostEqual(parts["pair_f1"], 2 / 3)
        value, parts = self.score(self.GOLD[:1])
        self.assertAlmostEqual(parts["pair_f1"], 0.5)                     # 1 tp, 2 fn
        extra = self.GOLD + [{"text_box": [800, 800, 900, 900], "speaker_box": [500, 0, 700, 300]}]
        self.assertLess(self.score(extra)[1]["pair_f1"], 1.0)             # unmatched pair = false positive
        self.assertEqual(self.score([])[0], 0.0)

    def test_detection_style_answer_is_invalid(self):
        """The e01-e03 failure ({"text_box"} only) must score 0, not partial credit."""
        from rl.rewards import box_pairs_reward
        with self.assertRaises(ValueError):
            box_pairs_reward([{"text_box": g["text_box"]} for g in self.GOLD], self.GOLD)

    def test_end_to_end_through_reward(self):
        """Rendered reference answers score 1 in every format; groups use the group scorer."""
        import random as _random
        from data.comic_formats import FORMATS, render_answer_with_spec
        from rl.rewards import reward
        groups = [[[0, 0, 100, 100], [400, 0, 500, 100]], [[200, 0, 300, 100]]]
        for family, output in (("e2e_speaker_pairs", self.GOLD), ("e2e_character_groups", groups)):
            for fmt in FORMATS:
                for seed in range(4):
                    _, answer, _, spec = render_answer_with_spec(output, fmt, _random.Random(seed), family, "integer")
                    r = reward({"family": family, "output": output}, spec, answer)
                    self.assertTrue(r.valid and abs(r.total - 1) < 1e-9, (family, fmt, answer, r))
        bad = '[{"bbox": [0, 0, 100, 100]}]'   # detection-style answer to the groups task
        _, _, _, spec = render_answer_with_spec(groups, "normal", _random.Random(0), "e2e_character_groups", "integer")
        self.assertEqual(reward({"family": "e2e_character_groups", "output": groups}, spec, bad).total, 0.0)

if __name__ == "__main__":
    unittest.main()
