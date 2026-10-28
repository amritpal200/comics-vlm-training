"""RC (Perception-R1-style reward) tests (post_training/RC_PERCEPTION_R1.md "Tests"). CPU,
synthetic; no model download.

    python -m pytest -q models/tests/test_rl_perception.py
"""
from collections import defaultdict
from pathlib import Path
import random
import tomllib
import types
import unittest

from rl.perception import matched_iou, perception_family_reward
from rl.rewards import _family_reward

ROOT = Path(__file__).resolve().parents[2]


def shift(box, dx):
    return [box[0] + dx, box[1], box[2] + dx, box[3]]


GOLD = [[0, 0, 100, 100], [200, 0, 300, 100], [400, 0, 500, 100], [0, 200, 100, 300]]


class RewardRangeTests(unittest.TestCase):
    def test_rewards_stay_in_unit_interval(self):
        rng = random.Random(0)

        def boxes(k):
            out = []
            for _ in range(k):
                x, y = rng.randint(0, 900), rng.randint(0, 900)
                out.append([x, y, x + rng.randint(1, 100), y + rng.randint(1, 100)])
            return out

        for _ in range(300):
            pred, gold = boxes(rng.randint(0, 8)), boxes(rng.randint(0, 8))
            for family in ("detection", "identity_retrieval", "identity_retrieval_crop"):
                value, components = perception_family_reward(family, pred, gold)
                self.assertTrue(0.0 <= value <= 1.0 + 1e-9, (family, value))
                self.assertTrue(all(0.0 <= v <= 1.0 + 1e-9 for v in components.values()))
            value, _ = perception_family_reward("detection_multi", {"a": pred, "b": gold}, {"a": gold, "b": pred})
            self.assertTrue(0.0 <= value <= 1.0 + 1e-9)
            count = rng.randint(0, 10)
            value, _ = perception_family_reward("counting_grounded", {"boxes": pred, "count": count},
                                                {"boxes": gold, "count": len(gold)})
            self.assertTrue(0.0 <= value <= 1.0, value)

    def test_empty_target_and_answer(self):
        self.assertAlmostEqual(perception_family_reward("detection", [], [])[0], 1.0)
        self.assertEqual(matched_iou([], []), 1.0)
        self.assertEqual(matched_iou([], GOLD), 0.0)
        self.assertEqual(matched_iou(GOLD, []), 0.0)

    def test_perfect_detection_scores_one(self):
        value, components = perception_family_reward("detection", GOLD, GOLD)
        self.assertAlmostEqual(value, 1.0)
        for name in ("f1", "matched_iou", "count_accuracy"):
            self.assertAlmostEqual(components[name], 1.0)


class MatchedIoUTests(unittest.TestCase):
    def test_decreases_smoothly_with_shift(self):
        values = [matched_iou([shift(b, dx) for b in GOLD], GOLD) for dx in range(0, 60, 2)]
        self.assertTrue(all(a > b for a, b in zip(values, values[1:])))
        self.assertLess(max(a - b for a, b in zip(values, values[1:])), 0.05)   # no jump at IoU 0.5

    def test_removing_correct_boxes_never_increases(self):
        pred = [shift(b, 3) for b in GOLD]
        values = [matched_iou(pred[:k], GOLD) for k in range(len(pred), -1, -1)]
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])), values)
        # one tight box out of four does not score like four tight boxes
        self.assertLess(matched_iou(GOLD[:1], GOLD), 0.3)

    def test_duplicates_lower_it(self):
        self.assertLess(matched_iou(GOLD + [GOLD[0]] * 4, GOLD), matched_iou(GOLD, GOLD))


class GroundedCountingTests(unittest.TestCase):
    def test_consistent_but_wrong_scores_below_correct_with_small_box_error(self):
        gold = {"boxes": GOLD, "count": 4}
        correct = {"boxes": [shift(b, 4) for b in GOLD], "count": 4}
        consistent_wrong = {"boxes": GOLD[:2], "count": 2}
        right_count_inconsistent = {"boxes": GOLD[:2], "count": 4}
        good, _ = perception_family_reward("counting_grounded", correct, gold)
        wrong, parts = perception_family_reward("counting_grounded", consistent_wrong, gold)
        mixed, _ = perception_family_reward("counting_grounded", right_count_inconsistent, gold)
        self.assertGreater(good, wrong)
        self.assertEqual(parts["agreement"], 1.0)        # agreement alone does not make it correct
        self.assertLess(wrong, 0.6)
        self.assertGreater(good, 0.95)
        self.assertLess(mixed, good)                     # disagreement halves the count reward


class SharedFamiliesTests(unittest.TestCase):
    def test_other_families_keep_shared_reward(self):
        for family, pred, gold in (("counting", 5, 6), ("ocr", "hello", "hallo"),
                                   ("speaker_pairs", [[1, 2]], [[1, 2], [3, 4]])):
            self.assertEqual(perception_family_reward(family, pred, gold), _family_reward(family, pred, gold,
                                                                                         (1 / 3, 1 / 3, 1 / 3)))

    def test_graph_reward_components(self):
        gold = {"texts": [{"id": 1, "bbox": [0, 0, 10, 10]}, {"id": 2, "bbox": [50, 0, 60, 10]}],
                "characters": [{"id": 1, "bbox": [0, 20, 30, 60]}],
                "speaker_links": [[1, 1], [2, 1]]}
        value, parts = perception_family_reward("graph_speaker", gold, gold)
        self.assertAlmostEqual(value, 1.0)
        half = dict(gold, speaker_links=[[1, 1]])
        value, parts = perception_family_reward("graph_speaker", half, gold)
        self.assertAlmostEqual(value, 0.3 + 0.1 + 0.6 * parts["pair_f1"])
        self.assertLess(parts["pair_f1"], 1.0)


class ObjectiveTests(unittest.TestCase):
    def test_rc_differs_from_ra_only_in_reward(self):
        """Same objective code path (rl.objective = dapo, identical settings): RC's gradients equal
        RA's on the same batch and rewards. Only the reward and logging fields differ."""
        ra = tomllib.loads((ROOT / "configs/mn5/experiments/ra_dapo.toml").read_text())
        rc = tomllib.loads((ROOT / "configs/mn5/experiments/rc_perception.toml").read_text())
        self.assertEqual(rc["rl"].pop("reward"), "perception")
        self.assertEqual(rc["rl"], ra["rl"])
        self.assertEqual(rc["wandb"].pop("run_name"), "rc_perception")
        ra["wandb"].pop("run_name")
        for section in ("model", "training", "data", "wandb"):
            self.assertEqual(rc[section], ra[section], section)

    def test_trainer_scores_with_rc_and_logs_shared(self):
        from rl.generation import Rollout
        from rl.trainer import RLTrainer
        import rl.rewards as rewards
        import rl.perception as perception
        trainer = object.__new__(RLTrainer)
        trainer.rl = types.SimpleNamespace(reward="perception", iou_schedule=False, steps=10)
        trainer.rl_state = {"step": 0, "rl_valid": [0, 0]}
        calls = []
        shared_reward, rc_reward = rewards.reward, perception.perception_reward
        rewards.reward = lambda *a, **k: (calls.append("shared"), rewards.Reward(0.25, True, {}))[1]
        perception.perception_reward = lambda *a, **k: (calls.append("rc"), rewards.Reward(
            0.75, True, {"f1": 0.5, "matched_iou": 0.9, "count_accuracy": 1.0}))[1]
        try:
            stats = defaultdict(float)
            values = trainer._score({"family": "detection", "pool": "sft", "task": {}, "spec": {}},
                                    [Rollout([1], "x", False), Rollout([1], "x", True)], stats)
        finally:
            rewards.reward, perception.perception_reward = shared_reward, rc_reward
        self.assertEqual(values, [0.75, 0.0])                       # training reward: RC; truncated 0
        self.assertEqual(calls, ["shared", "rc"])
        self.assertEqual(stats["shared_reward_sum/detection"], 0.25)
        self.assertEqual(stats["component_sum/detection/matched_iou"], 0.9)
        self.assertEqual(stats["component_n/detection"], 1)


if __name__ == "__main__":
    unittest.main()
