"""Adaptive family weights: bounded updates, reference handling, worker reader."""
import json
from pathlib import Path
import tempfile
import time
import unittest

from data.comic_adaptive import AdaptiveWeights, empty_history, save_history, update


def metrics(**losses):
    return {f"val/family/{k}/loss": v for k, v in losses.items()} | {"val/loss": 1.0}


class AdaptiveTest(unittest.TestCase):
    def test_first_call_is_reference_then_slow_learners_gain(self):
        history = empty_history()
        self.assertEqual(update(history, metrics(detection=1.0, counting=1.0, ocr=1.0), 25), {})
        self.assertEqual(len(history["versions"]), 1)
        # detection barely improved, counting improved a lot
        m = update(history, metrics(detection=0.9, counting=0.3, ocr=0.6), 100)
        self.assertGreater(m["detection"], 1.0)
        self.assertLess(m["counting"], 1.0)
        self.assertLessEqual(m["detection"], 1.1 + 1e-9)       # at most +10% per update
        self.assertGreaterEqual(m["counting"], 0.9 - 1e-9)
        self.assertEqual(history["versions"][-1]["version"], 1)

    def test_bounded_total_and_excluded(self):
        history = empty_history()
        update(history, metrics(detection=1.0, counting=1.0, panel_masked_caption=1.0), 25)
        for step in range(100, 3000, 100):
            m = update(history, metrics(detection=1.0, counting=0.1, panel_masked_caption=2.0), step)
        self.assertAlmostEqual(m["detection"], 1.5)
        self.assertAlmostEqual(m["counting"], 1 / 1.5)
        self.assertNotIn("panel_masked_caption", m)
        m = update(history, metrics(detection=1.0, counting=0.1), 3000)
        self.assertNotIn("counting", update(empty_history() | {"reference": {"x": 1.0}},
                                            metrics(counting=0.5), 1, exclude=["counting"]))

    def test_reader_sees_new_versions(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "w.json")
            history = empty_history()
            save_history(path, history)
            reader = AdaptiveWeights(path, interval=0.0)
            self.assertEqual(reader.latest(), 0)
            update(history, metrics(a=1.0, b=1.0), 25)
            update(history, metrics(a=0.9, b=0.2), 100)
            time.sleep(0.01)
            save_history(path, history)
            self.assertEqual(reader.latest(), 1)
            self.assertGreater(reader.get(1)["a"], 1.0)
            self.assertEqual(reader.get(0), {})
            with self.assertRaises(ValueError):
                reader.get(7)

    def test_selector_multipliers(self):
        from data.comic_tasks import TaskSelector
        selector = TaskSelector.__new__(TaskSelector)
        selector.base_weights = {"panel_masked_caption": .2, "detection": 1.5}
        selector.set_multipliers({"detection": 1.1, "ocr": 0.9})
        self.assertEqual(selector.weights, {"panel_masked_caption": .2, "detection": 1.5 * 1.1, "ocr": 0.9})
        selector.set_multipliers({})
        self.assertEqual(selector.weights, {"panel_masked_caption": .2, "detection": 1.5})


if __name__ == "__main__":
    unittest.main()
