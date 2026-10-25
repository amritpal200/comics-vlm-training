"""Validation cadence: dense early steps, then the regular interval."""
import unittest
from types import SimpleNamespace

from train.validation import validation_due


def due_steps(until_step, **kwargs):
    data = SimpleNamespace(**{"val_every": 100, "val_early_every": 0, "val_early_until": 0, **kwargs})
    return [step for step in range(1, until_step + 1) if validation_due(step, data)]


class ValidationScheduleTest(unittest.TestCase):
    def test_early_then_regular(self):
        self.assertEqual(due_steps(400, val_early_every=25, val_early_until=100),
                         [25, 50, 75, 100, 200, 300, 400])

    def test_regular_only(self):
        self.assertEqual(due_steps(400), [100, 200, 300, 400])

    def test_disabled(self):
        self.assertEqual(due_steps(400, val_every=0, val_early_every=25, val_early_until=100), [])

    def test_early_window_not_aligned_to_regular_interval(self):
        self.assertEqual(due_steps(300, val_early_every=30, val_early_until=100),
                         [30, 60, 90, 100, 200, 300])


if __name__ == "__main__":
    unittest.main()
