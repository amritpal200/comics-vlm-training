"""LR decay driven by data progress for a finite pass of unknown step count."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from data.comic_stream import split_page_count
from train.utils import get_scheduler, progress_decay_factor


class ProgressDecayTest(unittest.TestCase):
    def test_factor_holds_then_cosine_to_floor(self):
        self.assertEqual(progress_decay_factor(0.0, .15, .1), 1.0)
        self.assertEqual(progress_decay_factor(0.85, .15, .1), 1.0)
        self.assertAlmostEqual(progress_decay_factor(0.925, .15, .1), 0.55)  # halfway
        self.assertAlmostEqual(progress_decay_factor(1.0, .15, .1), 0.1)
        self.assertAlmostEqual(progress_decay_factor(1.2, .15, .1), 0.1)  # never below the floor

    def test_scheduler_warms_up_by_steps_and_decays_by_progress(self):
        param = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.SGD([param], lr=1e-5)
        args = SimpleNamespace(scheduler_type="wsd", total_steps=1000, warmup_steps=10,
                               wsd_decay_steps=0, wsd_decay_ratio=0.0, progress_decay_ratio=.15,
                               min_lr_ratio=.1)
        progress = {"value": 0.0}
        scheduler = get_scheduler(optimizer, args, progress_fn=lambda: progress["value"])
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.0)
        lrs = []
        for step in range(1, 40):
            progress["value"] = step / 40
            optimizer.step()
            scheduler.step()
            lrs.append(optimizer.param_groups[0]["lr"])
        self.assertAlmostEqual(lrs[4], 5e-6)            # warmup step 5 of 10
        self.assertAlmostEqual(lrs[20], 1e-5)           # holding (progress 0.525)
        self.assertLess(lrs[-1], 2e-6)                  # progress 0.975: nearly at the floor
        self.assertTrue(all(a >= b for a, b in zip(lrs[10:], lrs[11:])))  # never increases after warmup
        with self.assertRaises(ValueError):
            get_scheduler(optimizer, args)              # needs a progress source

    def test_split_page_count_from_energon_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            meta = Path(root, ".nv-meta")
            meta.mkdir()
            meta.joinpath(".info.json").write_text(json.dumps({"shard_counts": {"a.tar": 3, "b.tar": 5, "v.tar": 2}}))
            meta.joinpath("split.yaml").write_text("split_parts:\n  train: [a.tar, b.tar]\n  val: [v.tar]\n")
            self.assertEqual(split_page_count(root, "train"), 8)
            self.assertEqual(split_page_count(root, "val"), 2)


if __name__ == "__main__":
    unittest.main()
