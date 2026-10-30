"""RA (DAPO) and shared RL infrastructure tests (post_training/RA_DAPO.md "Tests"). CPU,
synthetic; no model download.

    python -m pytest -q models/tests/test_rl_dapo.py
"""
from collections import defaultdict
import json
from pathlib import Path
import random
import tempfile
import types
import unittest

import torch

from rl.dapo import group_advantages, keep_groups, token_policy_loss


class ObjectiveTests(unittest.TestCase):
    def test_asymmetric_clipping_bounds(self):
        eps_low, eps_high = 0.2, 0.28
        old = torch.zeros(4)
        # ratios 0.5, 0.9, 1.2, 1.5 for positive and for negative advantages
        ratios = torch.tensor([0.5, 0.9, 1.2, 1.5])
        for sign in (1.0, -1.0):
            logp = ratios.log().clone().requires_grad_(True)
            adv = torch.full((4,), sign)
            loss, stats = token_policy_loss(logp, old, adv, torch.ones(4), eps_low, eps_high)
            loss.backward()
            grad = logp.grad
            if sign > 0:   # A > 0: only the upper bound 1 + eps_high clips (ratio 1.5)
                self.assertEqual(grad[3].item(), 0.0)
                self.assertTrue(all(g != 0 for g in grad[:3].tolist()))
                self.assertEqual(stats["clip_high"].item(), 1.0)
                self.assertEqual(stats["clip_low"].item(), 0.0)
            else:          # A < 0: only the lower bound 1 - eps_low clips (ratio 0.5)
                self.assertEqual(grad[0].item(), 0.0)
                self.assertTrue(all(g != 0 for g in grad[1:].tolist()))
                self.assertEqual(stats["clip_low"].item(), 1.0)
                self.assertEqual(stats["clip_high"].item(), 0.0)
        # 1.25 is inside the clip-higher bound but outside a symmetric 0.2 bound
        logp = torch.tensor([1.25]).log().requires_grad_(True)
        loss, _ = token_policy_loss(logp, torch.zeros(1), torch.ones(1), torch.ones(1), eps_low, eps_high)
        loss.backward()
        self.assertNotEqual(logp.grad.item(), 0.0)

    def test_token_level_aggregation(self):
        """Same advantage: a 30-token and a 3-token response contribute 30:3."""
        long_logp = torch.zeros(30, requires_grad=True)
        short_logp = torch.zeros(3, requires_grad=True)
        adv = 1.0
        loss_long, _ = token_policy_loss(long_logp, torch.zeros(30), torch.full((30,), adv), torch.ones(30))
        loss_short, _ = token_policy_loss(short_logp, torch.zeros(3), torch.full((3,), adv), torch.ones(3))
        total = (loss_long + loss_short) / 33  # global token count
        total.backward()
        self.assertAlmostEqual(-long_logp.grad.sum().item() / -short_logp.grad.sum().item(), 10.0, places=5)

    def test_identical_policy_is_plain_policy_gradient(self):
        torch.manual_seed(0)
        logits = torch.randn(7, requires_grad=True)
        adv = torch.randn(7)
        logp = torch.log_softmax(logits, 0)
        loss, stats = token_policy_loss(logp, logp.detach(), adv, torch.ones(7))
        self.assertAlmostEqual(stats["ratio_sum"].item() / 7, 1.0, places=6)
        (g1,) = torch.autograd.grad(loss, logits)
        logp2 = torch.log_softmax(logits, 0)
        (g2,) = torch.autograd.grad(-(adv * logp2).sum(), logits)
        self.assertTrue(torch.allclose(g1, g2, atol=1e-6))

    def test_masked_tokens_have_no_effect(self):
        logp = torch.zeros(5, requires_grad=True)
        mask = torch.tensor([0., 1., 1., 0., 0.])
        loss, stats = token_policy_loss(logp, torch.zeros(5), torch.ones(5), mask)
        loss.backward()
        self.assertEqual(logp.grad[[0, 3, 4]].abs().sum().item(), 0.0)
        self.assertEqual(stats["tokens"].item(), 2.0)

    def test_advantages_and_dynamic_sampling(self):
        adv, std = group_advantages([[1., 0., 1., 0.], [0.5, 0.5, 0.5, 0.51]])
        self.assertTrue(torch.allclose(adv[0], torch.tensor([1., -1., 1., -1.]), atol=1e-4))
        self.assertEqual(keep_groups(std, 0.02).tolist(), [True, False])  # near-identical rewards dropped


class SequenceTests(unittest.TestCase):
    def sample(self, prompt_len, response, advantage=1.0):
        from rl.policy import rl_sample
        return rl_sample(list(range(100, 100 + prompt_len)), response, None, None, advantage=advantage,
                         image_token_id=10, video_token_id=-1, spatial_merge_size=2)

    def test_labels_mask_prompt_and_padding(self):
        from rl.policy import pack
        s = self.sample(6, [7, 8, 9])
        labelled = (s["labels"] != -100).nonzero().flatten().tolist()
        self.assertEqual(labelled, [5, 6, 7])                  # positions predicting the response
        self.assertEqual(s["labels"][5:8].tolist(), [7, 8, 9])
        self.assertEqual((s["advantage"] != 0).nonzero().flatten().tolist(), [5, 6, 7])
        batches = pack([s, self.sample(4, [5, 6]), self.sample(9, [1])], row_length=16, rows=2, pad_id=0)
        total = sum(int((b["labels"] != -100).sum()) for b in batches)
        self.assertEqual(total, 6)
        for b in batches:
            for doc in b["documents"]:
                span = b["labels"][doc["start"]:doc["start"] + doc["length"]]
                self.assertGreater(int((span != -100).sum()), 0)
            self.assertEqual(b["input"].numel(), 32)

    def test_chunked_backward_matches_direct(self):
        """dapo_backward on a tiny model equals the loss written out directly."""
        from rl.policy import dapo_backward, pack, token_logprobs

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                torch.manual_seed(0)
                self.embed = torch.nn.Embedding(200, 8)
                self.lm_head = torch.nn.Linear(8, 200, bias=False)
                self._skip_lm_head = False

            def preprocess_inputs(self, batch, parallel_dims=None):
                return batch["input"], batch["labels"], {}

            def forward(self, inputs, special_tokens=None):
                return torch.tanh(self.embed(inputs))

        model = Tiny()
        batches = pack([self.sample(5, [3, 4, 5], 1.0), self.sample(4, [6, 7], -0.5)], row_length=16, rows=1, pad_id=0)
        batch = batches[0]
        old, _ = token_logprobs(model, batch, special_tokens={}, chunks=3)
        batch["old_logp"] = old + 0.1 * (batch["labels"] != -100)   # old policy slightly different
        dapo_backward(model, batch, denom=torch.tensor(5.0), eps_low=0.2, eps_high=0.28, special_tokens={}, chunks=3)
        got = model.embed.weight.grad.clone()
        model.zero_grad()
        hidden = model(batch["input"])
        logp = torch.log_softmax(model.lm_head(hidden).float(), -1)
        keep = batch["labels"] != -100
        lp = logp[keep].gather(-1, batch["labels"][keep].unsqueeze(-1)).squeeze(-1)
        loss, _ = token_policy_loss(lp, batch["old_logp"][keep], batch["advantage"][keep], torch.ones_like(lp))
        (loss / 5.0).backward()
        self.assertTrue(torch.allclose(got, model.embed.weight.grad, atol=1e-6))


class RefillTests(unittest.TestCase):
    def test_refill_keeps_batch_size(self):
        from rl.generation import Rollout
        from rl.trainer import RLTrainer
        trainer = object.__new__(RLTrainer)
        trainer.rl = types.SimpleNamespace(prompts_per_rank=4, refill_rounds=5, group_size=4, max_new_tokens=8,
                                           generation_rows=16, temperature=1.0, top_p=1.0, seed=0,
                                           min_group_std=0.02, iou_schedule=False, steps=10,
                                           length_cap_ratio=3.0, min_length_cap=64)
        trainer.rl_state = {"step": 0, "rl_valid": [0, 0], "discard_rate": 0.3}
        trainer.data_rank = 0
        counter = iter(range(10 ** 6))
        trainer._next_prompts = lambda k, families=None: [{"id": next(counter), "family": "counting", "pool": "sft"}
                                                          for _ in range(k)]

        class Gen:
            def generate(self, prompts, **kw):
                # every other prompt is solved by all rollouts (zero variance -> discarded)
                return [[Rollout([1], "x", False)] * 4 for _ in prompts]
        trainer.generator = Gen()
        trainer._score = lambda prompt, rollouts, stats: ([1., 1., 1., 1.] if prompt["id"] % 2 else [1., 0., 1., 0.])
        stats = defaultdict(float)
        groups = trainer.rollouts(stats)
        self.assertEqual(len(groups), 4)
        self.assertGreater(stats["discarded_groups"], 0)
        self.assertTrue(all(g[2] == [1., 0., 1., 0.] for g in groups))


class GenerationBucketTests(unittest.TestCase):
    def test_buckets_caps_and_oom_split(self):
        """Calls hold one length bucket; caps follow the reference length; OOM splits a call."""
        from rl.generation import RolloutGenerator
        gen = object.__new__(RolloutGenerator)
        gen._on_device = lambda: None
        calls = []

        def fake_chunk(chunk, prompts, caps, results, n, greedy, temperature, top_p):
            if len(chunk) > 3 and not calls:
                calls.append("oom")
                raise torch.OutOfMemoryError("fake")
            calls.append([caps[i] for i in chunk])
            for i in chunk:
                results[i] = [i] * n
        gen._generate_chunk = fake_chunk
        prompts = [{"cap": 4096, "expected_tokens": t} for t in (10, 500, 12, 600, 15, 20)]
        out = gen.generate(prompts, n=2, max_new_tokens=4096, seed=0, batch_rows=16, length_ratio=3.0, min_cap=64)
        self.assertEqual(out, [[i, i] for i in range(6)])
        self.assertEqual(calls[0], "oom")
        for call in calls[1:]:
            self.assertEqual(len({1 << (c - 1).bit_length() for c in call}), 1)   # one bucket per call
        caps = sorted(c for call in calls[1:] for c in call)
        self.assertEqual(caps, [64, 64, 64, 64, 1500, 1800])

    def test_cudnn_oom_splits_and_other_errors_raise(self):
        """A cuDNN kernel launch that fails for memory (CUDA error 2) splits the call like an OOM."""
        from rl.generation import RolloutGenerator
        gen = object.__new__(RolloutGenerator)
        gen._on_device = lambda: None
        calls = []

        def fake_chunk(chunk, prompts, caps, results, n, greedy, temperature, top_p):
            if len(chunk) > 1 and not calls:
                calls.append("oom")
                raise RuntimeError('cuDNN SDPA execution failed with error code ["CUDNN_BACKEND_API_FAILED"]: '
                                   'failed with message: err 2 != CUDA_SUCCESS')
            calls.append(len(chunk))
            for i in chunk:
                results[i] = [i] * n
        gen._generate_chunk = fake_chunk
        out = gen.generate([{"cap": 64}] * 4, n=1, max_new_tokens=64, seed=0, batch_rows=16)
        self.assertEqual(out, [[i] for i in range(4)])
        self.assertEqual(calls, ["oom", 2, 2])

        def broken(*args):
            raise RuntimeError("shape mismatch")
        gen._generate_chunk = broken
        with self.assertRaises(RuntimeError):
            gen.generate([{"cap": 64}] * 2, n=1, max_new_tokens=64, seed=0, batch_rows=16)


class ImageTests(unittest.TestCase):
    def test_slivers_are_letterboxed_like_training(self):
        """An RL prompt image above 200:1 (a thin crop) is padded, not passed on: the processor
        rejects it (rb_gspo job 48247914 crashed at batch 117 on 240:1)."""
        from PIL import Image
        from data.energon_dataloader import pad_to_aspect_ratio
        padded = pad_to_aspect_ratio(Image.new("RGB", (960, 4)))
        self.assertLessEqual(max(padded.size) / min(padded.size), 200)
        self.assertEqual(padded.size[0], 960)


class PromptSetTests(unittest.TestCase):
    """Builder + materialize on the synthetic TARs: reference answers score 1."""

    def test_build_and_materialize(self):
        from comic_maestro.instructions.compact import TaskCatalog
        from models.tests.test_comic_training import FakeTokenizer, fixture
        from rl.prompts import build_items, materialize
        from rl.rewards import reward
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, splits, catalog_path = fixture(root)
            catalog = TaskCatalog.load(catalog_path)
            items = list(build_items(root, catalog, FakeTokenizer(), shards=splits["train"], count=40, seed=0,
                                     sparse_page_panels=0))
            self.assertGreater(len(items), 5)
            for item in items:
                self.assertTrue(all(set(p) >= {"shard", "json", "image"} for p in item["pages"]))
                for pool in ("sft", "rl", "heldout"):
                    m = materialize(item, root, pool=pool)
                    if m is None:
                        continue
                    r = reward(m["task"], m["spec"], m["answer"])
                    self.assertTrue(r.valid and abs(r.total - 1) < 1e-9, (item["family"], pool, m["answer"], r))


if __name__ == "__main__":
    unittest.main()
