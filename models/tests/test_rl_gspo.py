"""RB (GSPO) tests (post_training/RB_GSPO.md "Tests"). CPU, synthetic; no model download.

    python -m pytest -q models/tests/test_rl_gspo.py
"""
from collections import defaultdict
import types
import unittest

import torch

from rl.gspo import length_bucket, sequence_terms, token_weights


def gspo_loss(logp, old, adv, seq_id, n, eps_low=3e-4, eps_high=4e-4):
    """GSPO written out directly with autograd through s_i (the reference)."""
    keep = seq_id >= 0
    total = torch.zeros(n).index_add(0, seq_id[keep], (logp - old)[keep])
    length = torch.zeros(n).index_add(0, seq_id[keep], torch.ones(int(keep.sum())))
    a = torch.zeros(n).index_add(0, seq_id[keep], adv[keep]) / length
    s = torch.exp(total / length)
    return -torch.minimum(s * a, s.clamp(1 - eps_low, 1 + eps_high) * a).sum() / n


def surrogate_grad(logits, old, adv, seq_id, n, **eps):
    """Gradient of sum_t w_t log pi_t with the fixed weights of token_weights (what gspo_backward does)."""
    logp = torch.log_softmax(logits, -1)
    terms = sequence_terms(logp.detach(), old, adv, seq_id, n, **eps)
    w = token_weights(terms, seq_id, torch.tensor(float(n)))
    (g,) = torch.autograd.grad((w * logp).sum(), logits)
    return g, terms


class SequenceRatioTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.seq_id = torch.tensor([-1, 0, 0, 0, -1, 1, 1, -1, 2, 2, 2, 2])
        adv_seq = torch.tensor([1.0, -0.5, 2.0])
        self.adv = torch.where(self.seq_id >= 0, adv_seq[self.seq_id.clamp(min=0)], torch.zeros(()))

    def test_identical_policy_is_sequence_policy_gradient(self):
        """s_i = 1 and the gradient is -(1/N) sum_i A_i (1/|y_i|) sum_t grad log pi_t."""
        logits = torch.randn(12, requires_grad=True)
        logp = torch.log_softmax(logits, -1)
        g, terms = surrogate_grad(logits, logp.detach(), self.adv, self.seq_id, 3)
        self.assertTrue(torch.allclose(terms["ratio"], torch.ones(3)))
        self.assertFalse(terms["clip_low"].any() or terms["clip_high"].any())
        length = torch.tensor([3.0, 2.0, 4.0])
        keep = self.seq_id >= 0
        coef = torch.zeros(12)
        coef[keep] = self.adv[keep] / length[self.seq_id[keep]]
        (expected,) = torch.autograd.grad(-(coef * torch.log_softmax(logits, -1)).sum() / 3, logits)
        self.assertTrue(torch.allclose(g, expected, atol=1e-6))

    def test_fixed_weights_equal_autograd_through_ratio(self):
        """Away from s = 1, also when some responses are clipped."""
        for scale in (1e-4, 1e-3, 0.05):
            logits = torch.randn(12, requires_grad=True)
            old = (torch.log_softmax(logits, -1) - scale * (1 + 0.5 * torch.randn(12))).detach()   # s > 1
            g, terms = surrogate_grad(logits, old, self.adv, self.seq_id, 3)
            (expected,) = torch.autograd.grad(gspo_loss(torch.log_softmax(logits, -1), old, self.adv,
                                                        self.seq_id, 3), logits)
            self.assertTrue(torch.allclose(g, expected, atol=1e-6), scale)
            if scale == 0.05:
                self.assertTrue((terms["clip_low"] | terms["clip_high"]).any())

    def test_length_normalization(self):
        """Same per-token change: a 3-token and a 30-token response get the same s_i."""
        seq_id = torch.tensor([0] * 3 + [1] * 30)
        delta = 0.01
        old = torch.zeros(33)
        terms = sequence_terms(old + delta, old, torch.ones(33), seq_id, 2, eps_low=1.0, eps_high=1.0)
        self.assertAlmostEqual(terms["ratio"][0].item(), terms["ratio"][1].item(), places=6)
        self.assertAlmostEqual(terms["log_ratio"][0].item(), delta, places=6)

    def test_clipping_bounds(self):
        """A > 0 clips only above 1 + eps_high; A < 0 only below 1 - eps_low; the clipped
        response gets zero gradient."""
        eps_low, eps_high = 3e-4, 4e-4
        log_s = torch.tensor([-1e-3, -2e-4, 3e-4, 1e-3]).log1p()   # s = 0.999, 0.9998, 1.0003, 1.001
        seq_id = torch.arange(4)
        for sign in (1.0, -1.0):
            terms = sequence_terms(log_s, torch.zeros(4), torch.full((4,), sign), seq_id, 4, eps_low, eps_high)
            w = token_weights(terms, seq_id, torch.tensor(4.0))
            if sign > 0:
                self.assertEqual(terms["clip_high"].tolist(), [False, False, False, True])
                self.assertFalse(terms["clip_low"].any())
                self.assertEqual(w[3].item(), 0.0)
                self.assertTrue((w[:3] != 0).all())
            else:
                self.assertEqual(terms["clip_low"].tolist(), [True, False, False, False])
                self.assertFalse(terms["clip_high"].any())
                self.assertEqual(w[0].item(), 0.0)
                self.assertTrue((w[1:] != 0).all())

    def test_length_buckets(self):
        self.assertEqual([length_bucket(n) for n in (1, 199, 200, 799, 800, 5000)],
                         ["lt200", "lt200", "200_800", "200_800", "gt800", "gt800"])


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


def sample(prompt_len, response, advantage):
    from rl.policy import rl_sample
    s = rl_sample(list(range(100, 100 + prompt_len)), response, None, None, advantage=advantage,
                  image_token_id=10, video_token_id=-1, spatial_merge_size=2)
    s["family"], s["reward"] = "counting", 0.0
    return s


class BackwardTests(unittest.TestCase):
    def test_gspo_backward_matches_direct(self):
        """gspo_backward (chunked, two passes) equals autograd through s_i on the full graph."""
        from rl.policy import gspo_backward, pack, token_logprobs
        model = Tiny()
        batch = pack([sample(5, [3, 4, 5], 1.0), sample(4, [6, 7], -0.5), sample(3, [8, 9, 11, 12], 0.7)],
                     row_length=32, rows=1, pad_id=0)[0]
        self.assertEqual(sorted(set(batch["seq_id"].tolist())), [-1, 0, 1, 2])
        old, _ = token_logprobs(model, batch, special_tokens={}, chunks=3)
        batch["old_logp"] = old + 2e-4 * torch.randn(old.shape) * (batch["labels"] != -100)
        loss, sums = gspo_backward(model, batch, denom=torch.tensor(3.0), eps_low=3e-4, eps_high=4e-4,
                                   special_tokens={}, chunks=3)
        got = model.embed.weight.grad.clone()
        self.assertEqual(sums["seqs"], 3.0)
        model.zero_grad()
        logp = torch.log_softmax(model.lm_head(model(batch["input"])).float(), -1)
        keep = batch["labels"] != -100
        lp = torch.zeros(keep.shape)
        lp[keep] = logp[keep].gather(-1, batch["labels"][keep].unsqueeze(-1)).squeeze(-1)
        expected = gspo_loss(lp, batch["old_logp"], batch["advantage"].float(), batch["seq_id"], 3)
        expected.backward()
        self.assertTrue(torch.allclose(got, model.embed.weight.grad, atol=1e-6))
        self.assertAlmostEqual(loss.item(), expected.item(), places=6)


class MiniBatchReuseTests(unittest.TestCase):
    def test_stored_logprobs_reused_across_minibatches(self):
        """Old log-probs are computed once, before the first update: the second mini-batch uses
        the rollout policy's log-probs, not the updated policy's (so its ratio moves off 1)."""
        import rl.policy as policy
        from rl.trainer import RLTrainer
        from rl.generation import Rollout

        model = Tiny()
        optimizer = torch.optim.SGD(model.parameters(), lr=50.0)
        trainer = object.__new__(RLTrainer)
        trainer.model, trainer.device, trainer.parallel_dims = model, torch.device("cpu"), None
        trainer.rl = types.SimpleNamespace(objective="gspo", mini_batches=2, eps_low=3e-4, eps_high=4e-4,
                                           loss_chunks=4)
        trainer.training_args = types.SimpleNamespace(max_grad_norm=1e9)
        trainer.image_token_id, trainer.global_step = 10, 0
        trainer.rl_state = {"step": 0}
        trainer.generator = types.SimpleNamespace(sync=lambda m: None, offload=lambda: None)
        groups = [({"family": "counting", "id": g}, [Rollout([20 + g, 30 + k], "x", False) for k in range(2)],
                   [1.0, 0.0]) for g in range(4)]
        trainer.rollouts = lambda stats: groups
        cuda = {k: getattr(torch.cuda, k) for k in ("reset_peak_memory_stats", "max_memory_allocated", "empty_cache")}
        trainer._samples = lambda part: [sample(3, r.response_ids, a) for _, rs, _ in part
                                         for r, a in zip(rs, (1.0, -1.0))]
        trainer._micro_batches = lambda samples: policy.pack(samples, 64, 1, 0) if samples else []
        trainer._to_device = lambda b: b
        trainer._update_format_share = lambda: None
        logged = {}
        trainer._log_rl = lambda stats, gn, lr: logged.update(stats)

        calls = []
        original = policy.token_logprobs

        def counting(*args, **kwargs):
            calls.append(torch.is_grad_enabled())
            return original(*args, **kwargs)

        scheduler = types.SimpleNamespace(step=lambda: None)
        optimizer.param_groups[0]["lr"] = 50.0
        import train.utils
        clip = train.utils.clip_grad_norm_mixed
        train.utils.clip_grad_norm_mixed = lambda params, max_norm: torch.tensor(0.0)
        policy.token_logprobs = counting
        reduce = torch.distributed.all_reduce
        torch.distributed.all_reduce = lambda t, op=None: t
        for k in cuda:
            setattr(torch.cuda, k, lambda *a, **kw: 0)
        try:
            trainer.rl_step(optimizer, scheduler)
        finally:
            policy.token_logprobs, train.utils.clip_grad_norm_mixed = original, clip
            torch.distributed.all_reduce = reduce
            for k, f in cuda.items():
                setattr(torch.cuda, k, f)
        # 2 old-log-prob passes (one per mini-batch, before any update) + 2 GSPO first passes
        self.assertEqual(len(calls), 4)
        self.assertEqual(trainer.global_step, 2)
        self.assertEqual(logged["policy/lag0/seqs"], 4.0)
        self.assertEqual(logged["policy/lag1/seqs"], 4.0)
        self.assertAlmostEqual(logged["policy/lag0/seq_log_ratio_sum"], 0.0, places=6)   # on-policy
        self.assertGreater(abs(logged["policy/lag1/seq_log_ratio_sum"]), 1e-4)            # moved policy
        self.assertEqual(logged["length_n/lt200"], 8.0)


if __name__ == "__main__":
    unittest.main()
