"""Per-example loss normalization: packed weights and the weighted chunked loss."""
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

from data.energon_dataloader import PackedBatchEncoder
from train.finite_pass import padding_batch
from train.loss import chunked_loss, cross_entropy_sum


def sample(length, supervised):
    labels = torch.full((length,), -100)
    labels[length - supervised - 1:length - 1] = 7  # answer tokens, last token unsupervised
    return SimpleNamespace(input_ids=torch.arange(length), labels=labels, positions=torch.arange(length),
                           mrope_positions=torch.arange(length).unsqueeze(-1).expand(-1, 3),
                           length=length, pixel_values=None)


class PackedWeightsTest(unittest.TestCase):
    def pack(self, samples, row_length=32, rows=2):
        encoder = SimpleNamespace(row_length=row_length, rows=rows, tokenizer=SimpleNamespace(pad_token_id=0))
        return PackedBatchEncoder.pack_selected_samples(encoder, samples)

    def test_each_example_sums_to_one(self):
        # A 3-token answer and a 20-token answer, plus one prompt-only sample.
        batch = self.pack([sample(8, 3), sample(25, 20), sample(4, 0)])
        weights, labels = batch["loss_weights"], batch["labels"]
        self.assertEqual(weights.shape, labels.shape)
        self.assertEqual(batch["num_examples"], 2)
        self.assertAlmostEqual(float(weights.sum()), 2.0, places=5)
        self.assertTrue((weights[labels == -100] == 0).all())  # prompts and padding
        self.assertAlmostEqual(float(weights[:8].sum()), 1.0, places=5)  # short answer
        self.assertAlmostEqual(float(weights[32:57].sum()), 1.0, places=5)  # long answer, second row

    def test_padding_batch_has_no_weight(self):
        batch = padding_batch(self.pack([sample(8, 3)]))
        self.assertEqual(float(batch["loss_weights"].sum()), 0.)
        self.assertEqual(batch["num_examples"], 0)


class WeightedLossTest(unittest.TestCase):
    def test_weighted_sum_matches_per_example_mean(self):
        torch.manual_seed(0)
        logits = torch.randn(12, 9)
        labels = torch.randint(0, 9, (12,))
        labels[[0, 5]] = -100
        weights = torch.zeros(12)
        weights[1:3] = 1 / 2      # example A: 2 supervised tokens
        weights[3:12] = 1 / 8     # example B: 8 supervised tokens (position 5 is ignored)
        weights[5] = 0
        token = F.cross_entropy(logits, labels, reduction="none", ignore_index=-100)
        expected = token[1:3].mean() + token[3:12][labels[3:12] != -100].mean()
        self.assertTrue(torch.allclose(cross_entropy_sum(logits, labels, weights), expected))
        self.assertTrue(torch.allclose(cross_entropy_sum(logits, labels),
                                       F.cross_entropy(logits, labels, reduction="sum", ignore_index=-100)))

    def test_chunked_loss_value_and_gradient(self):
        torch.manual_seed(1)
        head = torch.nn.Linear(6, 11)
        hidden = torch.randn(16, 6, requires_grad=True)
        labels = torch.randint(0, 11, (16,))
        labels[:4] = -100
        weights = torch.where(labels != -100, 1 / 12., 0.)
        denom = torch.tensor(1.)
        loss = chunked_loss(hidden, labels, head, denom, 4, weights=weights)
        loss.backward()
        grad = hidden.grad.clone()
        hidden.grad = None
        reference = (F.cross_entropy(head(hidden), labels, reduction="none", ignore_index=-100) * weights).sum()
        self.assertTrue(torch.allclose(loss, reference.detach(), atol=1e-6))
        reference.backward()
        self.assertTrue(torch.allclose(grad, hidden.grad, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
