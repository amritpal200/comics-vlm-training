"""CPU tests for production retention and uneven finite rank streams."""
import json
from pathlib import Path
import tempfile
import unittest

import torch

from train.checkpoint_policy import CheckpointPolicy
from train.finite_pass import drain_batches, padding_batch


def _distributed_drain_worker(rank, init_file, output):
    import torch.distributed as dist
    dist.init_process_group('gloo', init_method='file://' + init_file, rank=rank, world_size=3)
    try:
        def source_rank(present):
            value = torch.tensor(rank if present else 3)
            dist.all_reduce(value, op=dist.ReduceOp.MIN)
            return None if value.item() == 3 else value.item()

        def share(batch, source):
            payload = [padding_batch(batch) if rank == source else None]
            dist.broadcast_object_list(payload, src=source)
            return payload[0]

        batches = [dict(input=torch.tensor([i]), labels=torch.tensor([i]), num_valid_tokens=1)
                   for i in range((0, 1, 3)[rank])]
        real_count, rounds = 0, 0
        for batch, real in drain_batches(iter(batches), source_rank=source_rank,
                                        share_template=share, device='cpu'):
            real_count += int(real)
            rounds += 1
            # Every rank enters the same simulated loss-token collective.
            tokens = torch.tensor(batch.pop('num_valid_tokens'))
            dist.all_reduce(tokens)
            assert tokens.item() > 0
        Path(output, f'{rank}.json').write_text(json.dumps([real_count, rounds]))
    finally:
        dist.destroy_process_group()


class CheckpointPolicyTests(unittest.TestCase):
    def test_restore_uses_rank_local_counters_from_existing_sidecar(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from train.train_qwen import Trainer
        from train.comic_metrics import ComicMetrics
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'checkpoint-step-10'
            checkpoint.mkdir()
            (checkpoint / 'comic_metrics_rank1.json').write_text(json.dumps({
                'total': {'tokens': 123, 'assistant_tokens': 45}, 'window': {}}))
            trainer = SimpleNamespace(
                training_args=SimpleNamespace(output_dir=tmp), comic_contract=None, adaptive_path=None,
                optimizer=object(), scheduler=object(), model=object(),
                tokens_seen=torch.tensor(0), tokens_seen_assistant=torch.tensor(0),
                comic_metrics=ComicMetrics(), data_rank=1, rank=lambda: 1,
                data_args=SimpleNamespace(save_dataloader_state=False), if_log_rank=lambda: False)
            loaded = dict(tokens_seen=9999, tokens_seen_assistant=8888, step=10,
                          optimizer=trainer.optimizer, scheduler=trainer.scheduler)
            with (patch('train.train_qwen._init_optim_state'),
                  patch('train.train_qwen.load_distributed_checkpoint', return_value=loaded)):
                Trainer.load_checkpoint(trainer, 10, tmp)
            self.assertEqual(trainer.tokens_seen.item(), 123)
            self.assertEqual(trainer.tokens_seen_assistant.item(), 45)
            self.assertEqual(trainer.global_step, 10)

    def test_retention_preserves_best_latest_and_unmanaged(self):
        from train.checkpoint import find_latest_checkpoint_step
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            policy = CheckpointPolicy(root, keep_last=3, save_best=True)
            for step, loss in [(500, 1), (1000, 2), (1500, 3), (2000, 4), (2500, 5)]:
                (root / f"checkpoint-step-{step}").mkdir()
                policy.complete(step, {"val/macro_family_loss": loss, "val/manifest_sha256": "a"})
            self.assertEqual(sorted(p.name for p in root.iterdir() if p.is_dir()),
                             ['checkpoint-step-1500', 'checkpoint-step-2000',
                              'checkpoint-step-2500', 'checkpoint-step-500'])
            self.assertEqual(json.loads((root / 'best_checkpoint.json').read_text())["step"], 500)
            (root / 'checkpoint-step-9999').mkdir() # interrupted or unmanaged
            self.assertEqual(find_latest_checkpoint_step(root), 2500)
            (root / 'checkpoint-step-3000').mkdir()
            policy.complete(3000, {"val/macro_family_loss": .5, "val/manifest_sha256": "a"})
            self.assertFalse((root / 'checkpoint-step-500').exists())
            self.assertTrue((root / 'checkpoint-step-9999').exists())

    def test_resume_new_output_does_not_prune_source_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / 'old'
            original.mkdir()
            new = root / 'new'
            new.mkdir()
            policy = CheckpointPolicy(original, keep_last=1, save_best=True)
            (original / 'checkpoint-step-10').mkdir()
            policy.complete(10, {"val/macro_family_loss": 1, "val/manifest_sha256": "a"})
            resumed = CheckpointPolicy(new, keep_last=1, save_best=True)
            resumed.restore(original / 'checkpoint-step-10')
            (new / 'checkpoint-step-20').mkdir()
            resumed.complete(20, {"val/macro_family_loss": 2, "val/manifest_sha256": "a"})
            self.assertEqual(resumed.best['step'], 10)
            (new / 'checkpoint-step-30').mkdir()
            resumed.complete(30, {"val/macro_family_loss": .5, "val/manifest_sha256": "a"})
            self.assertTrue((original / 'checkpoint-step-10').exists())
            self.assertFalse((new / 'checkpoint-step-20').exists())

    def test_identity_nan_and_symlink_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            policy = CheckpointPolicy(root, keep_last=1, save_best=True)
            for step, value, identity in [(1, 1., 'a'), (2, float('nan'), 'a'), (3, 9., 'b')]:
                (root / f'checkpoint-step-{step}').mkdir()
                policy.complete(step, {'val/macro_family_loss': value, 'val/manifest_sha256': identity})
                if step == 2:
                    self.assertEqual(policy.best['step'], 1)
            self.assertEqual(policy.best['step'], 3) # changed benchmark starts new comparison
            (root / 'checkpoint-step-4').symlink_to(root / 'checkpoint-step-3', target_is_directory=True)
            with self.assertRaises(ValueError):
                policy.complete(4)

    def test_defaults_do_not_prune(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = CheckpointPolicy(tmp)
            for step in range(6):
                (Path(tmp) / f'checkpoint-step-{step}').mkdir()
                self.assertEqual(policy.complete(step), [])
            self.assertEqual(len(list(Path(tmp).glob('checkpoint-step-*'))), 6)


class FinitePassTests(unittest.TestCase):
    def test_real_cpu_collectives_uneven_and_empty_ranks(self):
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_distributed_drain_worker, args=(str(Path(tmp) / 'init'), tmp),
                     nprocs=3, join=True)
            results = [json.loads((Path(tmp) / f'{rank}.json').read_text()) for rank in range(3)]
            self.assertEqual(results, [[0, 3], [1, 3], [3, 3]])

    def test_uneven_and_empty_ranks_drain_without_duplicate_supervision(self):
        batches = [dict(input=torch.tensor([i]), labels=torch.tensor([i]), num_valid_tokens=1)
                   for i in range(3)]
        for length in (0, 1, 3):
            agreed_sources = iter([0, 0, 0, None])
            output = list(drain_batches(iter(batches[:length]),
                          source_rank=lambda present: next(agreed_sources),
                          share_template=lambda batch, source: padding_batch(batches[0]), device='cpu'))
            self.assertEqual(sum(real for _, real in output), length)
            self.assertEqual(len(output), 3)
            for batch, real in output:
                self.assertEqual(batch['num_valid_tokens'], int(real))
                if not real:
                    self.assertTrue((batch['labels'] == -100).all())
                    batch.pop('num_valid_tokens') # cannot corrupt another dummy batch
            self.assertEqual(batches[0]['labels'].item(), 0)

    def test_globally_empty_stream(self):
        self.assertEqual(list(drain_batches(iter([]), source_rank=lambda present: None,
                         share_template=lambda *a: self.fail('unexpected broadcast'), device='cpu')), [])

    def test_zero_decay_scheduler_holds_beyond_nominal_horizon(self):
        from dataclasses import replace
        from train.config import Config
        from train.utils import get_scheduler
        param = torch.nn.Parameter(torch.ones(1))
        optimizer = torch.optim.SGD([param], lr=1e-5)
        scheduler = get_scheduler(optimizer, replace(Config().training, total_steps=10, warmup_steps=2,
                                  scheduler_type='wsd', wsd_decay_ratio=0, wsd_decay_steps=0))
        for _ in range(30):
            optimizer.step()
            scheduler.step()
        self.assertEqual(optimizer.param_groups[0]['lr'], 1e-5)


if __name__ == '__main__':
    unittest.main()


class ProtectedStepsTest(unittest.TestCase):
    def test_extra_save_steps_survive_retention(self):
        with tempfile.TemporaryDirectory() as root:
            policy = CheckpointPolicy(root, keep_last=2, protected_steps=[100, 250])
            removed = []
            for step in (100, 200, 250, 300, 400, 500):
                (Path(root) / f"checkpoint-step-{step}").mkdir()
                removed += policy.complete(step)
            kept = sorted(int(p.name.rsplit("-", 1)[1]) for p in Path(root).iterdir()
                          if p.name.startswith("checkpoint-step-"))
            self.assertEqual(kept, [100, 250, 400, 500])
            self.assertEqual(sorted(Path(p).name for p in removed),
                             ["checkpoint-step-200", "checkpoint-step-300"])
        with self.assertRaises(ValueError):
            CheckpointPolicy("unused", protected_steps=[0])
