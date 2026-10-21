"""CPU distributed regression: non-logging ranks must retire logging work."""
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank, rendezvous):
    from train.utils import dist_max, dist_sum

    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        for _ in range(20):
            summed = dist_sum(torch.tensor([rank + 1.]), dist.group.WORLD)
            maximum = dist_max(torch.tensor([rank + 1.]), dist.group.WORLD)
            # Match logging: rank zero reads, other ranks discard the results.
            if rank == 0:
                assert summed.item() == 3.
                assert maximum.item() == 2.
            del summed, maximum
        assert torch._C._distributed_c10d._get_work_registry_size() == 0
    finally:
        dist.destroy_process_group()


class LoggingCollectiveTests(unittest.TestCase):
    def test_nonlogging_rank_has_no_unwaited_work(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_worker, args=(str(Path(directory) / "rendezvous"),), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
