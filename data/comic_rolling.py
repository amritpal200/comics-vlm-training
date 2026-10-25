"""Bounded sequential lookahead with restorable input keys and task seeds."""
from megatron.energon.flavors.base_dataset import set_sample_restore_key
from megatron.energon.wrappers.base import BaseWrapperDataset
from megatron.energon.wrappers.buffer import SavableSampleBuffer

from data.comic_stream import consecutive_pages
from data.comic_tasks import fixed_seed


class ComicRollingDataset(BaseWrapperDataset):
    _savable_fields = ("_buffer", "_index", "_pending_skips")

    def __init__(self, dataset, encoder, *, worker_config):
        super().__init__(dataset, worker_config=worker_config)
        self.encoder = encoder
        self.reset_state_own()

    def reset_state_own(self):
        self._buffer = SavableSampleBuffer(self.dataset, worker_config=self.worker_config)
        self._index = 0
        self._pending_skips = {}

    def len_worker(self, worker_idx=None):
        # Upper bound: the number of examples depends on sampled page counts.
        return self.dataset.len_worker(worker_idx)

    def __iter__(self):
        self._buffer.worker_start()
        source = iter(self.dataset)
        exhausted = False
        while True:
            while len(self._buffer.buffer) < 4 and not exhausted:
                try:
                    self._buffer.append(next(source))
                except StopIteration:
                    exhausted = True
            if not self._buffer.buffer:
                return
            pages = self._buffer.buffer
            count = 1
            while count < len(pages) and consecutive_pages(pages[count - 1], pages[count]):
                count += 1
            candidates = pages[:count]
            keys = tuple(page.__restore_key__ for page in candidates)
            if self.encoder.split == "train":
                seed = fixed_seed(self.worker_config.worker_seed(), str(self._index), "train")
            else:
                seed = fixed_seed(self.encoder.data_args.val_seed, candidates[0].__key__, self.encoder.split)
            self._index += 1
            result, consumed, reason = self.encoder.encode_window(candidates, seed)
            version = self.encoder.last_weights_version
            del self._buffer[:consumed]
            if result is None:
                self._pending_skips[reason] = self._pending_skips.get(reason, 0) + 1
                continue
            skips = tuple(sorted(self._pending_skips.items()))
            self._pending_skips = {}
            result.comic["skips"] = dict(skips)
            yield set_sample_restore_key(result, seed, skips, version, *keys, src=self)

    def restore_sample(self, restore_key):
        kind, seed, skips, version, *keys = restore_key
        if kind != type(self).__name__:
            raise ValueError("Wrong comic rolling restore key")
        pages = [self.dataset.restore_sample(key) for key in keys]
        result, _, _ = self.encoder.encode_window(pages, seed, weights_version=version)
        if result is None:
            raise ValueError("Previously accepted comic example could not be restored")
        result.comic["skips"] = dict(skips)
        return set_sample_restore_key(result, seed, skips, version, *keys, src=self)

    def config(self):
        return {"type": type(self).__name__, "lookahead": 4,
                "dataset": self.dataset.config(), "worker_config": self.worker_config.config()}
