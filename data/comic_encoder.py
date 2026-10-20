"""Energon adapter with restorable anchor-based 1/2/3-page tasks."""
from __future__ import annotations

from collections import Counter
from dataclasses import fields
import json
import os
from pathlib import Path
import random

from PIL import Image
from megatron.energon import Cooker, SkipSample, basic_sample_keys, stateless
from megatron.energon.edataclass import edataclass
from megatron.energon.flavors.base_dataset import Sample

from data.comic_index import ComicIndex, IMAGE_EXTENSIONS
from data.comic_tasks import NoTask, TaskSelector, fixed_seed, messages_for
from data.cookers import EnergonSample
from data.energon_dataloader import PackedBatchEncoder
from train.logger import logger


@edataclass
class ComicPage(Sample):
    document: dict
    image: object


@stateless
def cooker_comics(sample):
    images = [sample[k] for k in IMAGE_EXTENSIONS if k in sample]
    if len(images) != 1 or not isinstance(images[0], Image.Image):
        raise ValueError(f"{sample['__key__']}: expected exactly one decoded PIL image")
    return ComicPage(**basic_sample_keys(sample), document=sample["json"], image=images[0])


class ComicBatchEncoder(PackedBatchEncoder):
    cookers = [Cooker(cooker_comics, has_subflavors={"type_dataset": "comics"})]

    def __init__(self, *args, data_args, split="train", **kwargs):
        super().__init__(*args, **kwargs)
        self.data_args, self.split = data_args, split
        self._pid = None
        self._catalog = self._index = self._selector = None
        self.counts = Counter()
        if data_args.pretrain:
            raise ValueError("ComicMaestro requires SFT (data.pretrain=false)")
        if not data_args.comic_root or not data_args.comic_index:
            raise ValueError("Set data.comic_root and data.comic_index")
        if data_args.comic_max_image_size < 1:
            raise ValueError("comic_max_image_size must be positive")

    def _resources(self):
        if self._pid != os.getpid():
            from comic_maestro.instructions.compact import TaskCatalog

            if self._index is not None:
                self._index.close()
            self._catalog = TaskCatalog.load(self.data_args.comic_catalog)
            self._index = ComicIndex(self.data_args.comic_root, self.data_args.comic_index,
                                     self._catalog.sha256)
            self._selector = TaskSelector(
                self._catalog, self.tokenizer, seq_len=self.row_length,
                multi_probability=self.data_args.comic_multi_probability,
                three_probability=self.data_args.comic_three_probability,
                family_weights=self.data_args.comic_family_weights,
                context_weights=self.data_args.comic_context_weights,
            )
            self._pid = os.getpid()
            self.counts = Counter()

    def __getstate__(self):
        # SQLite connections are worker-local, never pickled into a loader.
        state = self.__dict__.copy()
        for name in ("_pid", "_catalog", "_index", "_selector"):
            state[name] = None
        return state

    def prepare_image(self, image):
        # Full-image resize preserves 0–1000 geometry. Never letterbox silently.
        limit = self.data_args.comic_max_image_size
        w, h = image.size
        scale = min(1., limit / max(w, h))
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        if max(size) > 200 * min(size):
            raise ValueError("Extreme comic aspect ratio would need padding; geometry mapping required")
        return image.resize(size, Image.Resampling.BICUBIC) if size != image.size else image

    def record(self, reason):
        self.counts[reason] += 1

    def skip_sample(self, sample, reason):
        self.record(reason)
        logger.warning(f"comic skip {sample.__key__}: {reason}")
        raise SkipSample()

    def make_sample(self, sample, *, seed=None):
        """Used by encode_sample and the user-run inspection command."""
        from comic_maestro.instructions.multipage import render_page
        from comic_maestro.instructions.representations import render_references

        self._resources()
        if seed is None:
            seed = (random.getrandbits(64) if self.split == "train"
                    else fixed_seed(self.data_args.val_seed, sample.__key__, self.split))
        rows = self._index.window(sample.__key__, self.split)
        # Require source identity, not a basename-only lookup.
        sources = sample.__sources__
        if not sources or not any(
            Path(str(src.dataset_path)).resolve() == self._index.root
            and src.shard_name == rows[0]["shard"] for src in sources
        ):
            raise ValueError(f"{sample.__key__}: source dataset/shard disagrees with comic index")
        rng = random.Random(seed)
        attempt_multi = len(rows) >= 2 and rng.random() < self.data_args.comic_multi_probability
        documents = [sample.document]
        if attempt_multi:
            documents += [self._index.document(row) for row in rows[1:]]
        self.record("anchors")
        self.record(f"available_{len(rows)}_pages")
        task, count, fallback = self._selector.select(documents, rng, attempt_multi=attempt_multi)
        selected_rows = rows[:count]
        images = [sample.image.convert("RGB")] + [self._index.image(row) for row in selected_rows[1:]]
        for image, document in zip(images, documents):
            if list(image.size) != document["tasks"]["metadata"]["image_size"]:
                raise ValueError(f"{sample.__key__}: image dimensions disagree with task coordinates")
        if count == 1:
            images = [render_references(images[0], task.get("render", {}))]
        else:
            images = [render_page(im, task, i + 1) for i, im in enumerate(images)]
        # Append neighbours' provenance; restoration still uses the anchor's key.
        from megatron.energon.epathlib import EPath
        from megatron.energon.source_info import SourceInfo

        extra = tuple(SourceInfo(dataset_path=EPath(str(self._index.root)), index=row["key"],
                                 shard_name=row["shard"],
                                 file_names=(row["json_member"], row["image_member"]))
                      for row in selected_rows[1:])
        keys = {field.name: getattr(sample, field.name) for field in fields(Sample)}
        keys["__sources__"] = (*sources, *extra)
        cooked = EnergonSample(
            **keys, image=images[0] if count == 1 else None,
            images=images if count > 1 else None,
            messages=messages_for(task, count, self.data_args.comic_answer_format),
        )
        self.record(f"selected_{count}_pages")
        self.record("family:" + task["family"])
        if fallback:
            self.record("multi_to_single_fallback")
        return cooked, task, [row["key"] for row in selected_rows]

    @stateless(restore_seeds=True, failure_tolerance=0)
    def encode_sample(self, sample):
        try:
            cooked, task, keys = self.make_sample(sample)
            encoded = self.encode_prepared_sample(cooked)
            self.record("encoded")
            self.record(f"encoded_{len(keys)}_pages")
            return encoded
        except NoTask:
            self.record("no_enabled_task")
            raise SkipSample()
        finally:
            every = self.data_args.comic_log_every
            if every > 0 and self.counts["anchors"] and self.counts["anchors"] % every == 0:
                logger.info(f"comic worker pid={os.getpid()} split={self.split}: "
                            + json.dumps(dict(self.counts), sort_keys=True))

    @stateless(restore_seeds=True)
    def select_samples_to_pack(self, samples):
        # Energon restores this random state along with sample selection.
        return super().select_samples_to_pack(samples)
