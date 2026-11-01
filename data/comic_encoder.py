"""Energon adapter with restorable sequential 1/2/3/4-page tasks."""
from __future__ import annotations

from collections import Counter
from dataclasses import fields
import io
import math
import os
from pathlib import Path
import random

from PIL import Image
from megatron.energon import Cooker, SkipSample, basic_sample_keys, stateless
from megatron.energon.edataclass import edataclass
from megatron.energon.flavors.base_dataset import Sample

from data.comic_sampling import density_bucket
from data.comic_stream import IMAGE_EXTENSIONS, consecutive_pages, dataset_manifest, documents_for_window
from data.comic_formats import FORMATS, LEGACY_FORMATS
from data.comic_tasks import NoTask, TaskSelector, fixed_seed, render_conversation, render_messages
from data.cookers import EnergonSample
from data.energon_dataloader import PackedBatchEncoder
from train.logger import logger


class UnsupportedComicAspectRatio(SkipSample):
    """Image cannot use the current geometry-preserving resize policy."""


@edataclass
class ComicPage(Sample):
    document: dict
    image: object


@stateless
def cooker_comics(sample):
    document = sample.get("json")
    if not isinstance(document, dict) or not document:
        raise SkipSample("empty_or_missing_json")
    if not isinstance(document.get("tasks"), dict) or not document["tasks"]:
        raise SkipSample("empty_or_missing_tasks")
    # Either supported annotation source is sufficient; legacy data is ignored.
    # Do not require both Magi and Qwen or scan/hash their large payloads.
    if not any(isinstance(document.get(key), dict) and document[key]
               for key in ("magi3", "qwen32B")):
        raise SkipSample("empty_or_missing_annotations")
    images = [sample[k] for k in IMAGE_EXTENSIONS if k in sample]
    if len(images) != 1:
        raise ValueError(f"{sample['__key__']}: expected exactly one image")
    image = images[0]
    # Energon leaves the nonstandard .image extension as bytes. Pillow detects
    # PNG/JPEG/etc. from the payload, independently of the filename extension.
    if "image" in sample and isinstance(image, (bytes, bytearray, memoryview)):
        try:
            with Image.open(io.BytesIO(image)) as decoded:
                if getattr(decoded, "n_frames", 1) != 1:
                    raise ValueError(f"{sample['__key__']}: animated .image is unsupported")
                image = decoded.convert("RGB")
        except OSError as error:
            raise ValueError(f"{sample['__key__']}: invalid .image payload") from error
    if not isinstance(image, Image.Image):
        raise ValueError(f"{sample['__key__']}: expected a decoded PIL image")
    return ComicPage(**basic_sample_keys(sample), document=document, image=image)


class ComicBatchEncoder(PackedBatchEncoder):
    cookers = [Cooker(cooker_comics, has_subflavors={"type_dataset": "comics"})]

    def __init__(self, *args, data_args, split="train", **kwargs):
        super().__init__(*args, **kwargs)
        self.data_args, self.split = data_args, split
        self._pid = None
        self._catalog = self._selector = self._adaptive = None
        self.last_weights_version = None
        self._shards = None
        self.counts = Counter()
        if data_args.pretrain:
            raise ValueError("ComicMaestro requires SFT (data.pretrain=false)")
        if not data_args.comic_root:
            raise ValueError("Set data.comic_root")
        formats = data_args.comic_format_weights
        if (set(formats) - set(FORMATS)
                or any(not math.isfinite(v) or v < 0 for v in formats.values())
                or not sum(formats.values()) > 0):
            raise ValueError("comic_format_weights needs positive total weight and known formats")
        if data_args.comic_answer_format not in ("mixed", *FORMATS, *LEGACY_FORMATS):
            raise ValueError("Unknown comic_answer_format")
        if data_args.comic_metrics_interval < 1:
            raise ValueError("comic_metrics_interval must be positive")
        if data_args.comic_max_image_size < 1:
            raise ValueError("comic_max_image_size must be positive")
        turns = data_args.comic_turns_weights
        if (not turns or any(k < 1 for k in turns) or any(not math.isfinite(v) or v < 0 for v in turns.values())
                or not sum(turns.values()) > 0):
            raise ValueError("comic_turns_weights needs positive turn counts and weights")
        if data_args.comic_sparse_page_panels < 0 or not data_args.comic_sparse_caption_boost > 0:
            raise ValueError("comic_sparse_page_panels must be >= 0 and comic_sparse_caption_boost > 0")
        from data.comic_formats import COORDINATE_FORMATS
        if data_args.comic_coordinate_format not in COORDINATE_FORMATS:
            raise ValueError(f"comic_coordinate_format must be one of {COORDINATE_FORMATS}")
        if data_args.comic_group_weights_file and not data_args.comic_hierarchical_sampling:
            raise ValueError("comic_group_weights_file needs comic_hierarchical_sampling")
        for name in ("comic_chain_probability", "comic_count_with_boxes_probability",
                     "comic_graph_relations_probability", "comic_graph_inline_full_share",
                     "comic_graph_chain_probability"):
            if not 0 <= getattr(data_args, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("comic_identity_pair_share", "comic_identity_positive_share",
                     "comic_identity_crop_probability", "comic_extra_marked_probability",
                     "comic_multi_detection_probability", "comic_paraphrase_probability",
                     "comic_relation_pairs_probability"):
            if not 0 <= getattr(data_args, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")

    def _resources(self):
        if self._pid != os.getpid():
            from comic_maestro.instructions.compact import TaskCatalog
            from data.comic_sampling import GroupCorrection

            self._catalog = TaskCatalog.load(self.data_args.comic_catalog)
            self._shards = set(dataset_manifest(self.data_args.comic_root)["splits"][self.split])
            self._selector = TaskSelector(
                self._catalog, self.tokenizer, seq_len=self.row_length,
                page_probabilities=(self.data_args.comic_single_page_probability,
                                    self.data_args.comic_double_page_probability,
                                    self.data_args.comic_triple_page_probability,
                                    self.data_args.comic_quadruple_page_probability),
                family_weights=self.data_args.comic_family_weights,
                context_weights=self.data_args.comic_context_weights,
                identity_pair_share=(self.data_args.comic_identity_pair_share
                                     if self.data_args.comic_identity_balance else None),
                identity_positive_share=self.data_args.comic_identity_positive_share,
                multi_detection_probability=self.data_args.comic_multi_detection_probability,
                paraphrases=self.data_args.comic_paraphrases,
                paraphrase_probability=self.data_args.comic_paraphrase_probability,
                relation_pairs_probability=self.data_args.comic_relation_pairs_probability,
                drawn_references=self.data_args.comic_drawn_references,
                hierarchical=self.data_args.comic_hierarchical_sampling,
                group_correction=(GroupCorrection(self.data_args.comic_group_weights_file)
                                  if self.data_args.comic_hierarchical_sampling else None),
                density_multiplier=self.data_args.comic_density_multiplier,
                count_with_boxes_probability=self.data_args.comic_count_with_boxes_probability,
                graph_relations_probability=self.data_args.comic_graph_relations_probability,
                sparse_page_panels=self.data_args.comic_sparse_page_panels,
                sparse_caption_boost=self.data_args.comic_sparse_caption_boost,
                graph_layouts=self.data_args.comic_graph_layouts or None,
                graph_inline_full_share=self.data_args.comic_graph_inline_full_share,
                graph_probability_by_family=self.data_args.comic_graph_relations_probability_by_family,
                graph_layouts_by_family=self.data_args.comic_graph_layouts_by_family,
            )
            self._adaptive = None
            # One versioned state file carries adaptive multipliers and the sampling phase.
            if ((self.data_args.comic_adaptive_family_weights or self.data_args.comic_hierarchical_sampling)
                    and self.data_args.comic_adaptive_weights_file):
                from data.comic_adaptive import AdaptiveWeights
                self._adaptive = AdaptiveWeights(self.data_args.comic_adaptive_weights_file)
            self._pid = os.getpid()
            self.counts = Counter()

    def __getstate__(self):
        # Worker-local catalogs are reloaded after process creation.
        state = self.__dict__.copy()
        for name in ("_pid", "_catalog", "_selector", "_shards", "_adaptive"):
            state[name] = None
        return state

    def prepare_image(self, image):
        # Full-image resize preserves 0–1000 geometry. Never letterbox silently.
        limit = self.data_args.comic_max_image_size
        w, h = image.size
        scale = min(1., limit / max(w, h))
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        if max(size) > 200 * min(size):
            raise UnsupportedComicAspectRatio(
                f"original={w}x{h}, resized={size[0]}x{size[1]}, aspect ratio exceeds 200:1")
        return image.resize(size, Image.Resampling.BICUBIC) if size != image.size else image

    def record(self, reason):
        self.counts[reason] += 1

    def skip_sample(self, sample, reason):
        self.record(reason)
        logger.warning(f"comic skip {sample.__key__}: {reason}")
        raise SkipSample()

    def make_sample(self, sample, *, seed=None, fixed_task=None, fixed_format=None):
        """Used by encode_sample and the user-run inspection command."""
        from comic_maestro.instructions.multipage import render_page
        from comic_maestro.instructions.representations import render_references

        self._resources()
        anchor = sample[0] if isinstance(sample, list) else sample
        if seed is None:
            seed = (random.getrandbits(64) if self.split == "train"
                    else fixed_seed(self.data_args.val_seed, anchor.__key__, self.split))
        pages = sample if isinstance(sample, list) else [sample]
        sample = pages[0]
        for page in pages:
            if not page.__sources__ or not all(
                Path(str(src.dataset_path)).resolve() == Path(self.data_args.comic_root).resolve()
                and src.shard_name in self._shards for src in page.__sources__
            ):
                raise ValueError(f"{page.__key__}: source dataset/shard disagrees with split")
        if any(not consecutive_pages(a, b) for a, b in zip(pages, pages[1:])):
            raise ValueError("Nonconsecutive pages passed to comic encoder")
        rng = random.Random(seed)
        documents = documents_for_window(pages)
        self.record("anchors")
        self.record(f"available_{len(pages)}_pages")
        turns = 1
        turn_weights = self.data_args.comic_turns_weights
        if fixed_task is None and self.split == "train" and turn_weights != {1: 1.0}:
            options = sorted(turn_weights)
            turns = rng.choices(options, weights=[turn_weights[k] for k in options])[0]
        if fixed_task is None:
            task, count, fallback = self._selector.select(documents, rng, allow_drawn=turns == 1)
        else:
            from copy import deepcopy
            task, count, fallback = deepcopy(fixed_task), len(pages), False
        tasks = [task]
        if turns > 1:
            tasks = self.extra_turns(documents[:count], task, count, turns, rng)
            task = tasks[0]
        selected = pages[:count]
        images = [page.image.convert("RGB") for page in selected]
        for image, document in zip(images, documents):
            if list(image.size) != document["tasks"]["metadata"]["image_size"]:
                raise ValueError(f"{sample.__key__}: image dimensions disagree with task coordinates")
        if count == 1 and turns == 1:
            task, extra_images = self.apply_variants(task, images[0], rng)
            images = [render_references(images[0], task.get("render", {}))] + extra_images
        elif count > 1:
            images = [render_page(im, task, i + 1) for i, im in enumerate(images)]
        # else: several turns share the unmodified page (no drawing, masks or crops)
        keys = {field.name: getattr(sample, field.name) for field in fields(Sample)}
        keys["__sources__"] = tuple(src for page in selected for src in page.__sources__)
        answer_format = fixed_format or self.data_args.comic_answer_format
        if answer_format == "mixed":
            weights = self.data_args.comic_format_weights
            answer_format = rng.choices(list(weights), weights=list(weights.values()))[0]
        # "structured" falls back to "dictionary" when the answer has no shape-specific layout.
        if len(tasks) == 1:
            tasks = [task]  # load-time variants may have replaced the selected task
            messages, task["answer_format"] = render_messages(
                task, len(images), answer_format, rng, self.data_args.comic_coordinate_format)
        else:
            formats = [answer_format]
            for _ in tasks[1:]:
                chosen = fixed_format or self.data_args.comic_answer_format
                if chosen == "mixed":
                    weights = self.data_args.comic_format_weights
                    chosen = rng.choices(list(weights), weights=list(weights.values()))[0]
                formats.append(chosen)
            messages, used = render_conversation(tasks, len(images), formats, rng,
                                                 self.data_args.comic_coordinate_format)
            for item, actual in zip(tasks, used):
                item["answer_format"] = actual
        task["turn_summary"] = [(t["family"], t["answer_format"], t.get("skill_group"), bool(t.get("chain")))
                                for t in tasks]
        if self.data_args.comic_link_token_weight != 1 or self.data_args.comic_pair_token_weight != 1:
            self._mark_link_spans(messages, tasks)
        task["page_fallback"] = fallback
        cooked = EnergonSample(
            **keys, image=images[0] if len(images) == 1 else None,
            images=images if len(images) > 1 else None,
            messages=messages,
        )
        self.record(f"selected_{count}_pages")
        self.record("family:" + task["family"])
        if fallback:
            self.record("multi_to_single_fallback")
        return cooked, task, [page.__key__ for page in selected]

    def extra_turns(self, documents, first, count, turns, rng):
        """Tasks 2..turns on the same pages: same sampling, no image-modifying task, no
        topic shared with an earlier turn (data/comic_sampling.py), within the token
        budget. A grounded chain (detect -> count -> links) replaces the first turn with
        probability comic_chain_probability. Fewer turns are returned if nothing fits."""
        from data.comic_sampling import conflicts, modifies_image, task_topics

        selector = self._selector
        tasks = [first]
        if (count == 1 and (first.get("assoc") or {}).get("layout") == "inline"
                and self.data_args.comic_graph_chain_probability > 0
                and rng.random() < self.data_args.comic_graph_chain_probability):
            followup = selector.assoc_followup(documents[0], first, rng)
            if followup is not None:
                tasks = [first, followup]
                self.record("graph_chain_samples")
        elif (count == 1 and self.data_args.comic_chain_probability > 0
                and rng.random() < self.data_args.comic_chain_probability):
            chained = selector.chain(documents[0], rng)
            if chained:
                for item in chained:
                    for key in ("requested_pages", "context_bucket", "requested_context"):
                        item.setdefault(key, first.get(key))
                    item.setdefault("estimated_context_tokens", selector.sizer.length(item))
                tasks = chained[:turns]
                self.record("chain_samples")
        config = selector.sizer.config
        fixed = count * config["image_tokens_per_page"] + config["chat_tokens"]

        def cost(task):  # text of one turn, including its chat markup
            return selector.sizer.length(task) - fixed + 32
        spent = fixed + sum(cost(t) for t in tasks)
        budget = int(self.row_length * 0.9)
        used = set().union(*(task_topics(t) for t in tasks))
        attempts = 0
        while len(tasks) < turns and attempts < 4 * turns:
            attempts += 1
            try:
                task, used_pages, _ = selector.select(documents, rng, requested_pages=count, allow_drawn=False)
            except NoTask:
                break
            if used_pages != count or modifies_image(task) or conflicts(task, used):
                continue
            extra = cost(task)
            if spent + extra > budget:
                break
            tasks.append(task)
            used |= task_topics(task)
            spent += extra
        self.record(f"turns_{len(tasks)}_of_{turns}")
        return tasks

    def _mark_link_spans(self, messages, tasks):
        """Character spans of link values on each assistant answer (data/comic_assoc.py);
        the packed-batch encoder turns them into per-token loss weights."""
        from data.comic_assoc import link_spans
        answers = [part for m in messages if m["role"] == "assistant" for part in m["content"]
                   if part.get("type") == "text"]
        for part, item in zip(answers, tasks):
            spans = link_spans(item, part["text"], self.data_args.comic_link_token_weight,
                               self.data_args.comic_pair_token_weight)
            if spans:
                part["link_spans"] = spans

    def apply_variants(self, task, page, rng):
        """Single-page load-time variants (data/comic_variants.py); seeded, so
        validation manifests and exact resume see the same variant."""
        from data.comic_variants import crop_query, mark_references

        crop_draw, mark_draw = rng.random(), rng.random()
        if crop_draw < self.data_args.comic_identity_crop_probability:
            result = crop_query(task, page, rng)
            if result is not None:
                self.record("variant:crop_query")
                return result[0], [result[1]]
        if mark_draw < self.data_args.comic_extra_marked_probability:
            marked = mark_references(task, self._catalog.data["reference_palette"]["colors"], rng)
            if marked is not None:
                self.record("variant:marked_at_load")
                return marked, []
        return task, []

    def build_train_datasets(self, **kwargs):
        if kwargs.get("shuffle_buffer_size") not in (None, 0, 1):
            raise ValueError("Sequential comics require shuffle_buffer_size=0 (shuffle TARs only)")
        for loaded in kwargs["datasets"]:
            factory = loaded.dataset
            factory.parallel_shard_iters = 1
            factory.max_samples_per_sequence = None
            factory.shuffle_over_epochs = 1
        return super().build_train_datasets(**kwargs)

    def build_encode_sample(self, dataset, *, worker_config):
        from data.comic_rolling import ComicRollingDataset
        return ComicRollingDataset(dataset, self, worker_config=worker_config)

    def encode_window(self, pages, seed, *, fixed_task=None, fixed_format=None, weights_version=None):
        """Pure window -> example; the rolling wrapper persists seed, input keys and the
        adaptive weight version (``self.last_weights_version``) for exact restore."""
        self._resources()
        self.last_weights_version = None
        if self._adaptive is not None and fixed_task is None:
            version = self._adaptive.latest() if weights_version is None else weights_version
            if self.data_args.comic_adaptive_family_weights:
                self._selector.set_multipliers(self._adaptive.get(version))
            self._selector.phase = self._adaptive.phase(version)
            self.last_weights_version = version
        consumed = 1
        try:
            cooked, task, keys = self.make_sample(pages, seed=seed,
                                                 fixed_task=fixed_task, fixed_format=fixed_format)
            consumed = len(keys)
            encoded = self.encode_prepared_sample(cooked)
        except NoTask:
            return None, consumed, "no_enabled_task"
        except UnsupportedComicAspectRatio as error:
            self.record("extreme_aspect_ratio")
            selected = pages[:consumed]
            logger.warning("comic skip extreme_aspect_ratio: pages=%s shards=%s %s",
                           [page.__key__ for page in selected],
                           sorted({src.shard_name for page in selected for src in page.__sources__}),
                           error)
            return None, consumed, "extreme_aspect_ratio"
        except SkipSample:
            return None, consumed, "encoding_rejected"
        vision = int((encoded.input_ids == self.image_token_id).sum())
        summary = task.get("turn_summary") or [(task["family"], task["answer_format"], None, False)]
        encoded.comic = {
            "family": task["family"], "format": task["answer_format"],
            "families": [t[0] for t in summary], "formats": [t[1] for t in summary],
            "groups": [t[2] for t in summary if t[2]], "chain": int(any(t[3] for t in summary)),
            "density": (density_bucket(pages[0].document) if self.data_args.comic_hierarchical_sampling
                        else None),
            "pages": consumed, "requested_pages": task["requested_pages"],
            "context": task["context_bucket"], "requested_context": task["requested_context"],
            "page_fallback": int(task["page_fallback"]),
            "vision_tokens": vision, "text_tokens": encoded.length - vision,
            "assistant_tokens": int((encoded.labels != -100).sum()),
            "tokens": encoded.length,
        }
        if encoded.loss_multiplier is not None:   # link-weighted tokens per turn's family
            from data.energon_dataloader import supervised_runs
            counts = {}
            runs = supervised_runs((encoded.labels != -100).int())
            for (start, end), family in zip(runs, encoded.comic["families"]):
                n = int((encoded.loss_multiplier[start:end] > 1).sum())
                if n:
                    counts[family] = counts.get(family, 0) + n
            encoded.comic["link_tokens"] = counts
        self.record("encoded")
        self.record(f"encoded_{consumed}_pages")
        return encoded, consumed, None

    def inspect_stream(self, pages):
        """CPU preview uses the same rolling consumption and boundary rules."""
        from itertools import islice
        source, buffer = iter(pages), []
        while True:
            buffer.extend(islice(source, 4 - len(buffer)))
            if not buffer:
                return
            count = 1
            while count < len(buffer) and consecutive_pages(buffer[count - 1], buffer[count]):
                count += 1
            seed = fixed_seed(self.data_args.val_seed, buffer[0].__key__, self.split)
            consumed = 1
            try:
                cooked, task, keys = self.make_sample(buffer[:count], seed=seed)
                consumed = len(keys)
                yield cooked, task, keys
            except NoTask:
                self.record("no_enabled_task")
            finally:
                del buffer[:consumed]

    @stateless
    def pack_selected_samples(self, samples):
        batch = super().pack_selected_samples(samples)
        batch["comic_records"] = [sample.comic for sample in samples]
        return batch

    @stateless
    def select_samples_to_pack(self, samples):
        # Greedy packing preserves arrival order; no length sort or shuffle.
        groups, group, used, rows = [], [], 0, 1
        for sample in samples:
            if used + sample.length > self.row_length:
                rows += 1
                used = 0
            if rows > self.rows:
                groups.append(group)
                group, rows = [], 1
            group.append(sample)
            used += sample.length
        if group:
            groups.append(group)
        return groups
