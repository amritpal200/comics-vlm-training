"""CPU synthetic integration tests. No model download or production data.

    python -m unittest discover -s models/tests -p test_comic_training.py -v
"""
import json
from pathlib import Path
import random
import tarfile
import tempfile
import unittest

import torch
import yaml
from PIL import Image

from data.comic_tasks import NoTask, TaskSelector, messages_for
from train.config import Data


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 4

    def encode(self, text, add_special_tokens=False):
        if text == "<|im_start|>assistant\n":
            return [1, 2, 3]
        return [100 + ord(c) for c in text]


class FakeProcessor:
    tokenizer = FakeTokenizer()

    def apply_chat_template(self, conversation, **kwargs):
        return json.dumps(conversation)

    def __call__(self, text, images=None, **kwargs):
        ids, nimages = [], 0
        for turn in json.loads(text[0]):
            ids.extend([1, 2 if turn["role"] == "assistant" else 5, 3])
            for content in turn["content"]:
                if content["type"] == "image":
                    ids.extend([11, 10, 12])
                    nimages += 1
                else:
                    ids.extend(self.tokenizer.encode(content["text"]))
            ids.extend([4, 3])
        assert nimages == len(images or [])
        return {"input_ids": torch.tensor([ids]),
                "image_grid_thw": torch.tensor([[1, 2, 2]] * nimages),
                "pixel_values": torch.zeros(nimages * 4, 3)}


def fixture(root):
    from comic_maestro.instructions.prepare import prepare_folder

    pages = root / "pages"
    pages.mkdir()
    for i in range(12):
        source = {
            "sequence": {"group": "one" if i < 6 else "two", "position": i + 1},
            "magi3": {
                "panels": [[0, 0, 80, 100]], "characters": [[10, 20, 30, 40]],
                "reading_order": {"status": "complete", "panels": [0], "source": "human"},
            },
            "qwen32B": {
                "page": {"caption": f"Hidden page caption {i}."},
                "panels": [{"panel_index": 0, "bbox": [0, 0, 80, 100],
                            "caption": f"Panel description {i}."}],
            },
        }
        (pages / f"p{i:02d}.json").write_text(json.dumps(source))
        extension = ("png", "jpg", "webp")[i % 3]
        Image.new("RGB", (80, 100), "white").save(pages / f"p{i:02d}.{extension}")
    prepare_folder(pages)
    # Mix explicit and null page order; real loader/resume tests cover both.
    for i in range(3, 6):
        path = pages / f"p{i:02d}.json"
        document = json.loads(path.read_text())
        document["tasks"]["multi_page"]["order"] = None
        path.write_text(json.dumps(document))
    splits = {"train": ["a.tar", "b.tar"], "val": ["v.tar"], "test": ["t.tar"]}
    for name, indices in [("a.tar", range(3)), ("b.tar", range(3, 6)),
                          ("v.tar", range(6, 9)), ("t.tar", range(9, 12))]:
        with tarfile.open(root / name, "w") as archive:
            for i in indices:
                for ext in (("png", "jpg", "webp")[i % 3], "json"):
                    path = pages / f"p{i:02d}.{ext}"
                    # Exercise .image through the real decoder, grouping and
                    # checkpoint restoration, while preserving the image bytes.
                    member = path.with_suffix(".image").name if ext != "json" and i % 4 == 3 else path.name
                    archive.add(path, arcname=member)
    (root / ".nv-meta").mkdir()
    (root / ".nv-meta/split.yaml").write_text(yaml.safe_dump({"split_parts": splits, "exclude": []}))
    catalog = pages / "task_catalog.json"
    return pages, splits, catalog


class ComicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from comic_maestro.instructions.compact import TaskCatalog

        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.pages, cls.splits, cls.catalog_path = fixture(cls.root)
        cls.catalog = TaskCatalog.load(cls.catalog_path)
        cls.docs = [json.loads((cls.pages / f"p{i:02d}.json").read_text()) for i in range(12)]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def selector(self, pages=3, weights=None):
        return TaskSelector(self.catalog, FakeTokenizer(), seq_len=8192,
                            page_probabilities=tuple(float(pages == n) for n in (1, 2, 3)),
                            family_weights=weights)

    def page(self, i, shard=None):
        from data.comic_encoder import ComicPage
        from megatron.energon.epathlib import EPath
        from megatron.energon.source_info import SourceInfo
        shard = shard or ("a.tar" if i < 3 else "b.tar" if i < 6 else "v.tar")
        return ComicPage(__key__=f"p{i:02d}", __restore_key__=("synthetic", i),
                         __sources__=(SourceInfo(dataset_path=EPath(str(self.root)), index=i,
                                                 shard_name=shard, file_names=()),),
                         __subflavors__={"type_dataset": "comics"},
                         document=self.docs[i], image=Image.new("RGB", (80, 100), "white"))

    def encoder(self, multi=1, three=1):
        from data.task_encoder_factory import build_task_encoder
        data = Data(comic_paraphrase_probability=0., comic_catalog=str(self.catalog_path), comic_root=str(self.root),
                    seq_len=8192, comic_single_page_probability=1-multi,
                    comic_double_page_probability=multi*(1-three),
                    comic_triple_page_probability=multi*three, comic_log_every=0)
        return build_task_encoder(data, FakeProcessor(), image_token_id=10,
                                  video_token_id=-1, spatial_merge_size=2)[0]

    def validation_encoder(self):
        from data.task_encoder_factory import build_task_encoder
        data = Data(comic_paraphrase_probability=0., comic_catalog=str(self.catalog_path), comic_root=str(self.root),
                    seq_len=8192, tokens_per_microbatch=8192, comic_log_every=0)
        return build_task_encoder(data, FakeProcessor(), image_token_id=10,
                                  video_token_id=-1, spatial_merge_size=2, split="val")[0]

    def test_fixed_validation_manifest_replay_and_rank_invariance(self):
        from data.comic_validation import build_manifest, ManifestValidation, rank_slots
        encoder = self.validation_encoder()
        manifest = build_manifest(encoder, per_family=2, families=["captioning", "detection"], seed=42)
        self.assertEqual(manifest["report"]["shortages"], {})
        self.assertEqual(len(manifest["entries"]), 4)
        self.assertEqual(manifest, build_manifest(self.validation_encoder(), per_family=2,
                                                 families=["captioning", "detection"], seed=42))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "validation.json"
            path.write_text(json.dumps(manifest))
            reader = ManifestValidation(path, self.validation_encoder())
            baseline = list(reader.batches(0, 1))
            self.assertEqual(len(baseline), 4)
            for world in (2, 3, 8, 32):
                selected = []
                counts = []
                for rank in range(world):
                    slots = list(rank_slots(4, rank, world))
                    counts.append(len(slots))
                    selected.extend(i for i, score in slots if score)
                self.assertEqual(sorted(selected), list(range(4)))
                self.assertEqual(len(set(counts)), 1)
            replay = list(reader.batches(1, 3))
            self.assertTrue(replay[0][1])
            self.assertFalse(replay[1][1])
            self.assertTrue(torch.equal(replay[0][0]["input"], baseline[1][0]["input"]))
            self.assertTrue(torch.equal(replay[0][0]["labels"], baseline[1][0]["labels"]))

    def test_validation_manifest_shortages_and_integrity(self):
        from data.comic_validation import build_manifest, ManifestValidation
        manifest = build_manifest(self.validation_encoder(), per_family=4, families=["captioning"])
        self.assertEqual(manifest["report"]["shortages"]["captioning"]["selected"], 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "validation.json"
            manifest["entries"][0]["pages"][0]["image"]["sha256"] = "invalid"
            path.write_text(json.dumps(manifest))
            reader = ManifestValidation(path, self.validation_encoder())
            with self.assertRaisesRegex(ValueError, "member changed"):
                next(reader.batches(0, 1))
            manifest["shards"]["a.tar"] = (self.root / "a.tar").stat().st_size
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "outside val"):
                ManifestValidation(path, self.validation_encoder())

    def test_validation_macro_metrics(self):
        from train.comic_metrics import validation_metrics
        metrics = validation_metrics([{"family/a": [10, 10, 5, 1]},
                                      {"family/b": [90, 30, 30, 2]}])
        self.assertEqual(metrics["val/macro_family_loss"], 2)
        self.assertEqual(metrics["val/macro_family_token_accuracy"], .75)
        self.assertEqual(metrics["val/families_evaluated"], 2)

    def test_validation_multipage_snapshot_roundtrip(self):
        from data.comic_validation import build_manifest, ManifestValidation
        manifest = build_manifest(self.validation_encoder(), per_family=1,
                                  families=["sequence_masked_caption"], seed=42)
        self.assertEqual(manifest["report"]["shortages"], {})
        self.assertGreater(len(manifest["entries"][0]["pages"]), 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "validation.json"
            path.write_text(json.dumps(manifest))
            batch, score = next(ManifestValidation(path, self.validation_encoder()).batches(0, 1))
            self.assertTrue(score)
            self.assertEqual(batch["comic_records"][0]["family"], "sequence_masked_caption")
            self.assertGreater(batch["num_valid_tokens"], 0)

    def test_validation_loop_excludes_padding_and_restores_model(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch
        from train.validation import validate

        class Model(torch.nn.Module):
            lm_head = None

            def preprocess_inputs(self, batch, **kwargs):
                return batch["input"], batch["labels"], {}

            def forward(self, inputs, **kwargs):
                return inputs.float()

        def batch():
            return {"input": torch.tensor([1, 2]), "labels": torch.tensor([1, 2]),
                    "num_valid_tokens": 2, "num_samples": 1, "num_tokens": 2,
                    "comic_records": [{"family": "captioning", "pages": 1,
                                       "context": 4096, "format": "normal"}]}

        manifest = SimpleNamespace(entries=[{}, {}, {}], sha256="test",
                                   batches=lambda *args: iter([(batch(), True), (batch(), False)]))
        trainer = SimpleNamespace(
            tp_size=1, data_args=Data(comic_val_manifest="test.json", val_batches=0),
            data_rank=1, dp_size=2, dp_mesh=None, processor=None, image_token_id=10,
            video_token_id=-1, spatial_merge_size=2, model=Model(), device="cpu",
            parallel_dims=SimpleNamespace(spmd_dense_mesh=lambda: None),
            training_args=SimpleNamespace(loss_chunks=2), global_step=1,
            if_log_rank=lambda: False, _all_ranks_have_batch=lambda present: present)
        with (patch("data.task_encoder_factory.build_task_encoder", return_value=(None, None)),
              patch("data.comic_validation.ManifestValidation", return_value=manifest),
              patch("train.parallel.spmd.set_spmd_meshes"),
              patch("train.parallel.spmd.set_current_spmd_mesh", side_effect=lambda *a: nullcontext()),
              patch("train.validation.chunked_eval_loss", return_value=(torch.tensor(4.), torch.tensor(1)))):
            metrics = validate(trainer)
        self.assertEqual(metrics["val/samples"], 1)
        self.assertEqual(metrics["val/assistant_tokens"], 2)
        self.assertEqual(metrics["val/family/captioning/examples"], 1)
        self.assertEqual(metrics["val/loss"], 2)
        self.assertTrue(trainer.model.training)
        self.assertFalse(trainer.model._skip_lm_head)

    def test_sequential_consumption_and_leftovers(self):
        for multi, three, expected in [(0, 0, [["p00"], ["p01"], ["p02"]]),
                                       (1, 0, [["p00", "p01"], ["p02"]]),
                                       (1, 1, [["p00", "p01", "p02"]])]:
            encoder = self.encoder(multi, three)
            got = list(encoder.inspect_stream([self.page(i) for i in range(3)]))
            self.assertEqual([keys for _, _, keys in got], expected)
        encoder = self.encoder()
        got = list(encoder.inspect_stream([self.page(0)]))
        self.assertEqual(got[0][2], ["p00"])
        # Adjacent positions across TARs must not be joined.
        got = list(encoder.inspect_stream([self.page(i) for i in range(2, 5)]))
        self.assertEqual([keys for _, _, keys in got], [["p02"], ["p03", "p04"]])

    def test_extreme_aspect_ratio_skips_selected_group_only(self):
        from copy import deepcopy
        from dataclasses import replace
        from data.comic_encoder import UnsupportedComicAspectRatio
        encoder = self.encoder()
        document = deepcopy(self.docs[0])
        document['tasks']['metadata']['image_size'] = [1, 1000]
        extreme = replace(self.page(0), document=document, image=Image.new('RGB', (1, 1000)))
        task = dict(family='captioning', instruction='Describe the page.', input={},
                    output='A comic page.', context_bucket=4096, estimated_context_tokens=2000,
                    requested_pages=1, requested_context=4096)
        encoded, consumed, reason = encoder.encode_window([extreme], 42, fixed_task=task,
                                                          fixed_format='normal')
        self.assertIsNone(encoded)
        self.assertEqual((consumed, reason), (1, 'extreme_aspect_ratio'))
        task.update(family='sequence_captioning', requested_pages=2)
        encoded, consumed, reason = encoder.encode_window([extreme, self.page(1)], 42,
                                                          fixed_task=task, fixed_format='normal')
        self.assertIsNone(encoded)
        self.assertEqual((consumed, reason), (2, 'extreme_aspect_ratio'))
        task.update(family='captioning', requested_pages=1)
        encoded, _, reason = encoder.encode_window([self.page(2)], 42, fixed_task=task,
                                                    fixed_format='normal')
        self.assertIsNotNone(encoded)
        self.assertIsNone(reason)
        with self.assertRaises(UnsupportedComicAspectRatio):
            encoder.prepare_image(Image.new('RGB', (1000, 1)))
        self.assertEqual(encoder.prepare_image(Image.new('RGB', (200, 1))).size, (200, 1))
        # Actual coordinate/dimension inconsistencies still fail explicitly.
        with self.assertRaisesRegex(ValueError, 'image dimensions'):
            encoder.encode_window([replace(self.page(0), image=extreme.image)], 42,
                                  fixed_task=task, fixed_format='normal')

    def test_boundaries_gaps_duplicates_and_chapters(self):
        from copy import deepcopy
        from dataclasses import replace
        from data.comic_stream import consecutive_pages
        first, second = self.page(0), self.page(1)
        self.assertTrue(consecutive_pages(first, second))
        for changes in ({"position": 1}, {"position": 9}, {"group": "other"}):
            document = deepcopy(second.document)
            document["tasks"]["multi_page"]["order"].update(changes)
            self.assertFalse(consecutive_pages(first, replace(second, document=document)))
        self.assertFalse(consecutive_pages(first, self.page(1, "b.tar")))

    def test_packing_keeps_page_order(self):
        from types import SimpleNamespace
        encoder = self.encoder()
        encoder.row_length = 10
        encoder.rows = 1
        samples = [SimpleNamespace(length=n, key=i) for i, n in enumerate([6, 2, 8, 1, 4])]
        groups = encoder.select_samples_to_pack(samples)
        self.assertEqual([[s.key for s in g] for g in groups], [[0, 1], [2, 3], [4]])

    def test_shuffled_tars_keep_internal_order(self):
        from megatron.energon import BaseWebdatasetFactory, WorkerConfig, get_train_dataset, get_loader
        from megatron.energon.errors import reraise_exception
        from data.comic_encoder import ComicBatchEncoder

        class UnpackedEncoder(ComicBatchEncoder):
            def build_batch(self, dataset, **kwargs):
                return dataset

        BaseWebdatasetFactory.prepare_dataset(
            self.root, [n for v in self.splits.values() for n in v],
            split_parts_ratio=[("train", 1.)], shuffle_seed=None, workers=1)
        (self.root / ".nv-meta/split.yaml").write_text(
            yaml.safe_dump({"split_parts": self.splits, "exclude": []}))
        (self.root / ".nv-meta/dataset.yaml").write_text(yaml.safe_dump({
            "__module__": "megatron.energon", "__class__": "CrudeWebdataset",
            "subflavors": {"type_dataset": "comics"}}))
        orders = set()
        for seed in range(6):
            data = self.encoder(multi=0).data_args
            encoder = UnpackedEncoder(FakeProcessor(), 8192, data.microbatch_tokens,
                                      image_token_id=10, video_token_id=-1,
                                      spatial_merge_size=2, data_args=data)
            worker = WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=seed,
                                  global_error_handler=reraise_exception)
            dataset = get_train_dataset(self.root, batch_size=1, repeat=False,
                                        shuffle_buffer_size=0, max_samples_per_sequence=1,
                                        parallel_shard_iters=16,
                                        worker_config=worker, task_encoder=encoder)
            keys = [sample.__key__.split("/")[-1] for sample in get_loader(dataset)]
            self.assertIn(keys, [["p00", "p01", "p02", "p03", "p04", "p05"],
                                 ["p03", "p04", "p05", "p00", "p01", "p02"]])
            orders.add(tuple(keys))
        self.assertEqual(len(orders), 2)
        with self.assertRaisesRegex(ValueError, "shuffle_buffer_size=0"):
            get_train_dataset(self.root, batch_size=1, repeat=False, shuffle_buffer_size=4,
                              max_samples_per_sequence=None, worker_config=worker,
                              task_encoder=encoder)

    def test_image_extension_decodes_payload_and_rejects_invalid_samples(self):
        import io
        from data.comic_encoder import cooker_comics
        from megatron.energon.flavors.webdataset.sample_decoder import SampleDecoder

        decoder = SampleDecoder(image_decode="pil")
        for format_name in ("PNG", "JPEG", "WEBP"):
            payload = io.BytesIO()
            Image.new("RGB", (80, 100), "white").save(payload, format=format_name)
            raw = {"__key__": "page", "__restore_key__": ("synthetic", 0),
                   "image": payload.getvalue(), "json": json.dumps(self.docs[0]).encode()}
            decoded = decoder(raw)
            page = cooker_comics(decoded)
            self.assertEqual(page.image.size, (80, 100))
            self.assertEqual(page.image.mode, "RGB")
            self.assertEqual(page.image.getpixel((20, 20)), (255, 255, 255))
            self.assertEqual(page.__restore_key__, ("synthetic", 0))
        with self.assertRaisesRegex(ValueError, "invalid .image"):
            cooker_comics({**decoded, "image": b"not an image"})
        with self.assertRaisesRegex(ValueError, "exactly one image"):
            cooker_comics({**decoded, "png": Image.new("RGB", (80, 100))})

    def test_cooker_skips_empty_data_but_accepts_partial_annotation_sources(self):
        from megatron.energon import SkipSample
        from data.comic_encoder import cooker_comics
        base = {"__key__": "page", "__restore_key__": ("synthetic", 0),
                "png": Image.new("RGB", (80, 100))}
        for doc in (None, {}, [], {"magi3": {"panels": []}},
                    {"tasks": {}}, {"tasks": {"recipes": []}}):
            with self.subTest(doc=doc), self.assertRaises(SkipSample):
                cooker_comics({**base, "json": doc})
        with self.assertRaises(SkipSample):
            cooker_comics(base)
        with self.assertRaises(SkipSample):
            cooker_comics({**base, "json": {"tasks": self.docs[0]["tasks"],
                                            "old_annotations": {"ocr": ["legacy"]}}})
        for source in ("magi3", "qwen32B"):
            doc = {"tasks": self.docs[0]["tasks"], source: {"present": True}}
            self.assertIs(cooker_comics({**base, "json": doc}).document, doc)

    def test_legacy_annotation_references_are_not_training_targets(self):
        from data.comic_resolver import TrainingCompactResolver
        resolver = TrainingCompactResolver(self.docs[0], self.catalog)
        resolver.tasks = {**resolver.tasks, "annotation_paths": ["/old_annotations/ocr/0"]}
        resolver.source = {"old_annotations": {"ocr": ["legacy"]}}
        for value in ({"$ref": 0}, {"$box": 0}, {"$join": [{"$ref": 0}]}):
            with self.assertRaisesRegex(NoTask, "legacy_annotation_reference"):
                resolver.decode(value)

    def test_null_order_uses_tar_adjacency_without_mutating_json(self):
        from copy import deepcopy
        from dataclasses import replace
        from data.comic_stream import consecutive_pages
        encoder = self.encoder()
        pages = [self.page(i) for i in range(3, 6)]
        originals = deepcopy([p.document for p in pages])
        # Deliberately stale source checksum must not trigger a per-page hash.
        pages[0] = replace(pages[0], document=deepcopy(pages[0].document))
        pages[0].document["tasks"]["metadata"]["source_annotation_sha256"] = "not-checked"
        cooked, _, keys = encoder.make_sample(pages, seed=42)
        self.assertEqual(keys, ["p03", "p04", "p05"])
        encoded, count, reason = encoder.encode_window(pages, 42)
        self.assertIsNone(reason)
        self.assertEqual(count, 3)
        self.assertIsNotNone(encoded)
        self.assertEqual(len(cooked.images), 3)
        self.assertEqual([p.document["tasks"]["multi_page"] for p in pages],
                         [doc["tasks"]["multi_page"] for doc in originals])
        self.assertFalse(consecutive_pages(pages[0], self.page(4, "a.tar")))
        self.assertFalse(consecutive_pages(pages[-1], pages[0]))
        self.assertFalse(consecutive_pages(pages[0], pages[-1]))
        known = self.page(2, "b.tar")
        self.assertEqual(len(encoder.make_sample([known, pages[0], pages[1]], seed=42)[2]), 3)

    def test_four_pages_from_legacy_metadata_without_mutation(self):
        from copy import deepcopy
        from dataclasses import replace
        from data.comic_multipage import TrainingMultiPageResolver
        from data.comic_stream import documents_for_window
        from train.comic_metrics import sampling_metrics

        pages = [replace(self.page(i, "a.tar"), document=deepcopy(self.docs[i]))
                 for i in range(4)]
        for page in pages:
            page.document["tasks"]["multi_page"]["order"] = None
        originals = deepcopy([page.document for page in pages])
        catalog_before = deepcopy(self.catalog.data)
        documents = documents_for_window(pages)
        resolver = TrainingMultiPageResolver(documents, self.catalog,
                                             context_sizer=self.selector().sizer)
        self.assertNotIn("sequence_masked_caption", resolver.available())
        for family in ("sequence_page_counts", "sequence_all_captions"):
            option = resolver.available()[family][0]
            task = resolver.resolve(family, option)
            self.assertEqual(len(task["pages"]), 4)
            self.assertEqual(len(task["output"]), 4)
        three = TrainingMultiPageResolver(documents[:3], self.catalog,
                                          context_sizer=self.selector().sizer)
        self.assertIn("sequence_masked_caption", three.available())

        encoder = self.encoder(multi=0)
        encoder.data_args.comic_single_page_probability = 0
        encoder.data_args.comic_quadruple_page_probability = 1
        cooked, task, keys = encoder.make_sample(pages, seed=42)
        self.assertEqual(len(keys), 4)
        self.assertEqual(len(cooked.images), 4)
        self.assertEqual(sum(c["type"] == "image" for c in cooked.messages[0]["content"]), 4)
        encoded, consumed, reason = encoder.encode_window(pages, 42)
        self.assertIsNone(reason)
        self.assertEqual(consumed, 4)
        self.assertEqual(encoded.comic["pages"], 4)
        self.assertEqual(encoded.comic["requested_pages"], 4)
        self.assertEqual(len(list(encoder.inspect_stream(pages))[0][2]), 4)
        self.assertEqual(sampling_metrics(encoder.data_args, [task["family"]])[
            "sampling/target/pages/4"], 1)
        # A short TAR tail falls back without inventing or repeating page four.
        _, tail_task, tail_keys = encoder.make_sample(pages[:3], seed=42)
        self.assertEqual(len(tail_keys), 3)
        self.assertTrue(tail_task["page_fallback"])
        self.assertEqual([page.document for page in pages], originals)
        self.assertEqual(self.catalog.data, catalog_before)

    def test_final_context_allows_headroom_but_enforces_32768(self):
        from megatron.energon import SkipSample
        from data.task_encoder_factory import build_task_encoder
        data = self.encoder(multi=0).data_args
        data.seq_len = 32768
        encoder, _ = build_task_encoder(data, FakeProcessor(), image_token_id=10,
                                       video_token_id=-1, spatial_merge_size=2)
        cooked, _, _ = encoder.make_sample(self.page(0), seed=42)
        cooked.messages[1]["content"][0]["text"] = "x" * 29000
        encoded = encoder.encode_prepared_sample(cooked)
        self.assertGreater(encoded.length, 28672)
        self.assertLessEqual(encoded.length, 32768)
        cooked.messages[1]["content"][0]["text"] = "x" * 33000
        with self.assertRaises(SkipSample):
            encoder.encode_prepared_sample(cooked)

    def test_formats_preserve_canonical_answer(self):
        for output in ("A door opens.", [1, {"bbox": [0, 1, 2, 3]}], {"count": 4}):
            task = {"instruction": "Answer.", "output": output}
            normal = messages_for(task, 1, "normal")[1]["content"][0]["text"]
            self.assertEqual(normal if isinstance(output, str) else json.loads(normal), output)
            as_list = messages_for(task, 1, "list")[1]["content"][0]["text"]
            self.assertEqual(json.loads(as_list), output if isinstance(output, list) else [output])
            messages = messages_for(task, 1, "dictionary")
            (key, value), = json.loads(messages[1]["content"][0]["text"]).items()
            self.assertEqual(value, output)
            self.assertIn(f'"{key}"', messages[0]["content"][-1]["text"])

    def test_rolling_refills_after_two_pages(self):
        # One synthetic TAR/chapter of six pages. Fixed blocks would yield 2,1,2,1.
        pages = [self.page(i, "a.tar") for i in range(6)]
        got = list(self.encoder(multi=1, three=0).inspect_stream(pages))
        self.assertEqual([keys for _, _, keys in got],
                         [["p00", "p01"], ["p02", "p03"], ["p04", "p05"]])

    def test_sampling_targets_and_disabled_formats(self):
        from collections import Counter
        selector = TaskSelector(self.catalog, FakeTokenizer(), seq_len=8192)
        rng = random.Random(7)
        counts = Counter(selector.select(self.docs[:3], rng)[0]["requested_pages"] for _ in range(400))
        for pages, target in [(1, .7), (2, .15), (3, .15)]:
            self.assertAlmostEqual(counts[pages] / 400, target, delta=.07)
        for invalid in [(0., 0., 0.), (.7, .2, .2), (float("nan"), .15, .15)]:
            with self.assertRaises(ValueError):
                TaskSelector(self.catalog, FakeTokenizer(), seq_len=8192, page_probabilities=invalid)
        encoder = self.encoder(multi=0)
        encoder.data_args.comic_format_weights = {"normal": 0., "list": 1., "dictionary": 0.}
        for seed in range(5):
            cooked, task, _ = encoder.make_sample(self.page(0), seed=seed)
            self.assertEqual(task["answer_format"], "list")
            output = task["output"]
            self.assertEqual(json.loads(cooked.messages[1]["content"][0]["text"]),
                             output if isinstance(output, list) else [output])

    def test_task_and_context_weight_controls(self):
        singles = {f for families in self.docs[0]["tasks"]["context_index"].values() for f in families}
        selected_family = sorted(singles)[0]
        cap = next(int(cap) for cap, families in self.docs[0]["tasks"]["context_index"].items()
                   if selected_family in families)
        selector = TaskSelector(self.catalog, FakeTokenizer(), seq_len=28672,
                                page_probabilities=(1, 0, 0),
                                family_weights={f: float(f == selected_family) for f in singles},
                                context_weights={cap: 1.})
        for seed in range(10):
            task, count, _ = selector.select(self.docs[:3], random.Random(seed))
            self.assertEqual(task["family"], selected_family)
            self.assertEqual(task["context_bucket"], cap)
            self.assertEqual(count, 1)

    def test_28672_row_packing_and_format_metadata(self):
        from data.task_encoder_factory import build_task_encoder
        data = self.encoder().data_args
        data.seq_len = 28672
        encoder, _ = build_task_encoder(data, FakeProcessor(), image_token_id=10,
                                       video_token_id=-1, spatial_merge_size=2)
        sample, _, _ = encoder.encode_window([self.page(i) for i in range(3)], 12)
        batch = encoder.pack_selected_samples([sample])
        self.assertEqual(batch["input"].numel(), 28672)
        self.assertEqual(batch["comic_records"][0]["format"], sample.comic["format"])
        self.assertTrue((batch["labels"][sample.length:] == -100).all())

    def test_usage_percentages_are_global_and_survive_resume(self):
        from train.comic_metrics import ComicMetrics

        axes = ["family/detection", "pages/2", "context/20480", "format/list",
                "requested_pages/2", "requested_context/20480"]
        first = {"total": {"examples": 10, **dict.fromkeys(axes, 10)},
                 "window": {"examples": 2, **dict.fromkeys(axes, 2)}}
        second = {"total": {"examples": 90, **dict.fromkeys(axes, 30)},
                  "window": {"examples": 8, **dict.fromkeys(axes, 3)}}
        restored = ComicMetrics()
        restored.load_state_dict(json.loads(json.dumps(first)))
        metrics = ComicMetrics.combine([restored.state_dict(), second])
        for axis in axes:
            self.assertEqual(metrics[f"data/total/{axis}"], 40)
            self.assertEqual(metrics[f"data/percent/{axis}"], 40.)
            self.assertEqual(metrics[f"data/window/{axis}"], 5)
            self.assertEqual(metrics[f"data/window_percent/{axis}"], 50.)
            self.assertEqual(metrics[f"sampling/observed/{axis}"], .5)
        restored.window.clear()
        empty_window = ComicMetrics.combine([restored.state_dict()])
        self.assertEqual(empty_window["data/percent/pages/2"], 100.)
        self.assertEqual(empty_window["data/window_percent/pages/2"], 0.)

    def test_consumed_metrics_and_weighted_validation(self):
        from train.comic_metrics import ComicMetrics, validation_metrics
        encoder = self.encoder(multi=1, three=1)
        encoded, count, _ = encoder.encode_window([self.page(i) for i in range(3)], 42)
        self.assertEqual(count, 3)
        self.assertEqual(encoded.comic["vision_tokens"] + encoded.comic["text_tokens"], encoded.length)
        first = ComicMetrics()
        first.add([encoded.comic], 8192)
        state = json.loads(json.dumps(first.state_dict()))
        restored = ComicMetrics()
        restored.load_state_dict(state)
        self.assertEqual(restored.state_dict(), state)
        metrics = ComicMetrics.combine([state, state])
        self.assertEqual(metrics["data/total/examples"], 2)
        self.assertEqual(metrics["data/total/page_pairs"], 6)
        self.assertEqual(metrics["data/total/tokens"], encoded.length * 2)
        self.assertEqual(metrics["data/total/padding_tokens"], (8192 - encoded.length) * 2)
        stats = validation_metrics([{"family/counting": [10., 5., 3., 1.]},
                                    {"family/counting": [30., 10., 2., 1.]}])
        self.assertAlmostEqual(stats["val/family/counting/loss"], 40/15)
        self.assertAlmostEqual(stats["val/family/counting/teacher_forced_token_accuracy"], 5/15)

    def test_one_two_three_pages_and_fixed_selection(self):
        for pages in (1, 2, 3):
            selector = self.selector(pages)
            a = selector.select(self.docs[:3], random.Random(42))
            b = selector.select(self.docs[:3], random.Random(42))
            self.assertEqual(a, b)
            self.assertEqual(a[1], pages)
            messages = messages_for(a[0], pages)
            self.assertEqual(sum(p["type"] == "image" for p in messages[0]["content"]), pages)
            self.assertEqual(json.loads(messages[1]["content"][0]["text"]), a[0]["output"])

    def test_no_enabled_family_does_not_fall_back_to_disabled_tasks(self):
        from comic_maestro.instructions.multipage import MultiPageResolver

        multi = MultiPageResolver(self.docs[:3], self.catalog,
                                  context_sizer=self.selector().sizer).available()
        singles = {f for families in self.docs[0]["tasks"]["context_index"].values() for f in families}
        selector = self.selector(weights={f: 0 for f in set(multi) | singles})
        with self.assertRaises(NoTask):
            selector.select(self.docs[:3], random.Random(42))

    def test_masks_reference_inputs_and_no_target_leak(self):
        from comic_maestro.instructions.multipage import MultiPageResolver, render_page
        from comic_maestro.instructions.representations import render_references

        resolver = MultiPageResolver(self.docs[:3], self.catalog,
                                     context_sizer=self.selector().sizer)
        task = resolver.resolve("sequence_masked_caption")
        messages = messages_for(task, 3)
        self.assertNotIn(task["output"], json.dumps(messages[0]))
        original = Image.new("RGB", (80, 100), "white")
        self.assertEqual(render_page(original, task, 2).getpixel((40, 50)), (0, 0, 0))
        self.assertEqual(original.getpixel((40, 50)), (255, 255, 255))
        task = {"instruction": "Describe the reference.", "input": {"bbox": [0, 0, 500, 500]},
                "output": "SECRET", "target_boxes": [[500, 500, 1000, 1000]],
                "provenance": {"secret": "DO_NOT_INCLUDE"}}
        prompt = json.dumps(messages_for(task, 1)[0])
        self.assertIn("bbox", prompt)
        self.assertNotIn("SECRET", prompt)
        self.assertNotIn("target_boxes", prompt)
        self.assertNotIn("DO_NOT_INCLUDE", prompt)
        drawn = render_references(original, {"draw": True, "regions": [
            {"bbox": [100, 100, 500, 500], "hex": "#ff0000", "color": "red"}]})
        self.assertNotEqual(drawn.getpixel((8, 10)), original.getpixel((8, 10)))

    def test_encoder_image_order_and_assistant_labels(self):
        from data.comic_encoder import ComicPage
        from data.task_encoder_factory import build_task_encoder
        from megatron.energon.epathlib import EPath
        from megatron.energon.source_info import SourceInfo

        data = Data(comic_paraphrase_probability=0., comic_catalog=str(self.catalog_path), comic_root=str(self.root),
                    seq_len=8192, comic_single_page_probability=0,
                    comic_double_page_probability=0, comic_triple_page_probability=1, comic_log_every=0)
        encoder, _ = build_task_encoder(data, FakeProcessor(), image_token_id=10,
                                       video_token_id=-1, spatial_merge_size=2, split="val")
        page = ComicPage(__key__="p06", __restore_key__=("synthetic", 6),
                         __sources__=(SourceInfo(dataset_path=EPath(str(self.root)), index=6,
                                                 shard_name="v.tar", file_names=("p06.png", "p06.json")),),
                         __subflavors__={"type_dataset": "comics"},
                         document=self.docs[6], image=Image.new("RGB", (80, 100), "white"))
        from dataclasses import replace
        pages = [replace(page, __key__=f"p{i:02d}", document=self.docs[i]) for i in range(6, 9)]
        cooked, task, keys = encoder.make_sample(pages)
        self.assertEqual(keys, ["p06", "p07", "p08"])
        self.assertEqual(cooked.__restore_key__, page.__restore_key__)
        self.assertEqual(len(cooked.__sources__), 3)
        encoded = encoder.encode_prepared_sample(cooked)
        self.assertEqual(encoded.image_grid_thw.shape[0], 3)
        ids = encoded.input_ids.tolist()
        assistant_start = next(i for i in range(len(ids) - 2) if ids[i:i+3] == [1, 2, 3]) + 3
        self.assertTrue((encoded.labels[:assistant_start-1] == -100).all())
        self.assertTrue((encoded.labels[assistant_start-1:-1] != -100).all())

    def test_validation_chunked_loss(self):
        from train.validation import chunked_eval_loss

        torch.manual_seed(1)
        head = torch.nn.Linear(8, 17)
        hidden = torch.randn(24, 8)
        labels = torch.randint(0, 17, (24,))
        labels[:5] = -100
        loss = chunked_eval_loss(hidden, labels, head, 4)
        expected = torch.nn.functional.cross_entropy(head(hidden), labels, ignore_index=-100,
                                                     reduction="sum")
        self.assertTrue(torch.allclose(loss, expected))
        self.assertTrue(all(p.grad is None for p in head.parameters()))
        _, correct = chunked_eval_loss(hidden, labels, head, 4, return_correct=True)
        self.assertEqual(int(correct), int(((head(hidden).argmax(-1) == labels) & (labels != -100)).sum()))

    def test_real_energon_resume_replays_multipage_packed_batches(self):
        from megatron.energon import BaseWebdatasetFactory, WorkerConfig, get_train_dataset, get_savable_loader
        from data.task_encoder_factory import build_task_encoder
        from megatron.energon.errors import reraise_exception

        # Temporary synthetic TARs only. No real dataset access.
        BaseWebdatasetFactory.prepare_dataset(
            self.root, [n for v in self.splits.values() for n in v],
            split_parts_ratio=[("train", 1.)], shuffle_seed=None, workers=1)
        (self.root / ".nv-meta/split.yaml").write_text(
            yaml.safe_dump({"split_parts": self.splits, "exclude": []}))
        (self.root / ".nv-meta/dataset.yaml").write_text(yaml.safe_dump({
            "__module__": "megatron.energon", "__class__": "CrudeWebdataset",
            "subflavors": {"type_dataset": "comics"}}))
        data = Data(comic_paraphrase_probability=0., comic_catalog=str(self.catalog_path), comic_root=str(self.root),
                    seq_len=8192, comic_single_page_probability=.2,
                    comic_double_page_probability=.4, comic_triple_page_probability=.4, comic_log_every=0)

        def loader(workers=0):
            encoder, extra = build_task_encoder(data, FakeProcessor(), image_token_id=10,
                                                video_token_id=-1, spatial_merge_size=2)
            worker = WorkerConfig(rank=0, world_size=1, num_workers=workers, seed_offset=42,
                                  global_error_handler=reraise_exception)
            dataset = get_train_dataset(
                str(self.root), batch_size=1, repeat=True, shuffle_buffer_size=0,
                max_samples_per_sequence=3, packing_buffer_size=3,
                task_encoder=encoder, worker_config=worker)
            return get_savable_loader(dataset), encoder

        for workers in (0, 2):
            with self.subTest(workers=workers):
                first, enc1 = loader(workers)
                iterator = iter(first)
                next(iterator)
                state = first.save_state_rank()
                expected = [next(iterator) for _ in range(3)]
                second, enc2 = loader(workers)
                second.restore_state_rank(state)
                restored = iter(second)
                try:
                    for wanted in expected:
                        got = next(restored)
                        self.assertEqual(wanted.keys(), got.keys())
                        for k in got:
                            if isinstance(got[k], torch.Tensor):
                                self.assertTrue(torch.equal(wanted[k], got[k]), k)
                            else:
                                self.assertEqual(wanted[k], got[k])
                finally:
                    for active in (first, second):
                        if getattr(active, "_iterator", None) is not None:
                            active._iterator._shutdown_workers()

    def test_real_energon_resume_with_adaptive_weights(self):
        """Restored samples replay the weight version recorded in their restore keys."""
        from megatron.energon import BaseWebdatasetFactory, WorkerConfig, get_train_dataset, get_savable_loader
        from data.task_encoder_factory import build_task_encoder
        from data.comic_adaptive import empty_history, save_history
        from megatron.energon.errors import reraise_exception

        BaseWebdatasetFactory.prepare_dataset(
            self.root, [n for v in self.splits.values() for n in v],
            split_parts_ratio=[("train", 1.)], shuffle_seed=None, workers=1)
        (self.root / ".nv-meta/split.yaml").write_text(
            yaml.safe_dump({"split_parts": self.splits, "exclude": []}))
        (self.root / ".nv-meta/dataset.yaml").write_text(yaml.safe_dump({
            "__module__": "megatron.energon", "__class__": "CrudeWebdataset",
            "subflavors": {"type_dataset": "comics"}}))
        weights = self.root / "adaptive.json"
        history = empty_history()
        families = sorted({f for d in self.docs for fams in d["tasks"]["context_index"].values() for f in fams})
        # Version 1 strongly favours one family, so a wrong version changes the batches.
        history["versions"].append({"version": 1, "step": 100, "multipliers": {families[0]: 50.0}})
        save_history(weights, history)
        data = Data(comic_paraphrase_probability=0., comic_catalog=str(self.catalog_path), comic_root=str(self.root),
                    seq_len=8192, comic_single_page_probability=1., comic_double_page_probability=0.,
                    comic_triple_page_probability=0., comic_log_every=0,
                    comic_adaptive_family_weights=True, comic_adaptive_weights_file=str(weights))

        def loader():
            encoder, _ = build_task_encoder(data, FakeProcessor(), image_token_id=10,
                                            video_token_id=-1, spatial_merge_size=2)
            worker = WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=42,
                                  global_error_handler=reraise_exception)
            dataset = get_train_dataset(
                str(self.root), batch_size=1, repeat=True, shuffle_buffer_size=0,
                max_samples_per_sequence=3, packing_buffer_size=3, task_encoder=encoder, worker_config=worker)
            return get_savable_loader(dataset), encoder

        first, encoder = loader()
        iterator = iter(first)
        next(iterator)
        self.assertEqual(encoder.last_weights_version, 1)
        state = first.save_state_rank()
        expected = [next(iterator) for _ in range(3)]
        second, _ = loader()
        second.restore_state_rank(state)
        restored = iter(second)
        for wanted in expected:
            got = next(restored)
            for k in got:
                if isinstance(got[k], torch.Tensor):
                    self.assertTrue(torch.equal(wanted[k], got[k]), k)
                else:
                    self.assertEqual(wanted[k], got[k])
        # Replay uses the recorded version, not the newest one.
        pages = [self.page(i) for i in range(1)]
        sample, _, _ = encoder.encode_window(pages, 7, weights_version=1)
        history["versions"].append({"version": 2, "step": 200, "multipliers": {families[0]: 0.02}})
        save_history(weights, history)
        encoder._adaptive._checked = 0.0
        replay, _, _ = encoder.encode_window(pages, 7, weights_version=1)
        self.assertEqual(encoder.last_weights_version, 1)
        self.assertTrue(torch.equal(sample.input_ids, replay.input_ids))
        newest, _, _ = encoder.encode_window(pages, 7)
        self.assertEqual(encoder.last_weights_version, 2)

    def test_resume_contract_rejects_sampling_changes(self):
        from data.comic_contract import contract, validate_contract
        from train.config import Training

        data = Data(comic_paraphrase_probability=0., comic_root=str(self.root),
                    comic_catalog=str(self.catalog_path), seq_len=8192)
        training = Training(chat_template="assets/chat_template_sft.jinja")
        expected = contract(data, training, 1)
        path = self.root / "contract.json"
        path.write_text(json.dumps(expected))
        validate_contract(path, expected)
        data.comic_single_page_probability = .6
        data.comic_double_page_probability = .25
        with self.assertRaisesRegex(ValueError, "contract changed"):
            validate_contract(path, contract(data, training, 1))

    def test_debug_config_fields_and_selection_policy(self):
        import tomllib
        from dataclasses import fields
        from train.config import Config

        raw = tomllib.loads(Path("configs/local/comic_qwen3_5_2b.toml").read_text())
        config = Config()
        for section, values in raw.items():
            cls = type(getattr(config, section))
            self.assertFalse(set(values) - {f.name for f in fields(cls)})
            setattr(config, section, cls(**values))
        self.assertTrue(config.model.use_model_dir_config)
        self.assertFalse(config.training.random_init)
        self.assertEqual(config.data.comic_single_page_probability, .7)
        self.assertEqual(config.data.seq_len, 32768)
        self.assertEqual(config.training.data_parallel, "ddp")
        self.assertEqual(config.data.comic_context_weights, {4096: .1, 8192: .45, 12288: .25, 20480: .1, 28672: .1})
        TaskSelector(self.catalog, FakeTokenizer(), seq_len=config.data.seq_len,
                     context_weights=config.data.comic_context_weights,
                     family_weights=config.data.comic_family_weights)

    def test_data_only_wheel_imports_without_inference_package(self):
        import os
        import subprocess
        import sys
        import zipfile
        import shutil
        import comic_maestro
        from utils.package_comic_data import build

        source = self.root / "wheel_source"
        shutil.copytree(Path(comic_maestro.__file__).resolve().parent,
                        source / "src/comic_maestro",
                        ignore=shutil.ignore_patterns("__pycache__"))
        wheel = build(source, self.root / "wheel")
        target = self.root / "wheel_import"
        with zipfile.ZipFile(wheel) as archive:
            self.assertIn("comic_maestro/instructions/question_templates.json", archive.namelist())
            self.assertFalse(any("backends/" in name for name in archive.namelist()))
            archive.extractall(target)
        env = {**os.environ, "PYTHONPATH": str(target)}
        result = subprocess.run(
            [sys.executable, "-c", "from comic_maestro.instructions.compact import TaskCatalog; "
             "from comic_maestro.instructions.multipage import MultiPageResolver; print('OK')"],
            cwd=target, env=env, text=True, capture_output=True, check=True)
        self.assertEqual(result.stdout.strip(), "OK")

    def test_validation_loader_is_repeatable(self):
        from megatron.energon import BaseWebdatasetFactory, WorkerConfig, get_val_dataset, get_loader
        from megatron.energon.errors import reraise_exception
        from data.task_encoder_factory import build_task_encoder

        if not (self.root / ".nv-meta/.info.json").exists():
            BaseWebdatasetFactory.prepare_dataset(
                self.root, [n for v in self.splits.values() for n in v],
                split_parts_ratio=[("train", 1.)], shuffle_seed=None, workers=1)
            (self.root / ".nv-meta/split.yaml").write_text(
                yaml.safe_dump({"split_parts": self.splits, "exclude": []}))
            (self.root / ".nv-meta/dataset.yaml").write_text(yaml.safe_dump({
                "__module__": "megatron.energon", "__class__": "CrudeWebdataset",
                "subflavors": {"type_dataset": "comics"}}))
        outputs = []
        for _ in range(2):
            data = Data(comic_paraphrase_probability=0., comic_catalog=str(self.catalog_path), comic_root=str(self.root),
                        seq_len=8192, comic_single_page_probability=0,
                        comic_double_page_probability=0, comic_triple_page_probability=1, comic_log_every=0)
            encoder, _ = build_task_encoder(data, FakeProcessor(), image_token_id=10,
                                            video_token_id=-1, spatial_merge_size=2, split="val")
            dataset = get_val_dataset(
                str(self.root), split_part="val", batch_size=1, packing_buffer_size=1,
                worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=1234,
                                           global_error_handler=reraise_exception),
                task_encoder=encoder)
            outputs.append(list(get_loader(dataset)))
        self.assertEqual(len(outputs[0]), 1)
        for a, b in zip(*outputs):
            for key in ("input", "labels", "positions", "grid_thw"):
                self.assertTrue(torch.equal(a[key], b[key]), key)


if __name__ == "__main__":
    unittest.main()
