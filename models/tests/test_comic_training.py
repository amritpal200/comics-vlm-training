"""CPU synthetic integration tests. No model download or production data.

    python -m unittest discover -s models/tests -p test_comic_training.py -v
"""
from contextlib import closing
import json
from pathlib import Path
import random
import tarfile
import tempfile
import unittest

import torch
import yaml
from PIL import Image

from data.comic_index import ComicIndex, build_index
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
    splits = {"train": ["a.tar", "b.tar"], "val": ["v.tar"], "test": ["t.tar"]}
    for name, indices in [("a.tar", range(3)), ("b.tar", range(3, 6)),
                          ("v.tar", range(6, 9)), ("t.tar", range(9, 12))]:
        with tarfile.open(root / name, "w") as archive:
            for i in indices:
                for ext in (("png", "jpg", "webp")[i % 3], "json"):
                    path = pages / f"p{i:02d}.{ext}"
                    archive.add(path, arcname=path.name)
    (root / ".nv-meta").mkdir()
    (root / ".nv-meta/split.yaml").write_text(yaml.safe_dump({"split_parts": splits, "exclude": []}))
    catalog = pages / "task_catalog.json"
    index = root / "sequences.sqlite"
    build_index(root, index, catalog)
    return pages, splits, catalog, index


class ComicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from comic_maestro.instructions.compact import TaskCatalog

        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.pages, cls.splits, cls.catalog_path, cls.index_path = fixture(cls.root)
        cls.catalog = TaskCatalog.load(cls.catalog_path)
        cls.docs = [json.loads((cls.pages / f"p{i:02d}.json").read_text()) for i in range(12)]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def index(self):
        return ComicIndex(self.root, self.index_path, self.catalog.sha256)

    def selector(self, pages=3, weights=None):
        return TaskSelector(self.catalog, FakeTokenizer(), seq_len=8192,
                            multi_probability=0 if pages == 1 else 1,
                            three_probability=1 if pages == 3 else 0,
                            family_weights=weights)

    def test_windows_cross_shards_but_not_splits(self):
        index = self.index()
        try:
            self.assertEqual([r["key"] for r in index.window("p02", "train")],
                             ["p02", "p03", "p04"])
            self.assertEqual(len(index.window("p08", "val")), 1)
            with self.assertRaisesRegex(ValueError, "not indexed"):
                index.window("p06", "train")
            self.assertEqual(index.image(index.window("p00", "train")[0]).size, (80, 100))
        finally:
            index.close()

    def test_catalog_mismatch_is_fatal(self):
        with self.assertRaisesRegex(ValueError, "mismatch"):
            ComicIndex(self.root, self.index_path, "wrong")

    def test_index_rejects_image_checksum_mismatch(self):
        import io

        root = self.root / "bad_image"
        (root / ".nv-meta").mkdir(parents=True)
        (root / ".nv-meta/split.yaml").write_text(
            yaml.safe_dump({"split_parts": {"train": ["bad.tar"]}, "exclude": []}))
        document = json.loads(json.dumps(self.docs[0]))
        document["tasks"]["metadata"]["image_sha256"] = "0" * 64
        with tarfile.open(root / "bad.tar", "w") as archive:
            archive.add(self.pages / "p00.png", arcname="p00.png")
            payload = json.dumps(document).encode()
            member = tarfile.TarInfo("p00.json")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
        with self.assertRaisesRegex(ValueError, "image checksum mismatch"):
            build_index(root, root / "index.sqlite", self.catalog_path)
        self.assertFalse((root / "index.sqlite").exists())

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

    def test_gap_and_duplicate_positions_stop_windows(self):
        import sqlite3
        import shutil

        path = self.root / "altered.sqlite"
        shutil.copy2(self.index_path, path)
        with closing(sqlite3.connect(path)) as db:
            db.execute("UPDATE pages SET position=99 WHERE key='p01'")
            db.commit()
        index = ComicIndex(self.root, path, self.catalog.sha256)
        self.assertEqual(len(index.window("p00", "train")), 1)
        index.close()
        with closing(sqlite3.connect(path)) as db:
            db.execute("UPDATE pages SET position=1 WHERE key='p01'")
            db.commit()
        index = ComicIndex(self.root, path, self.catalog.sha256)
        self.assertEqual(len(index.window("p00", "train")), 1)
        index.close()

    def test_encoder_image_order_and_assistant_labels(self):
        from data.comic_encoder import ComicPage
        from data.task_encoder_factory import build_task_encoder
        from megatron.energon.epathlib import EPath
        from megatron.energon.source_info import SourceInfo

        data = Data(comic_catalog=str(self.catalog_path), comic_root=str(self.root),
                    comic_index=str(self.index_path), seq_len=8192, comic_multi_probability=1,
                    comic_three_probability=1, comic_log_every=0)
        encoder, _ = build_task_encoder(data, FakeProcessor(), image_token_id=10,
                                       video_token_id=-1, spatial_merge_size=2, split="val")
        page = ComicPage(__key__="p06", __restore_key__=("synthetic", 6),
                         __sources__=(SourceInfo(dataset_path=EPath(str(self.root)), index=6,
                                                 shard_name="v.tar", file_names=("p06.png", "p06.json")),),
                         __subflavors__={"type_dataset": "comics"},
                         document=self.docs[6], image=Image.new("RGB", (80, 100), "white"))
        cooked, task, keys = encoder.make_sample(page)
        self.assertEqual(keys, ["p06", "p07", "p08"])
        self.assertEqual(cooked.__restore_key__, page.__restore_key__)
        self.assertEqual(len(cooked.__sources__), 3)
        encoded = encoder.encode_prepared_sample(cooked)
        self.assertEqual(encoded.image_grid_thw.shape[0], 3)
        ids = encoded.input_ids.tolist()
        assistant_start = next(i for i in range(len(ids) - 2) if ids[i:i+3] == [1, 2, 3]) + 3
        self.assertTrue((encoded.labels[:assistant_start-1] == -100).all())
        self.assertTrue((encoded.labels[assistant_start-1:-1] != -100).all())
        encoder._index.close()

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
        data = Data(comic_catalog=str(self.catalog_path), comic_root=str(self.root),
                    comic_index=str(self.index_path), seq_len=8192, comic_multi_probability=.8,
                    comic_three_probability=.5, comic_log_every=0)

        def loader(workers=0):
            encoder, extra = build_task_encoder(data, FakeProcessor(), image_token_id=10,
                                                video_token_id=-1, spatial_merge_size=2)
            worker = WorkerConfig(rank=0, world_size=1, num_workers=workers, seed_offset=42,
                                  global_error_handler=reraise_exception)
            dataset = get_train_dataset(
                str(self.root), batch_size=1, repeat=True, shuffle_buffer_size=4,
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
                    for enc in (enc1, enc2):
                        if enc._index is not None:
                            enc._index.close()

    def test_resume_contract_rejects_sampling_changes(self):
        from data.comic_contract import contract, validate_contract
        from train.config import Training

        data = Data(comic_root=str(self.root), comic_index=str(self.index_path),
                    comic_catalog=str(self.catalog_path), seq_len=8192)
        training = Training(chat_template="assets/chat_template_sft.jinja")
        expected = contract(data, training, 1)
        path = self.root / "contract.json"
        path.write_text(json.dumps(expected))
        validate_contract(path, expected)
        data.comic_multi_probability = .9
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
        self.assertGreater(config.data.comic_multi_probability, 0)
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
            data = Data(comic_catalog=str(self.catalog_path), comic_root=str(self.root),
                        comic_index=str(self.index_path), seq_len=8192, comic_multi_probability=1,
                        comic_three_probability=1, comic_log_every=0)
            encoder, _ = build_task_encoder(data, FakeProcessor(), image_token_id=10,
                                            video_token_id=-1, spatial_merge_size=2, split="val")
            dataset = get_val_dataset(
                str(self.root), split_part="val", batch_size=1, packing_buffer_size=1,
                worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=1234,
                                           global_error_handler=reraise_exception),
                task_encoder=encoder)
            outputs.append(list(get_loader(dataset)))
            encoder._index.close()
        self.assertEqual(len(outputs[0]), 3)
        for a, b in zip(*outputs):
            for key in ("input", "labels", "positions", "grid_thw"):
                self.assertTrue(torch.equal(a[key], b[key]), key)


if __name__ == "__main__":
    unittest.main()
