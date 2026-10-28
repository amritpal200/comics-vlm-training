"""Data v2 (docs/COMIC_DATA_V2.md): multi-turn samples, per-turn loss weights, hierarchical
sampling, grounded counting, page graphs, phase state, contract compatibility.
CPU only, synthetic pages (fixture from test_comic_training).

    python -m pytest -q models/tests/test_comic_data_v2.py
"""
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

import torch
import yaml

from models.tests.test_comic_training import FakeProcessor, fixture
from train.config import Data


def page_structure():
    return {
        "panels": [{"index": 0, "bbox": [0, 0, 500, 1000]}, {"index": 1, "bbox": [500, 0, 1000, 1000]}],
        "characters": [{"index": 0, "bbox": [600, 100, 700, 300], "identity_cluster": 0},
                       {"index": 1, "bbox": [100, 100, 200, 300], "identity_cluster": 1},
                       {"index": 2, "bbox": [100, 500, 200, 700], "identity_cluster": 0}],
        "texts": [{"index": 0, "bbox": [50, 50, 150, 90]}, {"index": 1, "bbox": [550, 50, 650, 90]}],
        "tails": [{"index": 0, "bbox": [90, 90, 100, 100]}],
        "text_links": {"characters": [[0, 1], [1, 0]], "tails": [[0, 0]]},
        "reading_order": {"panels": [1, 0], "texts": [1, 0]},
    }


class PackedStub:
    def __init__(self, labels):
        self.labels = torch.tensor(labels)
        self.length = len(labels)
        self.input_ids = torch.arange(self.length)
        self.positions = torch.arange(self.length)
        self.mrope_positions = torch.arange(self.length).unsqueeze(-1).expand(-1, 3)
        self.pixel_values = None
        self.image_grid_thw = None


class LossWeightTests(unittest.TestCase):
    def pack(self, samples, row=32):
        from data.energon_dataloader import PackedBatchEncoder
        encoder = object.__new__(PackedBatchEncoder)
        encoder.rows, encoder.row_length = 2, row
        encoder.tokenizer = type("T", (), {"pad_token_id": 0})()
        return PackedBatchEncoder.pack_selected_samples(encoder, samples)

    def test_runs(self):
        from data.energon_dataloader import supervised_runs
        self.assertEqual(supervised_runs(torch.tensor([0., 1, 1, 0, 1, 0, 1, 1, 1])), [(1, 3), (4, 5), (6, 9)])
        self.assertEqual(supervised_runs(torch.tensor([0., 0])), [])
        self.assertEqual(supervised_runs(torch.tensor([1., 1])), [(0, 2)])

    def test_each_turn_is_one_example(self):
        x = -100
        single = PackedStub([x, x, 7, 7, 7, 7, x])                 # one answer of 4 tokens
        multi = PackedStub([x, 5, 5, x, x, 6, 6, 6, 6, 6, 6, 6, 6, 6, x])  # turns of 2 and 9 tokens
        batch = self.pack([single, multi])
        w, ws = batch["loss_weights"], batch["loss_weights_sqrt"]
        self.assertEqual(batch["num_examples"], 3)
        self.assertAlmostEqual(float(w.sum()), 3.0, places=5)
        self.assertAlmostEqual(float(w[2:6].sum()), 1.0, places=5)          # single turn: as before
        self.assertAlmostEqual(float(ws[2:6].sum()), 2.0, places=5)         # sqrt(4)
        start = single.length
        self.assertAlmostEqual(float(ws[start + 1:start + 3].sum()), math.sqrt(2), places=5)
        self.assertAlmostEqual(float(ws[start + 5:start + 14].sum()), 3.0, places=5)
        self.assertAlmostEqual(batch["loss_norm_sqrt"], 2 + math.sqrt(2) + 3, places=5)


class HelperTests(unittest.TestCase):
    def test_categories(self):
        from data.comic_sampling import category_of, is_whole_page
        self.assertEqual(category_of("panels"), "panels")
        self.assertEqual(category_of("character appearances 1–3, sorted by box top edge"), "characters")
        self.assertEqual(category_of("text regions"), "texts")
        self.assertEqual(category_of("texts"), "texts")
        self.assertEqual(category_of("speech-bubble tails"), "tails")
        self.assertEqual(category_of(None), "identities")
        self.assertTrue(is_whole_page("panels"))
        self.assertFalse(is_whole_page("panels 1–3, sorted by box top edge"))

    def test_no_leakage_between_turns(self):
        from data.comic_sampling import conflicts, task_topics
        detect_tails = {"family": "detection", "category": "tails"}
        count_tails = {"family": "counting", "category": "tails"}
        count_panels = {"family": "counting", "category": "panels"}
        used = task_topics(detect_tails)
        self.assertTrue(conflicts(count_tails, used))
        self.assertFalse(conflicts(count_panels, used))
        self.assertTrue(conflicts({"family": "page_structure"}, used))
        self.assertTrue(conflicts({"family": "transcription"}, task_topics({"family": "ocr"})))
        self.assertTrue(conflicts({"family": "speaker_pairs"}, task_topics({"family": "graph_speaker"})))
        self.assertTrue(conflicts({"family": "detection_multi", "categories": ["tails", "panels"]}, used))

    def test_modifies_image(self):
        from data.comic_sampling import modifies_image
        self.assertTrue(modifies_image({"render": {"draw": True}}))
        self.assertTrue(modifies_image({"render": {"mask_regions": [{"bbox": [0, 0, 1, 1]}]}}))
        self.assertTrue(modifies_image({"render": {}, "image_labels": ["Page:", "Crop:"]}))
        self.assertFalse(modifies_image({"render": {"draw": False, "regions": []}}))

    def test_grounded_count(self):
        from data.comic_variants import grounded_count
        task = {"family": "counting", "instruction": "How many panels are on this page?", "input": {}, "output": 2}
        out = grounded_count(task, page_structure(), "panels", random.Random(0))
        self.assertEqual(out["family"], "counting_grounded")
        self.assertEqual(out["output"]["count"], 2)
        self.assertEqual(len(out["output"]["boxes"]), 2)
        self.assertIsNone(grounded_count({**task, "output": 3}, page_structure(), "panels", random.Random(0)))
        self.assertIsNone(grounded_count(task, page_structure(), "identities", random.Random(0)))

    def test_graph_relations(self):
        from data.comic_variants import graph_relations
        s = page_structure()
        speaker = graph_relations(s, "speaker_links", random.Random(0))["output"]
        # texts in reading order (text 1 first), characters by panel reading order (panel 1 first)
        self.assertEqual([n["bbox"] for n in speaker["texts"]], [s["texts"][1]["bbox"], s["texts"][0]["bbox"]])
        self.assertEqual(speaker["characters"][0]["bbox"], s["characters"][0]["bbox"])
        ids = {tuple(n["bbox"]): n["id"] for n in speaker["characters"]}
        tids = {tuple(n["bbox"]): n["id"] for n in speaker["texts"]}
        expected = sorted([[tids[tuple(s["texts"][t]["bbox"])], ids[tuple(s["characters"][c]["bbox"])]]
                           for t, c in s["text_links"]["characters"]])
        self.assertEqual(speaker["speaker_links"], expected)
        groups = graph_relations(s, "character_identity", random.Random(0))["output"]
        self.assertEqual(sorted(len(g) for g in groups["groups"]), [1, 2])
        tail = graph_relations(s, "tail_links", random.Random(0))["output"]
        self.assertEqual(tail["tail_links"], [[2, 1]])  # text 0 is second in reading order
        self.assertIsNone(graph_relations({**s, "tails": []}, "tail_links", random.Random(0)))

    def test_phase_versions(self):
        from data.comic_adaptive import AdaptiveWeights, empty_history, save_history, set_phase
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            history = empty_history()
            self.assertTrue(set_phase(history, "late", 500))
            self.assertFalse(set_phase(history, "late", 600))
            save_history(path, history)
            reader = AdaptiveWeights(path, interval=0)
            self.assertEqual(reader.latest(), 1)
            self.assertEqual(reader.phase(0), "main")
            self.assertEqual(reader.phase(1), "late")


class CoordinateFormatTests(unittest.TestCase):
    def render(self, output, family, fmt, answer_format="normal"):
        from data.comic_formats import render_answer
        return render_answer(output, answer_format, random.Random(0), family, fmt)[1]

    def test_default_is_unchanged(self):
        out = [[123.5, 4.5, 789.5, 999.5]]
        self.assertEqual(self.render(out, "detection", ""), json.dumps(out))

    def test_integer_rounds_only_box_coordinates(self):
        self.assertEqual(self.render([[123.5, 4.4, 789.5, 999.6]], "detection", "integer"), "[[124, 4, 790, 1000]]")
        # IDs, counts and page numbers that look like boxes stay as they are
        self.assertEqual(self.render([2, 0, 1, 3], "reading_order", "integer"), "[2, 0, 1, 3]")
        self.assertEqual(self.render([2, 1, 5, 4], "sequence_page_counts", "tokens"), "[2, 1, 5, 4]")
        nav = self.render({"page": 3, "bbox": [92.5, 68.5, 924.5, 277.5]}, "sequence_navigation", "integer")
        self.assertEqual(json.loads(nav), {"page": 3, "bbox": [93, 69, 925, 278]})
        graph = {"texts": [{"id": 1, "bbox": [1.5, 2.5, 3.5, 4.5]}], "characters": [{"id": 1, "bbox": [5.5, 6, 7, 8]}],
                 "speaker_links": [[1, 1]]}
        self.assertEqual(json.loads(self.render(graph, "graph_speaker", "integer"))["speaker_links"], [[1, 1]])
        grounded = json.loads(self.render({"boxes": [[0.5, 1.5, 2.5, 3.5]], "count": 1}, "counting_grounded", "integer"))
        self.assertEqual(grounded, {"boxes": [[1, 2, 3, 4]], "count": 1})
        multi = json.loads(self.render({"panels": [[0.5, 0.5, 9.5, 9.5]], "tails": []}, "detection_multi", "integer"))
        self.assertEqual(multi, {"panels": [[1, 1, 10, 10]], "tails": []})
        self.assertEqual(self.render([[1, 2], [3, 4]], "speaker_pairs", "tokens"), "[[1, 2], [3, 4]]")

    def test_tokens_in_every_answer_format(self):
        out = [[123.5, 4.5, 789.5, 999.5]]
        for answer_format in ("normal", "list", "dictionary", "structured"):
            for seed in range(6):
                from data.comic_formats import render_answer
                text = render_answer(out, answer_format, random.Random(seed), "detection", "tokens")[1]
                for token in ("<c124>", "<c5>", "<c790>", "<c1000>"):
                    self.assertIn(token, text, (answer_format, text))
                self.assertNotIn("123.5", text)
        groups = self.render([[[1.5, 2.5, 3.5, 4.5]], [[5, 6, 7, 8]]], "character_identity", "tokens")
        self.assertEqual(groups, "[[[<c2>, <c3>, <c4>, <c5>]], [[<c5>, <c6>, <c7>, <c8>]]]")

    def test_policy_unchanged_when_off(self):
        from data.comic_validation import encoding_policy
        stub = type("E", (), {})()
        stub.tokenizer = type("T", (), {"get_vocab": lambda self: {"a": 1}})()
        stub.row_length, stub.image_token_id = 8192, 10
        stub.data_args = Data(comic_coordinate_format="")
        self.assertNotIn("coordinate_format", encoding_policy(stub))
        stub.data_args = Data(comic_coordinate_format="integer")
        self.assertEqual(encoding_policy(stub)["coordinate_format"], "integer")


class SyntheticDataTests(unittest.TestCase):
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

    def data(self, **kw):
        base = dict(comic_paraphrase_probability=0., comic_catalog=str(self.catalog_path), comic_root=str(self.root),
                    seq_len=8192, comic_single_page_probability=1., comic_double_page_probability=0.,
                    comic_triple_page_probability=0., comic_log_every=0)
        return Data(**{**base, **kw})

    def encoder(self, data):
        from data.task_encoder_factory import build_task_encoder
        return build_task_encoder(data, FakeProcessor(), image_token_id=10, video_token_id=-1,
                                  spatial_merge_size=2)[0]

    def page(self, i):
        from data.comic_encoder import ComicPage
        from megatron.energon.epathlib import EPath
        from megatron.energon.source_info import SourceInfo
        from PIL import Image
        shard = "a.tar" if i < 3 else "b.tar"
        return ComicPage(__key__=f"p{i:02d}", __restore_key__=("synthetic", i),
                         __sources__=(SourceInfo(dataset_path=EPath(str(self.root)), index=i,
                                                 shard_name=shard, file_names=()),),
                         __subflavors__={"type_dataset": "comics"},
                         document=self.docs[i], image=Image.new("RGB", (80, 100), "white"))

    def test_multi_turn_samples_share_an_unmodified_image(self):
        from data.comic_sampling import conflicts, task_topics
        enc = self.encoder(self.data(comic_turns_weights={4: 1.0}, comic_hierarchical_sampling=True))
        saw_multi = False
        for seed in range(30):
            cooked, task, keys = enc.make_sample([self.page(0)], seed=seed)
            assistants = [m for m in cooked.messages if m["role"] == "assistant"]
            images = [c for m in cooked.messages for c in m["content"] if c["type"] == "image"]
            self.assertEqual(len(images), 1)                        # images only in the first turn
            self.assertEqual(len(task["turn_summary"]), len(assistants))
            saw_multi |= len(assistants) > 1
            families = [s[0] for s in task["turn_summary"]]
            self.assertNotIn("panel_masked_caption", families)
            encoded = enc.encode_prepared_sample(cooked)
            batch = enc.pack_selected_samples([encoded])
            self.assertEqual(batch["num_examples"], len(assistants))
        self.assertTrue(saw_multi)

    def test_turns_never_share_a_topic(self):
        from data.comic_sampling import conflicts, task_topics
        enc = self.encoder(self.data(comic_turns_weights={6: 1.0}))
        enc._resources()
        for seed in range(30):
            rng = random.Random(seed)
            first, count, _ = enc._selector.select([self.docs[0]], rng, allow_drawn=False)
            tasks = enc.extra_turns([self.docs[0]], first, count, 6, rng)
            used = set()
            for t in tasks:
                self.assertFalse(conflicts(t, used), (t["family"], used))
                used |= task_topics(t)

    def test_default_single_turn_unchanged_by_v2_code(self):
        """Defaults: no turn summary beyond one entry, one example per sample."""
        enc = self.encoder(self.data())
        cooked, task, keys = enc.make_sample([self.page(0)], seed=3)
        self.assertEqual(len([m for m in cooked.messages if m["role"] == "assistant"]), 1)
        self.assertEqual(len(task["turn_summary"]), 1)

    def test_hierarchical_uses_only_grouped_families(self):
        from data.comic_sampling import SINGLE_GROUPS
        enc = self.encoder(self.data(comic_hierarchical_sampling=True, comic_drawn_references=False))
        enc._resources()
        grouped = {f for fams in SINGLE_GROUPS.values() for f in fams}
        variants = {"detection_multi", "identity_pairs", "speaker_pairs", "tail_pairs", "counting_grounded",
                    "graph_speaker", "graph_tail", "graph_groups"}
        for seed in range(80):
            task, count, _ = enc._selector.select(self.docs[:1], random.Random(seed))
            self.assertIn(task["family"], grouped | variants)
            self.assertFalse((task.get("render") or {}).get("draw"))
            self.assertIn(task["skill_group"], SINGLE_GROUPS)

    def test_sparse_pages_skip_detection_and_favor_captions(self):
        from data.comic_sampling import CAPTION_FAMILIES, panel_count
        self.assertTrue(all(panel_count(d) <= 2 for d in self.docs))  # fixture pages have 1 panel
        for hierarchical in (False, True):
            counts = {}
            for panels in (0, 2):
                enc = self.encoder(self.data(comic_sparse_page_panels=panels, comic_hierarchical_sampling=hierarchical,
                                             comic_multi_detection_probability=0.))
                enc._resources()
                families = [enc._selector.select(self.docs[:1], random.Random(seed))[0]["family"] for seed in range(150)]
                counts[panels] = families
            self.assertIn("detection", counts[0], hierarchical)
            self.assertNotIn("detection", counts[2], hierarchical)
            captions = lambda fams: sum(f in CAPTION_FAMILIES for f in fams)
            self.assertGreater(captions(counts[2]), captions(counts[0]), hierarchical)
        enc = self.encoder(self.data(comic_sparse_page_panels=2))
        enc._resources()
        self.assertIsNone(enc._selector.chain(self.docs[0], random.Random(0)))

    def test_contract_keeps_old_checkpoints_resumable(self):
        from data.comic_contract import contract
        from train.config import Training
        training = Training(chat_template="assets/chat_template_sft.jinja")
        default = contract(self.data(), training, 1)["settings"]
        for key in ("comic_turns_weights", "comic_hierarchical_sampling", "comic_drawn_references"):
            self.assertNotIn(key, default)
        # Runs from before the new base settings resume with them pinned to the old values.
        old = contract(self.data(comic_coordinate_format="", comic_sparse_page_panels=0), training, 1)["settings"]
        self.assertNotIn("comic_coordinate_format", old)
        self.assertNotIn("comic_sparse_page_panels", old)
        changed = contract(self.data(comic_turns_weights={2: 1.0}), training, 1)["settings"]
        self.assertIn("comic_turns_weights", changed)

    def test_resume_replays_multi_turn_hierarchical_batches_with_phase(self):
        from megatron.energon import BaseWebdatasetFactory, WorkerConfig, get_train_dataset, get_savable_loader
        from megatron.energon.errors import reraise_exception
        from data.task_encoder_factory import build_task_encoder
        from data.comic_adaptive import empty_history, save_history, set_phase

        BaseWebdatasetFactory.prepare_dataset(
            self.root, [n for v in self.splits.values() for n in v],
            split_parts_ratio=[("train", 1.)], shuffle_seed=None, workers=1)
        (self.root / ".nv-meta/split.yaml").write_text(yaml.safe_dump({"split_parts": self.splits, "exclude": []}))
        (self.root / ".nv-meta/dataset.yaml").write_text(yaml.safe_dump({
            "__module__": "megatron.energon", "__class__": "CrudeWebdataset",
            "subflavors": {"type_dataset": "comics"}}))
        state = self.root / "sampling_state.json"
        history = empty_history()
        set_phase(history, "late", 10)
        save_history(state, history)
        data = self.data(comic_turns_weights={1: .3, 3: .7}, comic_hierarchical_sampling=True,
                         comic_density_multiplier=True, comic_count_with_boxes_probability=.5,
                         comic_graph_relations_probability=.5, comic_chain_probability=.3,
                         comic_single_page_probability=.6, comic_double_page_probability=.4,
                         comic_adaptive_weights_file=str(state))

        def loader():
            encoder, _ = build_task_encoder(data, FakeProcessor(), image_token_id=10,
                                            video_token_id=-1, spatial_merge_size=2)
            worker = WorkerConfig(rank=0, world_size=1, num_workers=0, seed_offset=42,
                                  global_error_handler=reraise_exception)
            dataset = get_train_dataset(str(self.root), batch_size=1, repeat=True, shuffle_buffer_size=0,
                                        max_samples_per_sequence=3, packing_buffer_size=3,
                                        task_encoder=encoder, worker_config=worker)
            return get_savable_loader(dataset), encoder

        first, encoder = loader()
        iterator = iter(first)
        next(iterator)
        self.assertEqual(encoder._selector.phase, "late")
        saved = first.save_state_rank()
        expected = [next(iterator) for _ in range(3)]
        second, _ = loader()
        second.restore_state_rank(saved)
        restored = iter(second)
        for wanted in expected:
            got = next(restored)
            for k in got:
                if isinstance(got[k], torch.Tensor):
                    self.assertTrue(torch.equal(wanted[k], got[k]), k)
                else:
                    self.assertEqual(wanted[k], got[k])


if __name__ == "__main__":
    unittest.main()
