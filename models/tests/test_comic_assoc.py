"""e04 associations (data/comic_assoc.py, Code_trainVLM/sft/d_assoc.md "Tests"). CPU,
synthetic page structures; the token-weight test uses the local processor when present.

    python -m pytest -q models/tests/test_comic_assoc.py
"""
from collections import Counter
import json
from pathlib import Path
import random
import unittest

from data.comic_assoc import (INLINE_FAMILIES, _NAMES, assoc_graph, box_pairs, inline_graph, link_spans)
from data.comic_formats import format_coordinates
from data.comic_sampling import conflicts, task_topics

MODEL = Path("/data/151-3/comics/models/comic-qwen3.5-2b-3pass-step2393")


def box(x, y, w=40, h=40):
    return [x + .5, y + .5, x + w + .5, y + h + .5]


def page(tails=True, links=True, clusters=(0, 1, 0)):
    """Two panels; characters 0..2, texts 0..3 (text 3 narration), tails 0..1 (tail 0 shared)."""
    structure = {
        "panels": [{"index": 0, "bbox": [0, 0, 500, 400]}, {"index": 1, "bbox": [0, 400, 500, 900]}],
        "characters": [{"index": i, "bbox": b, "identity_cluster": c}
                       for i, (b, c) in enumerate(zip([box(300, 100), box(50, 120), box(200, 600)], clusters))],
        "texts": [{"index": 0, "bbox": box(400, 10)}, {"index": 1, "bbox": box(100, 20)},
                  {"index": 2, "bbox": box(300, 450)}, {"index": 3, "bbox": box(10, 850)}],
        "tails": [{"index": 0, "bbox": box(350, 60, 10, 10)}, {"index": 1, "bbox": box(250, 500, 10, 10)}] if tails else [],
        "text_links": {"characters": [[0, 0], [1, 1], [2, 2]] if links else [],
                       "tails": [[0, 0], [1, 0], [2, 1]] if links and tails else []},
        "reading_order": {"panels": [0, 1], "texts": [0, 1, 2, 3]},
    }
    return structure


def parse_inline(task):
    """Inline answer -> (speaker pairs, tail pairs, clusters) in structure indices."""
    out, names = task["output"], {}
    for field, options in _NAMES.items():
        for name in options:
            if name in out or any(isinstance(v, list) and v and name in v[0] for v in out.values()):
                names[field] = name
    return out, names


class InlineGraphTests(unittest.TestCase):
    def full(self, structure, seed=0):
        for s in range(seed, seed + 50):
            task = inline_graph(structure, "speaker_links", random.Random(s), full_share=1.0)
            if task and task["family"] == "graph_inline_full":
                return task
        self.fail("no full graph")

    def test_round_trip_reconstructs_labels(self):
        structure = page()
        task = self.full(structure)
        out, names = parse_inline(task)
        chars = {c["id"]: c["bbox"] for c in out[names["characters"]]}
        tails = {t["id"]: t["bbox"] for t in out[names["tails"]]}
        by_box = {tuple(c["bbox"]): c["index"] for c in structure["characters"]}
        tail_box = {tuple(t["bbox"]): t["index"] for t in structure["tails"]}
        text_box = {tuple(t["bbox"]): t["index"] for t in structure["texts"]}
        speakers, tail_links = set(), set()
        for row in out[names["texts"]]:
            if row[names["speaker"]] is not None:
                speakers.add((text_box[tuple(row["bbox"])], by_box[tuple(chars[row[names["speaker"]]])]))
            if row[names["tail"]] is not None:
                tail_links.add((text_box[tuple(row["bbox"])], tail_box[tuple(tails[row[names["tail"]]])]))
        self.assertEqual(speakers, {tuple(x) for x in structure["text_links"]["characters"]})
        self.assertEqual(tail_links, {tuple(x) for x in structure["text_links"]["tails"]})
        groups = Counter(c[names["identity"]] for c in out[names["characters"]])
        self.assertEqual(sorted(groups.values()), [1, 2])

    def test_order_ids_and_identity_numbering(self):
        task = self.full(page())
        out, names = parse_inline(task)
        self.assertEqual(list(out), [names["characters"], names["tails"], names["texts"]])
        for key in out:
            self.assertEqual([x["id"] for x in out[key]], list(range(1, len(out[key]) + 1)))
        # reading order: panel 0 (left-to-right reading key of the page) before panel 1
        identities = [c[names["identity"]] for c in out[names["characters"]]]
        self.assertEqual(identities[0], 1)
        seen = []
        for i in identities:   # numbered by first appearance
            if i not in seen:
                self.assertEqual(i, len(seen) + 1)
                seen.append(i)
        # tails in the order of the texts they belong to; the shared tail is referenced twice
        tails = [row[names["tail"]] for row in out[names["texts"]]]
        self.assertEqual(tails, [1, 1, 2, None])
        self.assertIsNone(out[names["texts"]][3][names["speaker"]])

    def test_pages_without_labels(self):
        rng = random.Random(0)
        self.assertIsNone(inline_graph(page(links=False), "speaker_links", rng, full_share=0))
        self.assertIsNone(inline_graph(page(tails=False), "tail_links", rng, full_share=0))
        task = inline_graph(page(tails=False), "speaker_links", rng, full_share=1.0)
        self.assertEqual(task["family"], "graph_inline_speaker")   # no full graph without tails
        single = page(clusters=(0, 1, 0))
        single["characters"] = single["characters"][:1]
        single["text_links"]["characters"] = [[0, 0]]
        self.assertIsNone(inline_graph(single, "character_identity", rng, full_share=0))   # one character
        task = inline_graph(single, "speaker_links", rng, full_share=0)
        self.assertEqual(len(task["output"][next(iter(task["output"]))]), 1)
        incomplete = page(clusters=(0, -1, 0))
        self.assertIsNone(inline_graph(incomplete, "character_identity", rng, full_share=0))

    def test_instruction_names_every_key(self):
        for seed in range(40):
            task = inline_graph(page(), "speaker_links", random.Random(seed), full_share=.5)
            out = task["output"]
            keys = set(out) | {k for rows in out.values() for k in rows[0]}
            for key in keys:
                self.assertIn(f'"{key}"', task["instruction"], (key, task["instruction"]))

    def test_templates(self):
        from data.comic_assoc import _BOX_PAIR_INTROS, _INTROS
        for family in INLINE_FAMILIES:
            self.assertGreaterEqual(len(set(_INTROS[family])), 8)
        for intros in _BOX_PAIR_INTROS.values():
            self.assertGreaterEqual(len(set(intros)), 8)


class BoxPairTests(unittest.TestCase):
    def test_speaker_tail_and_groups(self):
        structure = page()
        rng = random.Random(1)
        speaker = box_pairs(structure, "speaker_links", rng)
        self.assertEqual(len(speaker["output"]), 3)
        a, b = list(speaker["output"][0])
        self.assertIn(f'"{a}"', speaker["instruction"])
        self.assertEqual(speaker["output"][0][b], structure["characters"][0]["bbox"])
        tails = box_pairs(structure, "tail_links", rng)
        self.assertEqual([list(x.values())[1] for x in tails["output"]],
                         [structure["tails"][0]["bbox"]] * 2 + [structure["tails"][1]["bbox"]])
        groups = box_pairs(structure, "character_identity", rng)
        self.assertEqual(sorted(len(g) for g in groups["output"]), [1, 2])

    def test_integer_coordinates_for_any_key(self):
        task = box_pairs(page(), "speaker_links", random.Random(0))
        rounded = format_coordinates(task["output"], task["family"], "integer")
        self.assertTrue(all(isinstance(v, int) for item in rounded for b in item.values() for v in b))
        groups = box_pairs(page(), "character_identity", random.Random(0))
        rounded = format_coordinates(groups["output"], groups["family"], "integer")
        self.assertTrue(all(isinstance(v, int) for g in rounded for b in g for v in b))


class LayoutMixTests(unittest.TestCase):
    def test_shares_within_two_points(self):
        rng = random.Random(0)
        layouts = Counter()
        inline = Counter()
        n = 10000
        for _ in range(n):
            task = assoc_graph(page(), rng.choice(["speaker_links", "tail_links", "character_identity"]),
                               {"inline": .6, "edges": .2, "box_pairs": .2}, rng, full_share=.4)
            layouts[task["assoc"]["layout"]] += 1
            if task["assoc"]["layout"] == "inline":
                inline[task["family"]] += 1
        for layout, share in (("inline", .6), ("edges", .2), ("box_pairs", .2)):
            self.assertAlmostEqual(layouts[layout] / n, share, delta=.02)
        total = sum(inline.values())
        self.assertAlmostEqual(inline["graph_inline_full"] / total, .4, delta=.02)
        for family in ("graph_inline_speaker", "graph_inline_tail", "graph_inline_identity"):
            self.assertAlmostEqual(inline[family] / total, .2, delta=.02)


class PerFamilyGraphTests(unittest.TestCase):
    def test_family_override_changes_only_that_family(self):
        """e05: character_identity gets its own graph probability and layout mix."""
        from types import SimpleNamespace
        from data.comic_tasks import TaskSelector
        selector = object.__new__(TaskSelector)
        selector.count_with_boxes_probability = 0
        selector.graph_relations_probability = 0.3
        selector.graph_layouts = {"inline": .6, "edges": .2, "box_pairs": .2}
        selector.graph_inline_full_share = .4
        selector.graph_probability_by_family = {"character_identity": 1.0}
        selector.graph_layouts_by_family = {"character_identity": {"box_pairs": 1.0}}
        selector.sizer = SimpleNamespace(length=lambda task: 100, config={})
        selector.context_weights = {4096: 1.0}
        selector._structure = lambda resolver: page()
        import comic_maestro.instructions.context as context
        bucket = context.bucket
        context.bucket = lambda length, config: 4096
        try:
            rng = random.Random(0)
            families = Counter()
            for _ in range(200):
                task = selector._structure_variant(None, {}, "character_identity", 0, 0, rng)
                families[task["family"]] += 1
            self.assertEqual(families, Counter({"e2e_character_groups": 200}))   # always, always box groups
            layouts = Counter()
            for _ in range(2000):
                task = selector._structure_variant(None, {}, "speaker_links", 0, 0, rng)
                layouts[task["assoc"]["layout"] if task else None] += 1
            self.assertAlmostEqual(layouts[None] / 2000, .7, delta=.04)        # global probability 0.3
            self.assertGreater(layouts["inline"], layouts["box_pairs"])          # global layout mix
        finally:
            context.bucket = bucket


class LinkSpanTests(unittest.TestCase):
    def test_inline_spans_cover_link_values_only(self):
        for seed in range(30):
            task = inline_graph(page(), "speaker_links", random.Random(seed), full_share=1.0)
            answer = json.dumps(format_coordinates(task["output"], task["family"], "integer"))
            spans = link_spans(task, answer, 4.0, 2.0)
            marked = [answer[s:e] for s, e, _ in spans]
            self.assertTrue(all(m.isdigit() for m in marked))
            expected = sum(isinstance(v, int) for rows in task["output"].values() for row in rows
                           for k, v in row.items() if k in task["assoc"]["link_keys"])
            self.assertEqual(len(spans), expected)          # nulls are not marked
            self.assertTrue(all(w == 4.0 for *_, w in spans))
            # dictionary-wrapped answers too
            wrapped = json.dumps({"answer": json.loads(answer)})
            self.assertEqual(len(link_spans(task, wrapped, 4.0)), expected)

    def test_edges_and_pairs(self):
        task = {"family": "graph_speaker"}
        answer = '{"texts": [{"id": 1, "bbox": [1, 2, 3, 4]}], "characters": [{"id": 1, "bbox": [5, 6, 7, 8]}], "speaker_links": [[1, 1], [12, 3]]}'
        marked = [answer[s:e] for s, e, _ in link_spans(task, answer, 4.0)]
        self.assertEqual(marked, ["1", "1", "12", "3"])
        pairs = link_spans({"family": "speaker_pairs"}, '{"answer": [[1, 2], [3, 14]]}', 4.0, 2.0)
        self.assertEqual([w for *_, w in pairs], [2.0] * 4)
        self.assertEqual(link_spans({"family": "detection"}, "[[1, 2, 3, 4]]", 4.0, 2.0), [])
        self.assertEqual(link_spans(task, answer, 1.0, 1.0), [])   # weights off: nothing marked

    @unittest.skipUnless(MODEL.is_dir(), "local processor not available")
    def test_token_multiplier_marks_exact_tokens(self):
        from transformers import AutoProcessor
        from data.energon_dataloader import PackedBatchEncoder
        processor = AutoProcessor.from_pretrained(MODEL, max_pixels=1048576)
        processor.chat_template = Path("assets/chat_template_sft.jinja").read_text()
        encoder = object.__new__(PackedBatchEncoder)
        encoder.processor, encoder.tokenizer = processor, processor.tokenizer
        encoder.assistant_prefix = encoder.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        encoder.EOS_token = encoder.tokenizer.eos_token_id
        task = inline_graph(page(), "speaker_links", random.Random(3), full_share=1.0)
        answer = json.dumps(format_coordinates(task["output"], task["family"], "integer"))
        messages = [{"role": "user", "content": [{"type": "text", "text": "q1"}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "[[1, 2, 3, 4]]"}]},
                    {"role": "user", "content": [{"type": "text", "text": "q2"}]},
                    {"role": "assistant", "content": [{"type": "text", "text": answer,
                                                       "link_spans": link_spans(task, answer, 4.0)}]}]
        text = processor.apply_chat_template(messages, tokenize=False)
        ids = encoder.tokenizer(text, add_special_tokens=False)["input_ids"]
        labels = encoder.assistant_labels(ids)
        multiplier = encoder.link_multiplier(messages, ids, labels)
        marked = [encoder.tokenizer.decode([ids[i]]) for i in range(len(ids)) if multiplier[i] > 1]
        values = [str(v) for rows in task["output"].values() for row in rows
                  for k, v in row.items() if k in task["assoc"]["link_keys"] and v is not None]
        self.assertEqual("".join(marked), "".join(values))
        self.assertTrue(all((labels[i] != -100) for i in range(len(ids)) if multiplier[i] > 1))


class WeightTests(unittest.TestCase):
    def test_multiplier_scales_token_weights_not_normalizer(self):
        import torch
        from types import SimpleNamespace
        from data.energon_dataloader import PackedBatchEncoder
        encoder = object.__new__(PackedBatchEncoder)
        encoder.row_length, encoder.rows = 16, 1
        encoder.tokenizer = SimpleNamespace(pad_token_id=0)
        labels = torch.tensor([-100, -100, 5, 6, 7, 8])
        sample = SimpleNamespace(input_ids=torch.arange(6), labels=labels, positions=torch.arange(6),
                                 mrope_positions=torch.zeros(6, 3, dtype=torch.long), pixel_values=None,
                                 image_grid_thw=None, length=6, loss_multiplier=torch.tensor([1., 1., 1., 4., 1., 1.]))
        plain = SimpleNamespace(**{**vars(sample), "loss_multiplier": None})
        weighted = encoder.pack_selected_samples([sample])
        base = encoder.pack_selected_samples([plain])
        self.assertEqual(weighted["loss_norm_sqrt"], base["loss_norm_sqrt"])
        self.assertAlmostEqual(float(weighted["loss_weights_sqrt"][3]), 4 * float(base["loss_weights_sqrt"][3]))
        self.assertEqual(weighted["link_token_mask"].nonzero().flatten().tolist(), [3])
        self.assertNotIn("link_token_mask", base)

    def test_validation_link_loss_in_one_pass(self):
        """The link loss comes from the same logits: same head calls on every rank, same totals."""
        import torch
        from train.validation import chunked_eval_loss
        torch.manual_seed(0)
        hidden, head = torch.randn(64, 8), torch.nn.Linear(8, 30)
        labels = torch.randint(0, 30, (64,))
        labels[:10] = -100
        mask = torch.zeros(64, dtype=torch.bool)
        mask[20:30] = True
        calls = []
        head.register_forward_hook(lambda *a: calls.append(1))
        plain = chunked_eval_loss(hidden, labels, head, 4, return_correct=True)
        total, correct, link, link_correct = chunked_eval_loss(hidden, labels, head, 4, return_correct=True,
                                                               link_mask=mask)
        reference = chunked_eval_loss(hidden, labels.masked_fill(~mask, -100), head, 4, return_correct=True)
        self.assertTrue(torch.allclose(plain[0], total) and plain[1] == correct)
        self.assertTrue(torch.allclose(link, reference[0]) and link_correct == reference[1])
        self.assertEqual(len(calls), 12)   # 4 chunks per call, never an extra pass

    def test_validation_link_share(self):
        from train.comic_metrics import validation_metrics
        metrics = validation_metrics([{"family/graph_inline_full": [10., 100., 80., 4.],
                                       "link/graph_inline_full": [2.5, 10., 6., 4.]}])
        self.assertAlmostEqual(metrics["val/link/graph_inline_full/loss"], .25)
        self.assertAlmostEqual(metrics["val/link_loss_share/graph_inline_full"], .25)
        self.assertEqual(metrics["val/families_evaluated"], 1)   # link entries are not families


class TopicTests(unittest.TestCase):
    def test_graph_turns_never_share_a_page_with_conflicting_turns(self):
        graph = assoc_graph(page(), "speaker_links", {"box_pairs": 1}, random.Random(0))
        topics = task_topics(graph)
        for other in ({"family": "detection", "category": "character"}, {"family": "counting", "category": "text"},
                      {"family": "speaker_links"}, {"family": "tail_pairs"}, {"family": "character_identity"},
                      {"family": "page_structure"}):
            self.assertTrue(conflicts(other, topics), other)
            self.assertTrue(conflicts(graph, task_topics(other)), other)
        self.assertFalse(conflicts({"family": "ocr"}, topics))
        # e02 graph tasks (no assoc flag) keep their old topics
        self.assertEqual(task_topics({"family": "graph_speaker"}), {"links:speaker"})


if __name__ == "__main__":
    unittest.main()
