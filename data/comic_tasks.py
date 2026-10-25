"""Task selection and prompt construction; no torch/model dependency."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re


# Whole-page detection wordings in the frozen catalog; group 1 is the category.
WHOLE_PAGE_DETECTION = (r"^Locate all (.+?) on this page\.", r"^Give bounding boxes for every (.+?) region\.",
                        r"^Find all (.+?) and return their boxes\.")
# Answer key for each category in combined-detection prompts.
DETECTION_KEYS = {"panels": "panels", "character appearances": "characters", "characters": "characters",
                  "texts": "texts", "text regions": "texts", "tails": "tails", "speech-bubble tails": "tails"}


class NoTask(ValueError):
    """No enabled task for this anchor. Safe to skip; schema errors are fatal."""


def fixed_seed(seed, key, split):
    return int.from_bytes(hashlib.sha256(f"{seed}:{split}:{key}".encode()).digest()[:8], "big")


class ProcessorContextSizer:
    """Reuse the training tokenizer without loading the catalog's absolute path.

    config is unchanged to preserve the catalog identity. Estimates may differ
    for another tokenizer; final multimodal length is enforced by the encoder.
    """
    def __init__(self, config, tokenizer):
        self.config, self.tokenizer = config, tokenizer

    def length(self, task, pages=1):
        text = json.dumps([task["instruction"], task.get("input", {}), task["output"]],
                          ensure_ascii=False)
        return (len(self.tokenizer.encode(text, add_special_tokens=False))
                + pages * self.config["image_tokens_per_page"] + self.config["chat_tokens"])


class TaskSelector:
    def __init__(self, catalog, tokenizer, *, seq_len, page_probabilities=(.70, .15, .15),
                 family_weights=None, context_weights=None,
                 max_attempts=8, identity_pair_share=None, identity_positive_share=.5,
                 identity_attempts=16, multi_detection_probability=0., paraphrases=None,
                 paraphrase_probability=0., relation_pairs_probability=0.):
        from comic_maestro.instructions.context import weights_for

        if (len(page_probabilities) not in (3, 4)
                or any(not math.isfinite(v) or v < 0 for v in page_probabilities)
                or not math.isclose(sum(page_probabilities), 1., abs_tol=1e-8)):
            raise ValueError("The 3 or 4 page probabilities must be finite, nonnegative and sum to 1")
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.catalog = catalog
        self.sizer = ProcessorContextSizer(catalog.data["context_policy"], tokenizer)
        self.weights = {"panel_masked_caption": .2, "sequence_panel_masked_caption": .2,
                        "sequence_masked_caption": .2, **(family_weights or {})}
        if any(not math.isfinite(float(v)) or v < 0 for v in self.weights.values()):
            raise ValueError("Family weights must be finite and nonnegative.")
        self.base_weights = dict(self.weights)
        configured = weights_for(self.sizer.config, context_weights or None)
        self.context_weights = {cap: w for cap, w in configured.items() if cap <= seq_len and w > 0}
        if not self.context_weights:
            raise ValueError("No enabled catalog context bucket fits data.seq_len.")
        self.page_probabilities = tuple(page_probabilities)
        self.max_attempts = max_attempts
        for share in (identity_pair_share, identity_positive_share):
            if share is not None and not 0 <= share <= 1:
                raise ValueError("Identity shares must be in [0, 1]")
        if identity_attempts < 1:
            raise ValueError("identity_attempts must be positive")
        self.identity_pair_share = identity_pair_share
        self.identity_positive_share = identity_positive_share
        self.identity_attempts = identity_attempts
        if not 0 <= multi_detection_probability <= 1:
            raise ValueError("multi_detection_probability must be in [0, 1]")
        self.multi_detection_probability = multi_detection_probability
        if not 0 <= paraphrase_probability <= 1:
            raise ValueError("paraphrase_probability must be in [0, 1]")
        self.paraphrase_probability = paraphrase_probability
        if not 0 <= relation_pairs_probability <= 1:
            raise ValueError("relation_pairs_probability must be in [0, 1]")
        self.relation_pairs_probability = relation_pairs_probability
        self.paraphraser = None
        if paraphrases and paraphrase_probability > 0:
            from data.comic_paraphrase import Paraphraser
            self.paraphraser = Paraphraser(paraphrases, catalog.data)

    def select(self, documents, rng, *, requested_pages=None):
        from data.comic_resolver import TrainingCompactResolver as CompactResolver
        from comic_maestro.instructions.context import bucket
        from comic_maestro.instructions.multipage import (
            TaskTooLarge, consecutive, weighted_choice,
        )
        from data.comic_multipage import TrainingMultiPageResolver

        requested = (rng.choices(range(1, len(self.page_probabilities) + 1), weights=self.page_probabilities)[0]
                     if requested_pages is None else requested_pages)
        count = min(requested, len(documents))
        attempted_multi = count >= 2
        if attempted_multi:
            if any(not consecutive(a, b) for a, b in zip(documents[:count], documents[1:count])):
                raise ValueError("Sequential group contains nonconsecutive pages.")
            resolver = TrainingMultiPageResolver(documents[:count], self.catalog, context_sizer=self.sizer)
            available = {f: choices for f, choices in resolver.available().items()
                         if choices and self.weights.get(f, 1) > 0}
            wanted = weighted_choice(list(self.context_weights), self.context_weights, rng)
            fallback = None
            for _ in range(self.max_attempts):
                if not available:
                    break
                family = weighted_choice(list(available), self.weights, rng)
                try:
                    task = resolver.resolve(family, rng.choice(available[family]),
                                            rng.randrange(len(resolver.templates[family])))
                except TaskTooLarge:
                    continue
                cap = bucket(task["estimated_context_tokens"], self.sizer.config)
                if cap in self.context_weights:
                    self._paraphrase(task, rng, lambda: self.paraphraser.multi_page(task, rng))
                    task.update(context_bucket=cap, requested_pages=requested, requested_context=wanted)
                    fallback = task
                    if cap == wanted:
                        return task, count, count != requested
            if fallback is not None:
                return fallback, count, count != requested
        resolver = CompactResolver(documents[0], self.catalog)
        available = {
            int(cap): {f: entries for f, entries in families.items()
                       if entries and self.weights.get(f, 1) > 0}
            for cap, families in resolver.tasks["context_index"].items()
            if int(cap) in self.context_weights
        }
        available = {cap: families for cap, families in available.items() if families}
        if not available:
            raise NoTask("No enabled single-page task after multipage fallback")
        cap = weighted_choice(list(available), self.context_weights, rng)
        families = available[cap]
        family = weighted_choice(list(families), self.weights, rng)
        if family == "character_identity" and self.identity_pair_share is not None:
            recipe, question, length, task = self._balanced_identity(resolver, families[family], rng)
        else:
            recipe, question, length = rng.choice(families[family])
            task = resolver.resolve(recipe, question)
        if family == "detection" and rng.random() < self.multi_detection_probability:
            combined = self._combined_detection(resolver, rng)
            if combined is not None:
                task, length = combined
                cap = bucket(length, self.sizer.config)
                task.update(context_bucket=cap, requested_pages=requested, requested_context=cap,
                            estimated_context_tokens=length, recipe_index=recipe, question_index=question)
                return task, 1, requested != 1
        if task["family"] != family:
            raise ValueError("context_index family does not match resolved recipe")
        if rng.random() < self.relation_pairs_probability:
            relations = self._region_relations(resolver, family, rng)
            if relations is not None:
                task, length = relations
                cap = bucket(length, self.sizer.config)
                task.update(context_bucket=cap, requested_pages=requested, requested_context=cap,
                            estimated_context_tokens=length, recipe_index=recipe, question_index=question)
                return task, 1, requested != 1
        self._paraphrase(task, rng, lambda: self.paraphraser.single_page(task, resolver, recipe, question, rng))
        task.update(context_bucket=cap, requested_pages=requested, requested_context=cap,
                    estimated_context_tokens=length,
                    recipe_index=recipe, question_index=question)
        return task, 1, requested != 1

    def set_multipliers(self, multipliers):
        """Adaptive family weights: configured weight x multiplier (unlisted: 1)."""
        families = set(self.base_weights) | set(multipliers)
        self.weights = {f: self.base_weights.get(f, 1.0) * multipliers.get(f, 1.0) for f in families}

    def _region_relations(self, resolver, family, rng):
        """ID-pair version of a relation family from this page's page_structure answer."""
        from comic_maestro.instructions.context import bucket
        from data.comic_variants import RELATION_FAMILIES, region_relations

        if family not in RELATION_FAMILIES:
            return None
        entry = next((e for families in resolver.tasks["context_index"].values()
                      for e in families.get("page_structure", [])), None)
        if entry is None:
            return None
        task = region_relations(resolver.resolve(entry[0], entry[1])["output"], family, rng)
        if task is None:
            return None
        length = self.sizer.length(task)
        if bucket(length, self.sizer.config) not in self.context_weights:
            return None
        return task, length

    def _paraphrase(self, task, rng, render):
        """With paraphrase_probability, replace the catalog wording by a table paraphrase."""
        if self.paraphraser is None or rng.random() >= self.paraphrase_probability:
            return
        instruction = render()
        if instruction is not None:
            task.update(instruction=instruction, paraphrased=True)

    def _whole_page_category(self, resolver, recipe, question):
        """Category of a whole-page detection question ("Locate all panels on this
        page..."), else None. Definitions that are not whole-page are cached, so
        only whole-page entries are decoded."""
        definition = resolver.tasks["recipes"][recipe]["task"]
        cache = self.__dict__.setdefault("_whole_page_definitions", {})
        if cache.get(definition) is False:
            return None
        task = resolver.resolve(recipe, question)
        match = None if task.get("input") else next(
            (m for m in (re.match(p, task["instruction"]) for p in WHOLE_PAGE_DETECTION) if m), None)
        cache[definition] = match is not None
        return (match.group(1), task) if match else None

    def _combined_detection(self, resolver, rng):
        """2-4 whole-page detection categories of this page in one prompt; the answer
        is an object keyed by category. Returns (task, estimated tokens) or None."""
        from comic_maestro.instructions.context import bucket

        by_category = {}
        for cap, families in resolver.tasks["context_index"].items():
            if int(cap) not in self.context_weights:
                continue
            for recipe, question, length in families.get("detection", []):
                found = self._whole_page_category(resolver, recipe, question)
                if found and found[0] in DETECTION_KEYS:
                    by_category.setdefault(found[0], []).append((found[1], length))
        if len(by_category) < 2:
            return None
        names = rng.sample(sorted(by_category), min(len(by_category), rng.choice((2, 2, 3, 4))))
        chosen = [rng.choice(by_category[name]) for name in names]
        keys = [DETECTION_KEYS[name] for name in names]
        # Image and chat allowance is counted once, not per merged question.
        overhead = self.sizer.config["image_tokens_per_page"] + self.sizer.config["chat_tokens"]
        length = sum(est for _, est in chosen) - overhead * (len(chosen) - 1)
        if bucket(length, self.sizer.config) not in self.context_weights:
            return None
        listed = ", ".join(f"all {n}" for n in names[:-1]) + f" and all {names[-1]}"
        quoted = ", ".join(f'"{k}"' for k in keys)
        instruction = rng.choice((
            f"Locate {listed} on this page. Return their bounding boxes grouped by category, using the keys {quoted}.",
            f"Detect {listed} on this page and give their boxes under the keys {quoted}.",
            f"Find {listed} on this page. Group the boxes by category with the keys {quoted}.",
        )) + " Coordinates are normalized to 0–1000 in the full page."
        first = chosen[0][0]
        task = {**first, "family": "detection_multi", "instruction": instruction, "input": {},
                "output": {k: t["output"] for k, (t, _) in zip(keys, chosen)},
                "variant": "combined_detection", "combined_categories": names}
        return task, length

    def _is_identity_pair(self, resolver, recipe, question):
        """Whether a character_identity recipe is a yes/no pair (else grouping).
        Keyed by the recipe's catalog definition and cached per worker, so entries
        are partitioned without decoding every recipe."""
        definition = resolver.tasks["recipes"][recipe]["task"]
        cache = self.__dict__.setdefault("_identity_kinds", {})
        if definition not in cache:
            cache[definition] = isinstance(resolver.resolve(recipe, question)["output"], bool)
        return cache[definition]

    def _balanced_identity(self, resolver, entries, rng):
        """Yes/no pairs are ~95% of character_identity entries and ~85% "different".
        Pick a yes/no pair with probability identity_pair_share (else grouping), and
        a "same" pair with identity_positive_share. Falls back to whatever the page
        has when it lacks the wanted kind."""
        pairs, groups = [], []
        for entry in entries:
            (pairs if self._is_identity_pair(resolver, entry[0], entry[1]) else groups).append(entry)
        want_pair = rng.random() < self.identity_pair_share
        want_same = rng.random() < self.identity_positive_share
        pool = (pairs if want_pair else groups) or pairs or groups
        fallback = None
        for _ in range(self.identity_attempts if pool is pairs else 1):
            recipe, question, length = rng.choice(pool)
            task = resolver.resolve(recipe, question)
            if not isinstance(task["output"], bool) or task["output"] == want_same:
                return recipe, question, length, task
            fallback = fallback or (recipe, question, length, task)
        return fallback


def render_messages(task, page_count, answer_format="json", rng=None):
    """Return (messages, format actually used). Only explicit task input enters
    the prompt; hidden annotations never do. ``rng`` picks the format wording/layout
    and, for one page, whether the image gets a "Page 1:" label. ``page_count`` is
    the number of images; ``task["image_labels"]`` overrides the page labels."""
    from data.comic_formats import render_answer

    rng = rng or random.Random(0)
    instruction, answer, used = render_answer(task["output"], answer_format, rng, task.get("family"))
    prompt = task["instruction"]
    if task.get("input"):
        prompt += "\nReference data: " + json.dumps(task["input"], ensure_ascii=False, allow_nan=False)
    prompt += "\n" + instruction
    content = []
    if task.get("image_labels"):  # load-time variants with a non-page image (character crop)
        if len(task["image_labels"]) != page_count:
            raise ValueError("image_labels must match the number of images")
        for label in task["image_labels"]:
            content.extend([{"type": "text", "text": label}, {"type": "image"}])
    elif page_count == 1 and answer_format not in ("json", "wrapped") and rng.random() < .5:
        content.append({"type": "image"})  # benchmark-style single image without a label
    else:
        for i in range(page_count):
            content.extend([{"type": "text", "text": f"Page {i + 1}:"}, {"type": "image"}])
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]}], used


def messages_for(task, page_count, answer_format="json", rng=None):
    return render_messages(task, page_count, answer_format, rng)[0]
