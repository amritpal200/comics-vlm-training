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


MASKED_FAMILIES = {"panel_masked_caption"}
MASKED_MULTI_FAMILIES = {"sequence_panel_masked_caption", "sequence_masked_caption"}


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
                 paraphrase_probability=0., relation_pairs_probability=0.,
                 drawn_references=True, hierarchical=False, group_correction=None,
                 density_multiplier=False, count_with_boxes_probability=0.,
                 graph_relations_probability=0., sparse_page_panels=0, sparse_caption_boost=1.,
                 graph_layouts=None, graph_inline_full_share=.4, graph_probability_by_family=None,
                 graph_layouts_by_family=None):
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
        # Data v2 (data/comic_sampling.py); defaults keep the original behavior.
        from data.comic_sampling import GroupCorrection
        for name, value in (("count_with_boxes_probability", count_with_boxes_probability),
                            ("graph_relations_probability", graph_relations_probability)):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        self.drawn_references = drawn_references
        self.hierarchical = hierarchical
        self.group_correction = group_correction or GroupCorrection()
        self.density_multiplier = density_multiplier
        self.count_with_boxes_probability = count_with_boxes_probability
        self.graph_relations_probability = graph_relations_probability
        # e04 (data/comic_assoc.py): layout of a graph draw; None keeps the edge list (e02).
        if graph_layouts:
            from data.comic_assoc import LAYOUTS
            if set(graph_layouts) - set(LAYOUTS) or any(w < 0 for w in graph_layouts.values()) \
                    or not sum(graph_layouts.values()):
                raise ValueError(f"graph_layouts: nonnegative weights over {LAYOUTS}")
        self.graph_layouts = dict(graph_layouts) if graph_layouts else None
        self.graph_inline_full_share = graph_inline_full_share
        # e05: per relation family (speaker_links / tail_links / character_identity) overrides of
        # the graph-draw probability and layout mix; unlisted families use the global values.
        from data.comic_variants import GRAPH_FAMILIES
        self.graph_probability_by_family = dict(graph_probability_by_family or {})
        self.graph_layouts_by_family = {f: dict(w) for f, w in (graph_layouts_by_family or {}).items()}
        for family, value in self.graph_probability_by_family.items():
            if family not in GRAPH_FAMILIES or not 0 <= value <= 1:
                raise ValueError(f"graph_probability_by_family: {family}={value}")
        for family, weights in self.graph_layouts_by_family.items():
            from data.comic_assoc import LAYOUTS
            if (family not in GRAPH_FAMILIES or not self.graph_layouts or set(weights) - set(LAYOUTS)
                    or any(w < 0 for w in weights.values()) or not sum(weights.values())):
                raise ValueError(f"graph_layouts_by_family: {family} (needs graph_layouts, weights over {LAYOUTS})")
        self.phase = "main"
        self.sparse_page_panels = sparse_page_panels
        self.sparse_caption_boost = sparse_caption_boost
        self.paraphraser = None
        if paraphrases and paraphrase_probability > 0:
            from data.comic_paraphrase import Paraphraser
            self.paraphraser = Paraphraser(paraphrases, catalog.data)

    def select(self, documents, rng, *, requested_pages=None, allow_drawn=True):
        """Return (task, pages used, page fallback). ``allow_drawn=False`` (multi-turn)
        excludes tasks that draw on or mask the image."""
        allow_drawn = allow_drawn and self.drawn_references
        if self.hierarchical:
            return self._select_hierarchical(documents, rng, requested_pages, allow_drawn)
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
            if not allow_drawn:
                available = {f: c for f, c in available.items() if f not in MASKED_MULTI_FAMILIES}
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
        if not allow_drawn:
            from data.comic_sampling import recipe_is_drawn
            available = {cap: {f: kept for f, entries in families.items()
                               if f not in MASKED_FAMILIES
                               and (kept := [e for e in entries if not recipe_is_drawn(resolver, e[0])])}
                         for cap, families in available.items()}
        available = {cap: families for cap, families in available.items() if families}
        if not available:
            raise NoTask("No enabled single-page task after multipage fallback")
        weights = self.weights
        from data.comic_sampling import CAPTION_FAMILIES, SPARSE_EXCLUDED, is_sparse
        if is_sparse(documents[0], self.sparse_page_panels):
            # Few panels (cover, splash page): no detection, more page/panel descriptions.
            available = {cap: kept for cap, families in available.items()
                         if (kept := {f: e for f, e in families.items() if f not in SPARSE_EXCLUDED})}
            if not available:
                raise NoTask("No enabled single-page task on a sparse page")
            weights = {**weights, **{f: weights.get(f, 1.) * self.sparse_caption_boost for f in CAPTION_FAMILIES}}
        cap = weighted_choice(list(available), self.context_weights, rng)
        families = available[cap]
        family = weighted_choice(list(families), weights, rng)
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
        if (self.graph_relations_probability > 0 or self.count_with_boxes_probability > 0
                or self.graph_probability_by_family):
            variant = self._structure_variant(resolver, task, family, recipe, question, rng,
                                              sparse=is_sparse(documents[0], self.sparse_page_panels))
            if variant is not None:
                length = self.sizer.length(variant)
                cap = bucket(length, self.sizer.config)
                if cap in self.context_weights:
                    variant.update(context_bucket=cap, requested_pages=requested, requested_context=cap,
                                   estimated_context_tokens=length, recipe_index=recipe, question_index=question)
                    return variant, 1, requested != 1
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


    # ---- Data v2 (docs/COMIC_DATA_V2.md) --------------------------------------------

    def _structure(self, resolver):
        """The page's page_structure answer (all regions and links), or None."""
        entry = next((e for families in resolver.tasks["context_index"].values()
                      for e in families.get("page_structure", [])), None)
        return None if entry is None else resolver.resolve(entry[0], entry[1])["output"]

    def _structure_variant(self, resolver, task, family, recipe, question, rng, sparse=False):
        """Grounded count or page graph built from page_structure; None if not drawn/eligible.
        The rng is used only for an enabled variant, so disabled switches change nothing.
        With graph_layouts (e04) a graph draw may be an inline graph or box pairs; sparse
        pages get none (a graph is detection plus links), and a graph longer than the
        enabled context buckets is skipped, never truncated."""
        from data.comic_sampling import category_of, recipe_phrase
        from data.comic_variants import GRAPH_FAMILIES, graph_relations, grounded_count

        if family == "counting" and self.count_with_boxes_probability > 0:
            if rng.random() < self.count_with_boxes_probability:
                structure = self._structure(resolver)
                category = task.get("category") or category_of(recipe_phrase(resolver, recipe, question))
                if structure is not None:
                    variant = grounded_count(task, structure, category, rng)
                    if variant is not None:
                        variant["category"] = category
                    return variant
        probability = self.graph_probability_by_family.get(family, self.graph_relations_probability)
        if family in GRAPH_FAMILIES and probability > 0:
            if rng.random() < probability:
                structure = self._structure(resolver)
                if structure is None:
                    return None
                if self.graph_layouts is None:
                    return graph_relations(structure, family, rng)
                if sparse:
                    return None
                from comic_maestro.instructions.context import bucket
                from data.comic_assoc import assoc_graph
                layouts = self.graph_layouts_by_family.get(family, self.graph_layouts)
                variant = assoc_graph(structure, family, layouts, rng, self.graph_inline_full_share)
                if variant is None or bucket(self.sizer.length(variant), self.sizer.config) not in self.context_weights:
                    return None
                return variant
        return None

    def assoc_followup(self, document, first, rng):
        """Second turn of the optional graph chain (e04): the first turn's inline graph
        written as box pairs, which teaches the benchmark layout. None if unavailable."""
        from data.comic_assoc import box_pairs
        from data.comic_resolver import TrainingCompactResolver as CompactResolver
        structure = self._structure(CompactResolver(document, self.catalog))
        trigger = (first.get("assoc") or {}).get("trigger")
        if structure is None or trigger is None:
            return None
        task = box_pairs(structure, trigger, rng)
        if task is not None:
            task["chain"] = True
            for key in ("requested_pages", "context_bucket", "requested_context"):
                task[key] = first.get(key)
            task["estimated_context_tokens"] = self.sizer.length(task)
        return task

    def _eligible_entries(self, resolver, allow_drawn):
        """family -> [(recipe, question, length, cap)] over enabled context buckets."""
        from data.comic_sampling import recipe_is_drawn
        out = {}
        for cap, families in resolver.tasks["context_index"].items():
            if int(cap) not in self.context_weights:
                continue
            for family, entries in families.items():
                if self.weights.get(family, 1) <= 0 or (not allow_drawn and family in MASKED_FAMILIES):
                    continue
                for recipe, question, length in entries:
                    if not allow_drawn and recipe_is_drawn(resolver, recipe):
                        continue
                    out.setdefault(family, []).append((recipe, question, length, int(cap)))
        return out

    def _pick_entry(self, resolver, family, entries, rng):
        """Category (detection/counting), then whole-page vs partial, then a recipe uniformly,
        then one of its questions by context weight. Returns (entry, category)."""
        from data.comic_sampling import (CATEGORY_WEIGHTS, WHOLE_PAGE_SHARE, category_of,
                                         is_whole_page, recipe_phrase, weighted_pick)
        category = None
        if family in ("detection", "counting"):
            by_category = {}
            for e in entries:
                phrase = recipe_phrase(resolver, e[0], e[1])
                by_category.setdefault(category_of(phrase), []).append((e, is_whole_page(phrase)))
            by_category.pop(None, None)
            if by_category:
                category = weighted_pick({c: CATEGORY_WEIGHTS.get(c, .1) for c in by_category}, rng)
                tagged = by_category[category]
                whole = [e for e, w in tagged if w]
                partial = [e for e, w in tagged if not w]
                if whole and partial:
                    entries = whole if rng.random() < WHOLE_PAGE_SHARE else partial
                else:
                    entries = whole or partial
        recipes = sorted({e[0] for e in entries})
        recipe = recipes[rng.randrange(len(recipes))]
        options = [e for e in entries if e[0] == recipe]
        weights = [self.context_weights.get(e[3], 0.) or 1e-9 for e in options]
        return rng.choices(options, weights=weights)[0], category

    def _select_hierarchical(self, documents, rng, requested_pages, allow_drawn):
        from comic_maestro.instructions.multipage import consecutive

        requested = (rng.choices(range(1, len(self.page_probabilities) + 1), weights=self.page_probabilities)[0]
                     if requested_pages is None else requested_pages)
        count = min(requested, len(documents))
        if count >= 2:
            if any(not consecutive(a, b) for a, b in zip(documents[:count], documents[1:count])):
                raise ValueError("Sequential group contains nonconsecutive pages.")
            task = self._select_multi_hierarchical(documents[:count], rng, allow_drawn)
            if task is not None:
                task.update(requested_pages=requested)
                return task, count, count != requested
        task = self._select_single_hierarchical(documents[0], rng, allow_drawn)
        task.update(requested_pages=requested)
        return task, 1, requested != 1

    def _select_single_hierarchical(self, document, rng, allow_drawn, *, exclude_groups=()):
        from comic_maestro.instructions.context import bucket
        from data.comic_resolver import TrainingCompactResolver as CompactResolver
        from data.comic_sampling import (FAMILY_WEIGHTS, SINGLE_GROUPS, density_multiplier,
                                         family_group, group_weights, weighted_pick)

        from data.comic_sampling import SPARSE_EXCLUDED, is_sparse
        resolver = CompactResolver(document, self.catalog)
        eligible = self._eligible_entries(resolver, allow_drawn)
        sparse = is_sparse(document, self.sparse_page_panels)
        if sparse:
            eligible = {f: e for f, e in eligible.items() if f not in SPARSE_EXCLUDED}
        groups = {}
        for family in eligible:
            group = family_group(family)
            if group is not None and group not in exclude_groups:
                groups.setdefault(group, []).append(family)
        if not groups:
            raise NoTask("No enabled single-page task in any skill group")
        density = density_multiplier(document) if self.density_multiplier else 1.0
        weights = group_weights(groups, self.phase, "single", self.group_correction, density)
        if sparse and "captions" in weights:
            weights["captions"] *= self.sparse_caption_boost
        group = weighted_pick(weights, rng)
        family = weighted_pick({f: FAMILY_WEIGHTS.get(f, 1.) for f in groups[group]}, rng)
        if family == "character_identity" and self.identity_pair_share is not None:
            recipe, question, length, task = self._balanced_identity(
                resolver, [e[:3] for e in eligible[family]], rng)
            category = None
        else:
            (recipe, question, length, _), category = self._pick_entry(resolver, family, eligible[family], rng)
            task = resolver.resolve(recipe, question)
        if task["family"] != family:
            raise ValueError("context_index family does not match resolved recipe")
        task["category"] = category
        task.update(skill_group=group)
        variant = None
        if family == "detection" and category is not None and rng.random() < self.multi_detection_probability:
            combined = self._combined_detection(resolver, rng)
            if combined is not None:
                variant, length = combined
                variant["categories"] = [c for c in (DETECTION_KEYS.get(n) for n in variant["combined_categories"])]
        if variant is None:
            variant = self._structure_variant(resolver, task, family, recipe, question, rng, sparse=sparse)
            if variant is not None:
                length = self.sizer.length(variant)
        if variant is None and rng.random() < self.relation_pairs_probability:
            relations = self._region_relations(resolver, family, rng)
            if relations is not None:
                variant, length = relations
        if variant is not None:
            variant.update(skill_group=group, category=variant.get("category", category))
            task = variant
        else:
            self._paraphrase(task, rng, lambda: self.paraphraser.single_page(task, resolver, recipe, question, rng))
        cap = bucket(length, self.sizer.config)
        task.update(context_bucket=cap, requested_context=cap, estimated_context_tokens=length,
                    recipe_index=recipe, question_index=question)
        return task

    def _select_multi_hierarchical(self, documents, rng, allow_drawn):
        """Group -> family -> parameter among the multi-page families; None if nothing fits."""
        from comic_maestro.instructions.context import bucket
        from comic_maestro.instructions.multipage import TaskTooLarge
        from data.comic_multipage import TrainingMultiPageResolver
        from data.comic_sampling import MULTI_GROUPS, family_group, group_weights, weighted_pick

        resolver = TrainingMultiPageResolver(documents, self.catalog, context_sizer=self.sizer)
        available = {f: c for f, c in resolver.available().items()
                     if c and self.weights.get(f, 1) > 0 and family_group(f, multi=True) is not None
                     and (allow_drawn or f not in MASKED_MULTI_FAMILIES)}
        for _ in range(self.max_attempts):
            groups = {}
            for family in available:
                groups.setdefault(family_group(family, multi=True), []).append(family)
            if not groups:
                return None
            group = weighted_pick(group_weights(groups, self.phase, "multi", self.group_correction), rng)
            family = groups[group][rng.randrange(len(groups[group]))]
            try:
                task = resolver.resolve(family, rng.choice(available[family]),
                                        rng.randrange(len(resolver.templates[family])))
            except TaskTooLarge:
                continue
            cap = bucket(task["estimated_context_tokens"], self.sizer.config)
            if cap in self.context_weights:
                self._paraphrase(task, rng, lambda: self.paraphraser.multi_page(task, rng))
                task.update(context_bucket=cap, requested_context=cap, skill_group=group, category=None)
                return task
        return None

    def chain(self, document, rng):
        """Grounded chain on one page: detect(X) -> count(X) -> links (ID pairs). Returns the
        tasks in order, or None when the page lacks a whole-page detection/count of a
        category with links."""
        from data.comic_resolver import TrainingCompactResolver as CompactResolver
        from data.comic_sampling import category_of, is_whole_page, recipe_phrase
        from data.comic_variants import region_relations

        from data.comic_sampling import is_sparse
        if is_sparse(document, self.sparse_page_panels):
            return None  # the chain starts with detection, which sparse pages skip
        resolver = CompactResolver(document, self.catalog)
        eligible = self._eligible_entries(resolver, allow_drawn=False)
        whole = {}
        for family in ("detection", "counting"):
            for e in eligible.get(family, []):
                phrase = recipe_phrase(resolver, e[0], e[1])
                if is_whole_page(phrase):
                    whole.setdefault((family, category_of(phrase)), []).append(e)
        categories = [c for c in ("characters", "texts", "tails")
                      if ("detection", c) in whole and ("counting", c) in whole]
        structure = self._structure(resolver)
        if not categories or structure is None:
            return None
        category = categories[rng.randrange(len(categories))]
        tasks = []
        for family in ("detection", "counting"):
            options = whole[(family, category)]
            recipe, question, _, _ = options[rng.randrange(len(options))]
            task = resolver.resolve(recipe, question)
            task.update(category=category, chain=True, recipe_index=recipe, question_index=question)
            tasks.append(task)
        relation = region_relations(structure, "tail_links" if category == "tails" else "speaker_links", rng)
        if relation is not None:
            relation.update(chain=True)
            tasks.append(relation)
        return tasks


def render_messages_with_spec(task, page_count, answer_format="json", rng=None, coordinate_format="",
                              pool="sft"):
    """Return (messages, format actually used). Only explicit task input enters
    the prompt; hidden annotations never do. ``rng`` picks the format wording/layout
    and, for one page, whether the image gets a "Page 1:" label. ``page_count`` is
    the number of images; ``task["image_labels"]`` overrides the page labels."""
    from data.comic_formats import render_answer_with_spec

    rng = rng or random.Random(0)
    instruction, answer, used, spec = render_answer_with_spec(task["output"], answer_format, rng,
                                                              task.get("family"), coordinate_format, pool)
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
            {"role": "assistant", "content": [{"type": "text", "text": answer}]}], used, spec


def render_messages(task, page_count, answer_format="json", rng=None, coordinate_format=""):
    """Return (messages, format actually used); see render_messages_with_spec."""
    messages, used, _ = render_messages_with_spec(task, page_count, answer_format, rng, coordinate_format)
    return messages, used


def messages_for(task, page_count, answer_format="json", rng=None):
    return render_messages(task, page_count, answer_format, rng)[0]


def render_conversation(tasks, page_count, formats, rng=None, coordinate_format=""):
    """Multi-turn messages: the first turn carries the images exactly as in
    render_messages; later turns ask further questions about the same images.
    ``formats``: one answer format per task. Returns (messages, formats used)."""
    from data.comic_formats import render_answer

    rng = rng or random.Random(0)
    messages, used = render_messages(tasks[0], page_count, formats[0], rng, coordinate_format)
    used = [used]
    for task, answer_format in zip(tasks[1:], formats[1:]):
        instruction, answer, actual = render_answer(task["output"], answer_format, rng, task.get("family"),
                                                    coordinate_format)
        prompt = task["instruction"]
        if task.get("input"):
            prompt += "\nReference data: " + json.dumps(task["input"], ensure_ascii=False, allow_nan=False)
        messages += [{"role": "user", "content": [{"type": "text", "text": prompt + "\n" + instruction}]},
                     {"role": "assistant", "content": [{"type": "text", "text": answer}]}]
        used.append(actual)
    return messages, used
