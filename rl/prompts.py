"""RL prompt set (post_training/00_RL_GENERAL.md, R0.3).

An item stores page references (TAR offsets, no image copies), the resolved task, its
family/group, a seed and whether the reference character is given as a crop. The answer
format and format pool are drawn when the item is used (`materialize`), so the share of
RL formats can change during training. Only training-split TARs are read.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import random

# RL group -> (target share, families). Multi-page families are used for 2-4 page windows.
RL_GROUPS = {
    "detection": (0.30, ("detection", "detection_multi")),
    "graph": (0.15, ("graph_speaker", "graph_tail", "graph_groups")),
    "counting": (0.15, ("counting", "counting_grounded", "sequence_counting", "sequence_page_counts")),
    "links": (0.12, ("speaker_pairs", "tail_pairs", "identity_pairs", "speaker_links", "tail_links")),
    "retrieval": (0.10, ("identity_retrieval", "identity_retrieval_crop")),
    "ocr": (0.08, ("ocr", "transcription", "panel_text", "sequence_transcription")),
    "identity": (0.05, ("character_identity",)),
    "selection": (0.05, ("panel_selection", "panel_navigation", "caption_selection", "sequence_navigation",
                         "reading_order")),
}
# RL on e04 (rd_e04_dapo): the end-to-end answers e04 learned (box pairs, groups of boxes) get
# their own group, so RL keeps and improves them; DAPO alone lost them (e2e speaker 0.43 -> 0.01).
RL_GROUPS_E04 = {
    "detection": (0.21, ("detection", "detection_multi")),
    "e2e": (0.25, ("e2e_speaker_pairs", "e2e_tail_pairs", "e2e_character_groups")),
    "links": (0.14, ("speaker_pairs", "tail_pairs", "identity_pairs", "speaker_links", "tail_links")),
    "counting": (0.11, ("counting", "counting_grounded", "sequence_counting", "sequence_page_counts")),
    "graph": (0.08, ("graph_speaker", "graph_tail", "graph_groups")),
    "retrieval": (0.08, ("identity_retrieval", "identity_retrieval_crop")),
    "ocr": (0.07, ("ocr", "transcription", "panel_text", "sequence_transcription")),
    "identity": (0.03, ("character_identity",)),
    "selection": (0.03, ("panel_selection", "panel_navigation", "caption_selection", "sequence_navigation",
                         "reading_order")),
}
# e2e weight 0.25 builds ~20% (not every page has links, tails or two characters).
RECIPES = {"v1": RL_GROUPS, "e04": RL_GROUPS_E04}
MULTI_FAMILIES = {"sequence_counting", "sequence_page_counts", "sequence_transcription", "sequence_navigation"}
DENSE_GROUPS = ("detection", "graph", "e2e")
DENSE_OBJECTS = 15
FAMILY_GROUP = {f: g for groups in RECIPES.values() for g, (_, families) in groups.items() for f in families}
_VARIANT_BASE = {"graph_speaker": "speaker_links", "graph_tail": "tail_links", "graph_groups": "character_identity",
                 "speaker_pairs": "speaker_links", "tail_pairs": "tail_links", "identity_pairs": "character_identity",
                 "e2e_speaker_pairs": "speaker_links", "e2e_tail_pairs": "tail_links",
                 "e2e_character_groups": "character_identity"}


def _windows(run, rng, multi_share):
    """Yield (start, count) page windows over a run of consecutive training pages."""
    from comic_maestro.instructions.multipage import consecutive
    for start in range(len(run)):
        count = 1
        if rng.random() < multi_share:
            count = rng.choice((2, 3, 4))
            if start + count > len(run) or any(not consecutive(run[i]["document"], run[i + 1]["document"])
                                               for i in range(start, start + count - 1)):
                count = 1
        yield start, count


class ItemBuilder:
    """Resolve one RL item for a page window; reuses the SFT task selector machinery."""

    def __init__(self, catalog, tokenizer, seq_len=30720, sparse_page_panels=2, recipe="v1"):
        from data.comic_tasks import TaskSelector
        self.catalog = catalog
        self.selector = TaskSelector(catalog, tokenizer, seq_len=seq_len, page_probabilities=(1., 0., 0., 0.),
                                     context_weights={4096: 1., 8192: 1., 12288: 1., 20480: 1., 28672: 1.},
                                     identity_pair_share=1.0, identity_positive_share=0.5,
                                     sparse_page_panels=sparse_page_panels)
        self.groups = RECIPES[recipe]

    def build(self, documents, rng, *, excluded=()):
        """(family, group, task, crop, pages used) for the window, or None if nothing fits.
        The group is drawn by its target share (x2 for detection/graph on dense pages); all
        families of the group are tried before another group, so group shares stay near
        their targets. A multi-page window whose group has no multi-page family is used
        as its first page only."""
        from data.comic_sampling import is_sparse, object_count
        multi = len(documents) > 1
        dense = (object_count(documents[0]) or 0) > DENSE_OBJECTS
        sparse = is_sparse(documents[0], self.selector.sparse_page_panels)
        weights = {g: share * (2.0 if g in DENSE_GROUPS and dense else 1.0) for g, (share, _) in self.groups.items()}
        while weights:
            groups = sorted(weights)
            group = rng.choices(groups, weights=[weights[g] for g in groups])[0]
            del weights[group]
            families = [f for f in self.groups[group][1] if f not in excluded
                        and not (sparse and (f in ("detection", "detection_multi") or f.startswith("e2e_")))]
            multi_families = [f for f in families if f in MULTI_FAMILIES]
            if multi and multi_families:
                candidates, pages = multi_families, documents
            else:
                candidates, pages = [f for f in families if f not in MULTI_FAMILIES], documents[:1]
            rng.shuffle(candidates)
            for family in candidates:
                task = self._task(pages, family, rng)
                if task is not None:
                    return family, group, task[0], task[1], len(pages)
        return None

    def _task(self, documents, family, rng):
        from comic_maestro.instructions.multipage import TaskTooLarge
        from data.comic_multipage import TrainingMultiPageResolver
        from data.comic_resolver import TrainingCompactResolver
        from data.comic_tasks import NoTask
        from data.comic_variants import graph_relations, grounded_count, region_relations
        sel = self.selector
        try:
            if family in MULTI_FAMILIES:
                resolver = TrainingMultiPageResolver(documents, self.catalog, context_sizer=sel.sizer)
                choices = resolver.available().get(family)
                if not choices:
                    return None
                task = resolver.resolve(family, rng.choice(choices), rng.randrange(len(resolver.templates[family])))
                if family == "sequence_transcription" and not any(task["output"] or []):
                    return None
                return task, False
            resolver = TrainingCompactResolver(documents[0], self.catalog)
            eligible = sel._eligible_entries(resolver, allow_drawn=False)
            if family == "detection_multi":
                combined = sel._combined_detection(resolver, rng)
                return (combined[0], False) if combined else None
            if family.startswith("e2e_"):
                from data.comic_assoc import box_pairs
                structure = sel._structure(resolver)
                task = box_pairs(structure, _VARIANT_BASE[family], rng) if structure else None
                return (task, False) if task is not None and task["family"] == family else None
            if family in ("graph_speaker", "graph_tail", "graph_groups", "speaker_pairs", "tail_pairs", "identity_pairs"):
                structure = sel._structure(resolver)
                if structure is None:
                    return None
                build = graph_relations if family.startswith("graph_") else region_relations
                task = build(structure, _VARIANT_BASE[family], rng)
                return (task, False) if task is not None and task["family"] == family else None
            base = {"counting_grounded": "counting", "identity_retrieval_crop": "identity_retrieval"}.get(family, family)
            entries = eligible.get(base)
            if not entries:
                return None
            if base == "character_identity":
                entries = [e for e in entries if sel._is_identity_pair(resolver, e[0], e[1])]  # yes/no only
                if not entries:
                    return None
                recipe, question, length, task = sel._balanced_identity(resolver, [e[:3] for e in entries], rng)
                return task, False
            (recipe, question, _, _), category = sel._pick_entry(resolver, base, entries, rng)
            task = resolver.resolve(recipe, question)
            task["category"] = category
            if family == "counting_grounded":
                structure = sel._structure(resolver)
                variant = grounded_count(task, structure, category, rng) if structure else None
                return (variant, False) if variant else None
            if family == "identity_retrieval_crop":
                return (task, True) if task.get("reference_mode") == "coordinates" else None
            if family in ("ocr", "transcription", "panel_text") and not task["output"]:
                return None  # a page without text has no answer to score
            return task, False
        except (NoTask, TaskTooLarge, ValueError, KeyError):
            return None


def build_items(root, catalog, tokenizer, *, shards, count, seed=0, multi_share=0.2, sparse_page_panels=2,
                excluded=(), progress=None, recipe="v1"):
    """Yield up to `count` RL items from page windows of the given training TARs."""
    from data.comic_validation import tar_pages
    rng = random.Random(seed)
    builder = ItemBuilder(catalog, tokenizer, sparse_page_panels=sparse_page_panels, recipe=recipe)
    shards = list(shards)
    rng.shuffle(shards)
    made = 0
    for shard in shards:
        run = [item for item in tar_pages(root, shard)
               if "image" in item and isinstance(item.get("document"), dict) and item["document"].get("tasks")]
        for start, n in _windows(run, rng, multi_share):
            pages = run[start:start + n]
            item_seed = rng.getrandbits(63)
            built = builder.build([p["document"] for p in pages], random.Random(item_seed), excluded=excluded)
            if built is None:
                continue
            family, group, task, crop, used = built
            pages = pages[:used]
            yield {"id": f"{shard}:{pages[0]['index']}:{len(pages)}:{made}", "family": family, "group": group,
                   "pages": [{k: p[k] for k in ("key", "index", "shard", "json", "image")} for p in pages],
                   "task": task, "crop": crop, "seed": item_seed}
            made += 1
            if progress:
                progress(made)
            if made >= count:
                return


def write_items(path, items):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    n = 0
    with gzip.open(temporary, "wt") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            n += 1
    temporary.replace(path)
    return n


def read_items(paths):
    for path in paths:
        with gzip.open(path, "rt") as handle:
            for line in handle:
                yield json.loads(line)


def materialize(item, root, *, pool="sft", coordinate_format="integer", max_image_size=960):
    """Load the pages and render the prompt. Returns dict(messages (user turn only), images,
    task, spec, answer) or None when the item cannot be used (e.g. crop too small)."""
    from data.comic_formats import FORMATS
    from data.comic_tasks import render_messages_with_spec
    from data.comic_validation import load_pages
    from data.comic_variants import crop_query
    from data.energon_dataloader import pad_to_aspect_ratio
    from PIL import Image

    rng = random.Random(item["seed"])
    pages = load_pages(root, [dict(p) for p in item["pages"]], verify=False)
    images = []
    for page in pages:
        image = page.image.convert("RGB")
        if list(image.size) != page.document["tasks"]["metadata"]["image_size"]:
            raise ValueError("image size disagrees with task coordinates")
        images.append(image)
    task = dict(item["task"])
    if item.get("crop"):
        result = crop_query(task, images[0], rng)
        if result is None:
            return None
        task, crop = result
        images.append(crop)
    resized = []
    for image in images:
        w, h = image.size
        scale = min(1.0, max_image_size / max(w, h))
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        image = image.resize(size, Image.Resampling.BICUBIC) if size != image.size else image
        # Letterbox slivers (e.g. a thin character crop) like the training loader: the processor
        # rejects aspect ratios above 200 (rb_gspo job 48247914 crashed on 240:1 at batch 117).
        resized.append(pad_to_aspect_ratio(image))
    answer_format = rng.choice(FORMATS)
    messages, used, spec = render_messages_with_spec(task, len(resized), answer_format, rng,
                                                     coordinate_format, pool)
    return {"messages": messages[:1], "answer": messages[1]["content"][0]["text"], "images": resized,
            "task": task, "spec": spec, "family": item["family"], "group": item["group"], "pool": pool,
            "id": item["id"]}
