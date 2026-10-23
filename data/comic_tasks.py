"""Task selection and prompt construction; no torch/model dependency."""
from __future__ import annotations

import hashlib
import json
import math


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
                 max_attempts=8):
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
        configured = weights_for(self.sizer.config, context_weights or None)
        self.context_weights = {cap: w for cap, w in configured.items() if cap <= seq_len and w > 0}
        if not self.context_weights:
            raise ValueError("No enabled catalog context bucket fits data.seq_len.")
        self.page_probabilities = tuple(page_probabilities)
        self.max_attempts = max_attempts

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
        recipe, question, length = rng.choice(families[family])
        task = resolver.resolve(recipe, question)
        if task["family"] != family:
            raise ValueError("context_index family does not match resolved recipe")
        task.update(context_bucket=cap, requested_pages=requested, requested_context=cap,
                    estimated_context_tokens=length,
                    recipe_index=recipe, question_index=question)
        return task, 1, requested != 1


def messages_for(task, page_count, answer_format="json"):
    """Only explicit task input enters the prompt; hidden annotations never do."""
    prompt = task["instruction"]
    if task.get("input"):
        prompt += "\nReference data: " + json.dumps(task["input"], ensure_ascii=False, allow_nan=False)
    if answer_format == "normal":
        output = task["output"]
        prompt += ("\nReturn the answer directly as plain text." if isinstance(output, str)
                   else "\nReturn the canonical answer as JSON, preserving its structure.")
        answer = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, allow_nan=False)
    elif answer_format == "list":
        prompt += "\nReturn a JSON list containing the complete canonical answer as its only element."
        answer = json.dumps([task["output"]], ensure_ascii=False, allow_nan=False)
    elif answer_format == "json":
        prompt += "\nReturn the answer as a JSON value, without a Markdown code block."
        answer = json.dumps(task["output"], ensure_ascii=False, allow_nan=False)
    elif answer_format in ("dictionary", "wrapped"):
        prompt += '\nReturn a JSON object with the single key "answer".'
        answer = json.dumps({"answer": task["output"]}, ensure_ascii=False, allow_nan=False)
    else:
        raise ValueError(f"Unsupported answer format: {answer_format}")
    content = []
    for i in range(page_count):
        content.extend([{"type": "text", "text": f"Page {i + 1}:"}, {"type": "image"}])
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]}]
