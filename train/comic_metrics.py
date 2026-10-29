"""Counters for batches actually consumed by the trainer, not worker prefetch."""
from collections import Counter


class ComicMetrics:
    def __init__(self):
        self.total = Counter()
        self.window = Counter()

    def add(self, records, padded_tokens):
        counts = Counter(examples=len(records), padding_tokens=padded_tokens - sum(r["tokens"] for r in records))
        for record in records:
            counts["page_pairs"] += record["pages"]
            for key in ("vision_tokens", "text_tokens", "assistant_tokens", "tokens", "page_fallback"):
                counts[key] += record[key]
            counts["context_fallback"] += record["context"] != record["requested_context"]
            # Multi-turn samples count every turn's family/format (single turn: one each).
            families = record.get("families") or [record["family"]]
            formats = record.get("formats") or [record["format"]]
            counts["turns"] += len(families)
            counts.update(f"family/{f}" for f in families)
            counts.update(f"format/{f}" for f in formats)
            counts.update(f"group/{g}" for g in record.get("groups") or [])
            counts["chain_samples"] += record.get("chain", 0)
            if record.get("density"):
                counts[f"density/{record['density']}"] += 1
                counts[f"density_localization/{record['density']}"] += sum(
                    g == "localization" for g in record.get("groups") or [])
            for axis in ("pages", "requested_pages", "context", "requested_context"):
                counts[f"{axis}/{record[axis]}"] += 1
            counts.update({f"skips/{k}": v for k, v in record.get("skips", {}).items()})
            for family, n in (record.get("link_tokens") or {}).items():   # e04 link-weighted tokens
                counts[f"link_tokens/{family}"] += n
        self.total.update(counts)
        self.window.update(counts)

    def state_dict(self):
        return {"total": dict(self.total), "window": dict(self.window)}

    def load_state_dict(self, state):
        self.total = Counter(state["total"])
        self.window = Counter(state["window"])

    @staticmethod
    def combine(states):
        total, window = Counter(), Counter()
        for state in states:
            total.update(state["total"])
            window.update(state["window"])
        metrics = {f"data/total/{k}": v for k, v in total.items()}
        metrics.update({f"data/window/{k}": v for k, v in window.items()})
        for key in total:
            axis = key.split("/")[0]
            if axis in {"family", "format", "group", "pages", "requested_pages", "context", "requested_context"}:
                # Per-turn axes are shares of turns; per-sample axes of examples (equal
                # for single-turn data).
                unit = "turns" if axis in {"family", "format", "group"} and total.get("turns") else "examples"
                metrics[f"sampling/observed/{key}"] = window[key] / max(1, window[unit] or window["examples"])
                # Percentages use the globally summed counts, not an average of rank
                # percentages (ranks can consume different counts).
                metrics[f"data/percent/{key}"] = 100 * total[key] / max(1, total[unit])
                metrics[f"data/window_percent/{key}"] = 100 * window[key] / max(1, window[unit] or window["examples"])
        if total.get("turns"):
            metrics["data/turns_per_sample"] = total["turns"] / max(1, total["examples"])
            metrics["data/vision_token_share"] = total["vision_tokens"] / max(1, total["tokens"])
        for key in total:
            if key.startswith("density_localization/"):
                bucket = key.split("/", 1)[1]
                metrics[f"data/localization_per_sample/{bucket}"] = total[key] / max(1, total[f"density/{bucket}"])
        return metrics


def sampling_metrics(data, families):
    """Weights are conditional on eligible tasks; they are not global marginals."""
    values = {f"sampling/target/pages/{i}": p for i, p in enumerate([
        data.comic_single_page_probability, data.comic_double_page_probability,
        data.comic_triple_page_probability, data.comic_quadruple_page_probability], 1)}
    weights = {"panel_masked_caption": .2, "sequence_panel_masked_caption": .2,
               "sequence_masked_caption": .2, **data.comic_family_weights}
    for family in set(families) | set(weights):
        values[f"sampling/task_weight/{family}"] = weights.get(family, 1.)
    if data.comic_context_weights:
        total = sum(data.comic_context_weights.values())
        for cap, weight in data.comic_context_weights.items():
            values[f"sampling/target/context/{cap}"] = weight / total
    if data.comic_answer_format == "mixed":
        total = sum(data.comic_format_weights.values())
        for name, weight in data.comic_format_weights.items():
            values[f"sampling/target/format/{name}"] = weight / total
    else:
        values[f"sampling/target/format/{data.comic_answer_format}"] = 1.
    values["sampling/adaptive_enabled"] = int(bool(getattr(data, "comic_adaptive_family_weights", False)))
    return values


def training_snapshot(trainer):
    import torch
    data = trainer.data_args
    if trainer.comic_metrics is None or (trainer.global_step % data.comic_metrics_interval
                                        and trainer.global_step != trainer.training_args.total_steps):
        return {}
    local = trainer.comic_metrics.state_dict()
    if trainer.dp_mesh is not None:
        states = [None] * trainer.dp_size
        torch.distributed.all_gather_object(states, local, group=trainer.dp_mesh.get_group())
    else:
        states = [local]
    metrics = ComicMetrics.combine(states)
    trainer.comic_metrics.window.clear()
    families = [key.removeprefix("data/total/family/") for key in metrics
                if key.startswith("data/total/family/")]
    metrics.update(sampling_metrics(data, families))
    gib = 1024 ** 3
    hardware = {
        "allocated_gib": torch.cuda.memory_allocated(trainer.device) / gib,
        "reserved_gib": torch.cuda.memory_reserved(trainer.device) / gib,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(trainer.device) / gib,
    }
    # NVML telemetry is optional; report its availability instead of fake zeros.
    for name, function in (("utilization_pct", "utilization"), ("temperature_c", "temperature"),
                           ("power_mw", "power_draw")):
        try:
            hardware[name] = getattr(torch.cuda, function)(trainer.device)
        except Exception:  # Optional NVML telemetry must not stop training.
            pass
    hardware["utilization_available"] = int("utilization_pct" in hardware)
    devices = [None] * trainer.world_size
    if trainer.world_size > 1:
        torch.distributed.all_gather_object(devices, hardware)
    else:
        devices = [hardware]
    for rank, readings in enumerate(devices):
        metrics.update({f"gpu/rank_{rank}/{k}": v for k, v in readings.items()})
    return metrics


def validation_metrics(groups):
    combined = {}
    for group in groups:
        for name, values in group.items():
            aggregate = combined.setdefault(name, [0., 0., 0., 0.])
            for i, value in enumerate(values):
                aggregate[i] += value
    metrics = {}
    for name, (loss, tokens, correct, examples) in combined.items():
        metrics.update({f"val/{name}/loss": loss / max(1, tokens),
                        f"val/{name}/teacher_forced_token_accuracy": correct / max(1, tokens),
                        f"val/{name}/assistant_tokens": tokens,
                        f"val/{name}/examples": examples})
    for name, (loss, tokens, _, _) in combined.items():
        # e04: share of a family's (unweighted) validation loss that comes from link tokens
        if name.startswith("link/") and f"family/{name[5:]}" in combined:
            metrics[f"val/link_loss_share/{name[5:]}"] = loss / max(1e-9, combined[f"family/{name[5:]}"][0])
    families = [values for name, values in combined.items()
                if name.startswith("family/") and values[1] > 0]
    if families:
        metrics["val/macro_family_loss"] = sum(v[0] / v[1] for v in families) / len(families)
        metrics["val/macro_family_token_accuracy"] = sum(v[2] / v[1] for v in families) / len(families)
        metrics["val/families_evaluated"] = len(families)
    return metrics
