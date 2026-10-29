"""Association validation manifest for e04 (Code_trainVLM/sft/d_assoc.md): a copy of an
existing manifest (e.g. v3, so the 29 trained families stay comparable with e02) plus
--per-family frozen examples of every association family, built from the same validation
pages:

  inline graphs   graph_inline_full / _speaker / _tail / _identity
  box pairs       e2e_speaker_pairs / e2e_tail_pairs / e2e_character_groups
  edge lists      graph_speaker / graph_tail / graph_groups (e02 layout)
  ID pairs        speaker_pairs / tail_pairs / identity_pairs

With the e04 config, validation then also logs val/link/<family>/* (loss on link-value
tokens) and val/link_loss_share/<family>. CPU only; no training.

  python utils/build_assoc_validation.py --config configs/mn5/experiments/e04_assoc.toml \\
      --base <v3 manifest> --output <v4 manifest> [--per-family 80] \\
      [--dataset-root <local root>] [--catalog <catalog>] [--model-dir <processor dir>]
"""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FAMILIES = ("graph_inline_full", "graph_inline_speaker", "graph_inline_tail", "graph_inline_identity",
            "e2e_speaker_pairs", "e2e_tail_pairs", "e2e_character_groups",
            "graph_speaker", "graph_tail", "graph_groups", "speaker_pairs", "tail_pairs", "identity_pairs")
_TRIGGER = {"graph_inline_speaker": "speaker_links", "graph_inline_tail": "tail_links",
            "graph_inline_identity": "character_identity", "e2e_speaker_pairs": "speaker_links",
            "e2e_tail_pairs": "tail_links", "e2e_character_groups": "character_identity",
            "graph_speaker": "speaker_links", "graph_tail": "tail_links", "graph_groups": "character_identity",
            "speaker_pairs": "speaker_links", "tail_pairs": "tail_links", "identity_pairs": "character_identity"}


def build_task(family, structure, rng):
    from data.comic_assoc import box_pairs, inline_graph
    from data.comic_variants import graph_relations, region_relations
    if family == "graph_inline_full":
        task = inline_graph(structure, "speaker_links", rng, full_share=1.0)
    elif family.startswith("graph_inline_"):
        task = inline_graph(structure, _TRIGGER[family], rng, full_share=0.0)
    elif family.startswith("e2e_"):
        task = box_pairs(structure, _TRIGGER[family], rng)
    elif family.startswith("graph_"):
        task = graph_relations(structure, _TRIGGER[family], rng)
        if task is not None:
            task["assoc"] = {"layout": "edges", "trigger": _TRIGGER[family]}
    else:
        task = region_relations(structure, _TRIGGER[family], rng)
    return task if task is not None and task["family"] == family else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--base", required=True, help="Existing manifest to extend (same encoding policy)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-family", type=int, default=80)
    parser.add_argument("--per-page", type=int, default=2, help="At most this many families from one page")
    parser.add_argument("--seed", type=int, default=4321)
    parser.add_argument("--dataset-root")
    parser.add_argument("--catalog")
    parser.add_argument("--model-dir")
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        parser.error("Output already exists; choose a new versioned filename")

    from comic_maestro.instructions.context import bucket
    from transformers import AutoProcessor
    from data.comic_formats import FORMATS
    from data.comic_resolver import TrainingCompactResolver
    from data.comic_sampling import is_sparse
    from data.comic_tasks import NoTask, TaskSelector
    from data.comic_validation import digest, encoding_policy, load_pages
    from data.task_encoder_factory import build_task_encoder
    from train.config import Config
    from train.config_manager import ConfigManager

    config = ConfigManager(Config).parse_args(["--config", args.config])
    if args.model_dir:
        config.training.model_dir = args.model_dir
    data = replace(config.data, tokens_per_microbatch=config.data.seq_len)
    if args.dataset_root:
        data.comic_root = data.data_path = args.dataset_root
    if args.catalog:
        data.comic_catalog = args.catalog
    processor = AutoProcessor.from_pretrained(config.training.model_dir, local_files_only=True, max_pixels=1048576)
    if config.training.chat_template not in ("", "NULL"):
        processor.chat_template = Path(config.training.chat_template).read_text()
    hf = json.loads((Path(config.training.model_dir) / "config.json").read_text())
    encoder, _ = build_task_encoder(data, processor, image_token_id=hf["image_token_id"],
                                    video_token_id=hf.get("video_token_id"),
                                    spatial_merge_size=hf["vision_config"]["spatial_merge_size"], split="val")
    encoder._resources()
    base = json.loads(Path(args.base).read_text())
    if base["encoding_policy"] != encoding_policy(encoder):
        sys.exit("The base manifest's encoding policy differs from this config; extend a matching manifest")
    if base["catalog_sha256"] != encoder._catalog.sha256:
        sys.exit("The base manifest's catalog differs from this config's catalog")

    root, sizer, rng = Path(data.comic_root), encoder._selector.sizer, random.Random(args.seed)
    refs = {json.dumps(e["pages"][0], sort_keys=True): e["pages"][0] for e in base["entries"]}
    pages = [refs[k] for k in sorted(refs)]
    rng.shuffle(pages)
    entries, accepted, report = [], Counter(), Counter()
    for ref in pages:
        if all(accepted[f] >= args.per_family for f in FAMILIES):
            break
        page = load_pages(root, [ref], verify=False)[0]
        report["pages"] += 1
        try:
            structure = TaskSelector._structure(None, TrainingCompactResolver(page.document, encoder._catalog))
        except NoTask as error:   # legacy annotation layout: training skips these pages too
            report[f"skipped/{error}"] += 1
            continue
        if structure is None:
            report["no_structure"] += 1
            continue
        sparse = is_sparse(page.document, data.comic_sparse_page_panels)
        used = 0
        for family in rng.sample(FAMILIES, len(FAMILIES)):   # spread families over many pages
            if used >= args.per_page:
                break
            if accepted[family] >= args.per_family or (sparse and not family.endswith("_pairs")):
                continue
            seed = rng.randrange(2 ** 32)
            task = build_task(family, structure, random.Random(seed))
            if task is None:
                continue
            length = sizer.length(task, 1)
            cap = bucket(length, sizer.config)
            if cap is None or cap > encoder.row_length:
                report[f"too_long/{family}"] += 1
                continue
            task.update(requested_pages=1, requested_context=cap, context_bucket=cap, estimated_context_tokens=length)
            answer_format = FORMATS[accepted[family] % len(FORMATS)]
            encoded, _, reason = encoder.encode_window([page], seed, fixed_task=task, fixed_format=answer_format)
            if encoded is None:
                report[f"rejected/{reason}"] += 1
                continue
            entry = {"family": family, "pages": [ref], "spec": {"kind": "assoc", "family": family},
                     "seed": seed, "task": task, "format": answer_format, "tokens": encoded.length}
            entry["id"] = digest(entry)
            entries.append(entry)
            accepted[family] += 1
            used += 1
            if encoded.loss_multiplier is not None:
                report[f"link_tokens/{family}"] += int((encoded.loss_multiplier > 1).sum())
        if report["pages"] % 200 == 0:
            print(f"{report['pages']} pages: {dict(accepted)}", flush=True)
    manifest = dict(base)
    manifest["entries"] = base["entries"] + entries
    manifest["assoc"] = {"base": str(args.base), "base_examples": len(base["entries"]), "seed": args.seed,
                         "per_family": args.per_family, "selected": dict(accepted), "report": dict(report)}
    shortages = {f: accepted[f] for f in FAMILIES if accepted[f] < args.per_family}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(manifest, stream)
    print(json.dumps({"added": dict(accepted), "total_entries": len(manifest["entries"]),
                      "shortages": shortages, "report": dict(report)}, indent=1))


if __name__ == "__main__":
    main()
