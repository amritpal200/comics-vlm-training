"""User-run index builder and bounded model-input inspection. Never trains."""
from __future__ import annotations

import argparse
from itertools import islice
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def inspect(args):
    from dataclasses import replace
    from collections import Counter
    from transformers import AutoProcessor
    from megatron.energon import WorkerConfig, get_loader, SkipSample
    from megatron.energon.errors import reraise_exception
    from megatron.energon.dataset_config import get_dataset_from_config
    from megatron.energon.flavors.webdataset.sample_decoder import SampleDecoder
    from data.comic_encoder import cooker_comics
    from data.comic_tasks import fixed_seed, NoTask
    from data.task_encoder_factory import build_task_encoder
    from train.config import Config
    from train.config_manager import ConfigManager
    from train.logger import init_logger

    init_logger()
    config = ConfigManager(Config).parse_args(["--config", args.config])
    data = replace(config.data)
    if args.force_pages is not None:
        data.comic_multi_probability = 0. if args.force_pages == 1 else 1.
        data.comic_three_probability = 1. if args.force_pages == 3 else 0.
    processor = AutoProcessor.from_pretrained(config.training.model_dir, local_files_only=True,
                                             max_pixels=1048576)
    if config.training.chat_template not in ("", "NULL"):
        processor.chat_template = Path(config.training.chat_template).read_text()
    hf = json.loads((Path(config.training.model_dir) / "config.json").read_text())
    encoder, _ = build_task_encoder(data, processor, image_token_id=hf["image_token_id"],
                                    video_token_id=hf.get("video_token_id"),
                                    spatial_merge_size=hf["vision_config"]["spatial_merge_size"],
                                    split=args.split)
    worker = WorkerConfig(rank=0, world_size=1, num_workers=0,
                          global_error_handler=reraise_exception)
    dataset = get_dataset_from_config(data.comic_root, split_part=args.split, training=False,
                                     worker_config=worker, decoder=SampleDecoder(image_decode="pil"))
    loader = get_loader(dataset.build())
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    records = []
    try:
        for raw in islice(loader, args.max_anchors):
            counts["anchors"] += 1
            try:
                cooked, task, keys = encoder.make_sample(
                    cooker_comics(raw), seed=fixed_seed(data.val_seed, raw["__key__"], args.split))
                if args.force_pages is not None and len(keys) != args.force_pages:
                    counts["unavailable_page_count"] += 1
                    continue
                packed = encoder.encode_prepared_sample(cooked)
            except (SkipSample, NoTask):
                counts["skipped"] += 1
                continue
            number = len(records)
            images = cooked.images or [cooked.image]
            paths = []
            for page, image in enumerate(images, 1):
                path = out / f"sample-{number:03d}-page-{page}.png"
                encoder.prepare_image(image).save(path)
                paths.append(path.name)
            record = {"key": raw["__key__"], "page_keys": keys, "family": task["family"],
                      "messages": cooked.messages, "render": task.get("render"),
                      "preview_images": paths, "tokens": packed.length,
                      "supervised_tokens": int((packed.labels != -100).sum()),
                      "estimated_tokens": task["estimated_context_tokens"],
                      "image_grids": packed.image_grid_thw.tolist()}
            (out / f"sample-{number:03d}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n")
            records.append(record)
            counts[f"{len(keys)}_pages"] += 1
            counts["family:" + task["family"]] += 1
            print(f"{number}: {task['family']}, {len(keys)} page(s), {packed.length} tokens", flush=True)
            if len(records) >= args.samples:
                break
        summary = {"counts": dict(counts), "encoder_counts": dict(encoder.counts),
                   "examples": len(records)}
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        if not records:
            raise RuntimeError("No valid examples found; inspect settings and context limit.")
    finally:
        if encoder._index is not None:
            encoder._index.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index")
    index.add_argument("--root", required=True)
    index.add_argument("--catalog", required=True)
    index.add_argument("--output", required=True)
    index.add_argument("--overwrite", action="store_true")
    preview = commands.add_parser("inspect")
    preview.add_argument("--config", required=True)
    preview.add_argument("--split", choices=["train", "val", "test"], default="val")
    preview.add_argument("--output", required=True)
    preview.add_argument("--samples", type=int, default=12)
    preview.add_argument("--max-anchors", type=int, default=200)
    preview.add_argument("--force-pages", type=int, choices=[1, 2, 3])
    args = parser.parse_args()
    if args.command == "inspect" and (args.samples < 1 or args.max_anchors < 1):
        parser.error("--samples and --max-anchors must be positive")
    if args.command == "index":
        from data.comic_index import build_index
        result = build_index(args.root, args.output, args.catalog, overwrite=args.overwrite)
        print(json.dumps(result, indent=2))
    else:
        inspect(args)


if __name__ == "__main__":
    main()
