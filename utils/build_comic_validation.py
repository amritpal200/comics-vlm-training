"""Build a fixed, family-balanced validation manifest. CPU only; no training."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset-root", help="Override the config's dataset path")
    parser.add_argument("--catalog", help="Override the shared task catalog path")
    parser.add_argument("--model-dir", help="Local model/processor snapshot (no weights are loaded)")
    parser.add_argument("--per-family", type=int, default=160,
                        help="Examples per family (default: 160; 5,120 across 32 families)")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-pages", type=int, default=0, help="Metadata scan limit; 0 scans all val TARs")
    parser.add_argument("--families", nargs="+", help="Optional explicit family subset for debugging")
    parser.add_argument("--allow-partial", action="store_true", help="Accept reported family shortages")
    args = parser.parse_args()
    out = Path(args.output)
    report_path = out.with_suffix(out.suffix + ".report.json")
    if out.exists() or report_path.exists():
        parser.error("Output or report already exists; choose a new versioned filename")

    from transformers import AutoProcessor
    from data.task_encoder_factory import build_task_encoder
    from data.comic_validation import build_manifest
    from train.config import Config
    from train.config_manager import ConfigManager
    from train.logger import init_logger

    init_logger()
    config = ConfigManager(Config).parse_args(["--config", args.config])
    if args.model_dir:
        config.training.model_dir = args.model_dir
    data = replace(config.data, tokens_per_microbatch=config.data.seq_len)
    if args.dataset_root:
        data.comic_root = data.data_path = args.dataset_root
    if args.catalog:
        data.comic_catalog = args.catalog
    processor = AutoProcessor.from_pretrained(config.training.model_dir, local_files_only=True,
                                             max_pixels=1048576)
    if config.training.chat_template not in ("", "NULL"):
        processor.chat_template = Path(config.training.chat_template).read_text()
    hf = json.loads((Path(config.training.model_dir) / "config.json").read_text())
    encoder, _ = build_task_encoder(data, processor, image_token_id=hf["image_token_id"],
                                    video_token_id=hf.get("video_token_id"),
                                    spatial_merge_size=hf["vision_config"]["spatial_merge_size"], split="val")
    manifest = build_manifest(encoder, per_family=args.per_family, seed=args.seed,
                              max_pages=args.max_pages, families=args.families,
                              progress=lambda message: print(message, flush=True))
    out.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x") as stream:
        json.dump(manifest["report"], stream, indent=2)
        stream.write("\n")
    print(f"Report: {report_path}")
    if not manifest["entries"]:
        raise SystemExit("No eligible examples; manifest was not written")
    if manifest["report"]["shortages"] and not args.allow_partial:
        raise SystemExit("Family shortages found. Review the report; use a new output filename and "
                         "--allow-partial to accept them, or broaden the scan")
    with out.open("x") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Saved {len(manifest['entries'])} fixed examples: {out}")
    print("Train with: --data.comic-val-manifest <path-to-this-manifest>")


if __name__ == "__main__":
    main()
