"""Build the RL prompt set (rl/prompts.py) from training (or validation) TARs. CPU only.

  python utils/build_rl_prompts.py --root <dataset> --catalog <catalog.json> --model-dir <model> \
      --output <dir> --count 300000 --workers 32 [--split train] [--exclude family ...]

Writes <dir>/items-NNN.jsonl.gz (one part per worker) and <dir>/manifest.json (settings,
counts per family/group/pages). Items reference pages by TAR offsets; no images are copied.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from multiprocessing import Pool
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def work(job):
    index, shards, count, a = job
    from comic_maestro.instructions.compact import TaskCatalog
    from transformers import AutoTokenizer
    from rl.prompts import build_items, write_items
    catalog = TaskCatalog.load(a.catalog)
    tokenizer = AutoTokenizer.from_pretrained(a.model_dir)
    items = build_items(a.root, catalog, tokenizer, shards=shards, count=count, seed=a.seed * 1000 + index,
                        multi_share=a.multi_share, sparse_page_panels=a.sparse_page_panels, excluded=a.exclude,
                        recipe=a.recipe)
    counts = Counter()

    def counted():
        for item in items:
            counts[("family", item["family"])] += 1
            counts[("group", item["group"])] += 1
            counts[("pages", len(item["pages"]))] += 1
            yield item
    path = Path(a.output) / f"items-{index:03d}.jsonl.gz"
    n = write_items(path, counted())
    return path.name, n, counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--catalog", required=True)
    p.add_argument("--model-dir", required=True, help="Tokenizer for task length estimates")
    p.add_argument("--output", required=True)
    p.add_argument("--count", type=int, default=300000)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--split", default="train", choices=["train", "val"])
    p.add_argument("--max-shards", type=int, default=0, help="Use only this many TARs (0 = all)")
    p.add_argument("--multi-share", type=float, default=0.2)
    p.add_argument("--sparse-page-panels", type=int, default=2)
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--recipe", default="v1", choices=["v1", "e04"],
                   help="Group shares (rl/prompts.py RECIPES): v1 = RA/RB/RC, e04 = with end-to-end answers")
    a = p.parse_args()
    from data.comic_stream import read_splits
    import random
    out = Path(a.output)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Output exists and is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    shards = list(read_splits(a.root)[a.split])
    random.Random(a.seed).shuffle(shards)
    if a.max_shards:
        shards = shards[:a.max_shards]
    workers = max(1, min(a.workers, len(shards)))
    jobs = [(i, shards[i::workers], -(-a.count // workers), a) for i in range(workers)]
    total, counts = 0, Counter()
    with Pool(workers) as pool:
        for name, n, c in pool.imap_unordered(work, jobs):
            total += n
            counts.update(c)
            print(f"{name}: {n} items (total {total})", flush=True)
    manifest = {"version": 1, "split": a.split, "items": total, "settings": {k: v for k, v in vars(a).items()},
                "parts": sorted(p.name for p in out.glob("items-*.jsonl.gz")),
                "families": {k[1]: v for k, v in sorted(counts.items()) if k[0] == "family"},
                "groups": {k[1]: v for k, v in sorted(counts.items()) if k[0] == "group"},
                "pages": {str(k[1]): v for k, v in sorted(counts.items()) if k[0] == "pages"}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("items", "groups", "pages")}, indent=1))


if __name__ == "__main__":
    main()
