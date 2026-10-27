"""Fit per-group sampling multipliers for hierarchical sampling (data/comic_sampling.py).

Groups are missing on many pages (no tails, no links, no captions), so sampling a group
by its target share among the groups a page has gives a different achieved mix. This
CPU tool reads page JSONs (no images), records which groups each page / page window
offers, and finds multipliers m_g such that the expected achieved share of every group
equals its target, per phase. The result is a static JSON (comic_group_weights_file),
so sampling stays a pure function of the page and exact resume is unaffected.

  python utils/fit_comic_group_weights.py --root <dataset> --catalog <catalog.json> \
      --output assets/comic_group_weights.json [--pages 3000] [--density]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def page_documents(root, shards, limit, seed):
    """Up to `limit` page JSONs as runs of consecutive pages from random training shards."""
    rng = random.Random(seed)
    shards = list(shards)
    rng.shuffle(shards)
    for shard in shards:
        run = []
        with tarfile.open(Path(root) / shard) as tf:
            for member in tf:
                if member.isfile() and member.name.endswith(".json"):
                    run.append(json.load(tf.extractfile(member)))
                    if len(run) >= 40:
                        break
        yield run
        limit -= len(run)
        if limit <= 0:
            return


def fit(patterns, targets, iterations=200):
    """patterns: [(available groups, density)]; returns multipliers and achieved shares."""
    m = {g: 1.0 for g in targets}

    def achieved():
        share = {g: 0.0 for g in targets}
        for groups, density in patterns:
            w = {g: targets[g] * m[g] * density.get(g, 1.0) for g in groups}
            total = sum(w.values())
            for g, v in w.items():
                share[g] += v / total / len(patterns)
        return share
    for _ in range(iterations):
        share = achieved()
        for g in targets:
            if share[g] > 0:
                m[g] *= (targets[g] / share[g]) ** 0.5
        top = max(m.values())
        m = {g: v / top for g, v in m.items()}
    return m, achieved()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--catalog", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--pages", type=int, default=3000)
    p.add_argument("--windows", type=int, default=400, help="Multi-page windows to sample")
    p.add_argument("--density", action="store_true", help="Fit with the density multiplier on")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    from comic_maestro.instructions.compact import TaskCatalog
    from data.comic_multipage import TrainingMultiPageResolver
    from data.comic_resolver import TrainingCompactResolver
    from data.comic_sampling import (DENSITY_GROUPS, MULTI_GROUPS, SHARES, SINGLE_GROUPS,
                                     density_multiplier, family_group)
    from data.comic_stream import read_splits
    from data.comic_tasks import MASKED_FAMILIES

    catalog = TaskCatalog.load(a.catalog)
    single, multi = [], []
    rng = random.Random(a.seed)
    for run in page_documents(a.root, read_splits(a.root)["train"], a.pages, a.seed):
        for document in run:
            if not isinstance(document.get("tasks"), dict):
                continue
            resolver = TrainingCompactResolver(document, catalog)
            groups = {family_group(f) for families in resolver.tasks["context_index"].values()
                      for f, entries in families.items() if entries and f not in MASKED_FAMILIES}
            groups.discard(None)
            if groups:
                d = density_multiplier(document) if a.density else 1.0
                single.append((groups, {g: d for g in DENSITY_GROUPS}))
        if len(multi) < a.windows and len(run) >= 4:
            start = rng.randrange(len(run) - 3)
            for size in (2, 3, 4):
                window = run[start:start + size]
                try:
                    resolver = TrainingMultiPageResolver(window, catalog)
                except ValueError:
                    continue
                groups = {family_group(f, multi=True) for f, c in resolver.available().items() if c}
                groups.discard(None)
                if groups:
                    multi.append((groups, {}))
    result = {"pages": len(single), "windows": len(multi), "density": a.density,
              "multipliers": {"single": {}, "multi": {}}, "achieved": {"single": {}, "multi": {}},
              "availability": {
                  "single": {g: sum(g in s for s, _ in single) / len(single) for g in SINGLE_GROUPS},
                  "multi": {g: sum(g in s for s, _ in multi) / max(1, len(multi)) for g in MULTI_GROUPS}}}
    for phase, shares in SHARES.items():
        m, achieved = fit(single, shares)
        result["multipliers"]["single"][phase], result["achieved"]["single"][phase] = m, achieved
        if multi:
            targets = {g: shares[g] for g in MULTI_GROUPS}
            total = sum(targets.values())
            targets = {g: v / total for g, v in targets.items()}
            m, achieved = fit(multi, targets)
            result["multipliers"]["multi"][phase], result["achieved"]["multi"][phase] = m, achieved
    Path(a.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("pages", "windows", "availability", "achieved")}, indent=1))


if __name__ == "__main__":
    main()
