"""Baseline scoring of the RL starting checkpoint (post_training/00_RL_GENERAL.md, R0.4).
One GPU; no training. Samples n rollouts per prompt (temperature 1.0) for up to
--per-family prompts per family and format pool, scores them with the shared reward and
reports pass rate (reward >= 0.9), mean reward, reward variance, format validity and
truncation. Families with pass rate < 2% or mean reward < 0.05 (sft pool) are listed as
`exclude_families` for the RL config.

  python utils/rl_baseline.py --model-dir <HF model> --prompts <rl prompt dir> \
      --root <dataset> --output baseline.json [--per-family 2000] [--pools sft rl heldout]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--root", required=True, help="Dataset root (TARs referenced by the prompts)")
    p.add_argument("--output", required=True)
    p.add_argument("--per-family", type=int, default=2000)
    p.add_argument("--pools", nargs="+", default=["sft", "rl", "heldout"])
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--rows", type=int, default=64, help="Sequences per generate call")
    p.add_argument("--coordinate-format", default="integer")
    p.add_argument("--min-pass-rate", type=float, default=0.02)
    p.add_argument("--min-mean-reward", type=float, default=0.05)
    p.add_argument("--families", nargs="*", help="Only these families (split the baseline over GPUs)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    import torch
    from rl.generation import RolloutGenerator
    from rl.prompts import materialize, read_items
    from rl.rewards import reward

    generator = RolloutGenerator(a.model_dir, "cuda")
    by_family = defaultdict(list)
    for item in read_items(sorted(glob.glob(str(Path(a.prompts) / "items-*.jsonl.gz")))):
        if a.families and item["family"] not in a.families:
            continue
        if len(by_family[item["family"]]) < a.per_family:
            by_family[item["family"]].append(item)
    def save(report):
        excluded = sorted({v["family"] for v in report.values() if v["pool"] == "sft" and
                           (v["pass_rate"] < a.min_pass_rate or v["mean_reward"] < a.min_mean_reward)})
        out = {"model_dir": a.model_dir, "prompts": a.prompts, "settings": vars(a), "results": report,
               "exclude_families": excluded}
        temporary = Path(a.output).with_suffix(".tmp")
        temporary.write_text(json.dumps(out, indent=2) + "\n")
        temporary.replace(a.output)
        return excluded

    report, start = {}, time.time()
    for family in sorted(by_family):
        for pool in a.pools:
            prompts = [m for item in by_family[family]
                       if (m := materialize(item, a.root, pool=pool, coordinate_format=a.coordinate_format))]
            for m in prompts:
                m["expected_tokens"] = generator.expected_tokens(m["answer"])
            rewards, valid, truncated, tokens, lengths = [], 0, 0, 0, []
            group_var = []
            for k in range(0, len(prompts), 64):
                chunk = prompts[k:k + 64]
                outputs = generator.generate(chunk, n=a.n, max_new_tokens=a.max_new_tokens, seed=a.seed + k,
                                             batch_rows=a.rows)
                for m, rollouts in zip(chunk, outputs):
                    group = []
                    for r in rollouts:
                        value, ok = (0.0, False) if r.truncated else (lambda x: (x.total, x.valid))(
                            reward(m["task"], m["spec"], r.text))
                        group.append(value)
                        valid += ok
                        truncated += r.truncated
                        tokens += len(r.response_ids)
                        lengths.append(len(r.response_ids))
                    rewards += group
                    group_var.append(statistics.pvariance(group))
            n = max(1, len(rewards))
            report[f"{family}/{pool}"] = {
                "family": family, "pool": pool, "prompts": len(prompts), "rollouts": len(rewards),
                "pass_rate": sum(r >= 0.9 for r in rewards) / n, "mean_reward": sum(rewards) / n,
                "mean_group_variance": sum(group_var) / max(1, len(group_var)),
                "zero_variance_groups": sum(v < 0.02 ** 2 for v in group_var) / max(1, len(group_var)),
                "validity": valid / n, "truncation": truncated / n, "mean_response_tokens": tokens / n,
                "p95_response_tokens": sorted(lengths)[int(0.95 * (len(lengths) - 1))] if lengths else 0,
                "max_response_tokens": max(lengths, default=0)}
            r = report[f"{family}/{pool}"]
            save(report)  # after every family/pool, so an interrupted run keeps its results
            print(f"{family:24s} {pool:8s} prompts {r['prompts']:5d} pass {r['pass_rate']:.3f} "
                  f"mean {r['mean_reward']:.3f} valid {r['validity']:.3f} trunc {r['truncation']:.3f} "
                  f"len {r['mean_response_tokens']:.0f} | {time.time() - start:.0f}s", flush=True)
    print("exclude_families =", json.dumps(save(report)))


if __name__ == "__main__":
    main()
