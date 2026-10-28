"""Benchmark RL rollout generation (rl/generation.py) on real RL prompts. One GPU.

Run it twice, without and with the fla kernel overlay on PYTHONPATH, to compare speed;
--greedy runs must give the same answers (the kernels must not change results):

  python utils/bench_generation.py --model-dir <HF model> --prompts <rl prompt dir> --root <dataset> \
      --output bench_torch.json [--greedy]
  PYTHONPATH=<overlay> python utils/bench_generation.py ... --output bench_fla.json [--greedy]
  python utils/bench_generation.py --compare bench_torch.json bench_fla.json
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def compare(a, b):
    x, y = json.loads(Path(a).read_text()), json.loads(Path(b).read_text())
    print(f"{a}: fla={x['fla']} {x['tokens_per_s']:.0f} tok/s, {x['seconds']:.1f}s")
    print(f"{b}: fla={y['fla']} {y['tokens_per_s']:.0f} tok/s, {y['seconds']:.1f}s")
    print(f"speed-up: {y['tokens_per_s'] / max(1e-9, x['tokens_per_s']):.2f}x")
    if x["greedy"] and y["greedy"]:
        same = sum(p == q for p, q in zip(x["answers"], y["answers"]))
        print(f"identical greedy answers: {same}/{len(x['answers'])}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--compare", nargs=2)
    p.add_argument("--model-dir")
    p.add_argument("--prompts")
    p.add_argument("--root")
    p.add_argument("--output")
    p.add_argument("--count", type=int, default=64, help="Prompts (mixed families)")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--rows", type=int, default=128)
    p.add_argument("--length-ratio", type=float, default=3.0, help="0 = no per-prompt caps (old behaviour)")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--greedy", action="store_true")
    a = p.parse_args()
    if a.compare:
        return compare(*a.compare)
    import torch
    from rl.generation import RolloutGenerator
    from rl.prompts import materialize, read_items
    try:
        import fla.ops.gated_delta_rule  # noqa: F401
        fla = True
    except ImportError:
        fla = False
    generator = RolloutGenerator(a.model_dir, "cuda")
    prompts = []
    for item in read_items(sorted(glob.glob(str(Path(a.prompts) / "items-*.jsonl.gz")))):
        if (m := materialize(item, a.root)) is not None:
            m["expected_tokens"] = generator.expected_tokens(m["answer"])
            prompts.append(m)
        if len(prompts) >= a.count:
            break
    n = 1 if a.greedy else a.n
    generator.generate(prompts[:4], n=1, max_new_tokens=32, seed=0, batch_rows=a.rows, greedy=True)  # warm-up
    torch.cuda.synchronize()
    start = time.perf_counter()
    outputs = generator.generate(prompts, n=n, max_new_tokens=a.max_new_tokens, seed=0, batch_rows=a.rows,
                                 greedy=a.greedy, length_ratio=a.length_ratio)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    tokens = sum(len(r.response_ids) for rollouts in outputs for r in rollouts)
    result = {"fla": fla, "greedy": a.greedy, "length_ratio": a.length_ratio, "rows": a.rows,
              "truncated": sum(r.truncated for rollouts in outputs for r in rollouts), "prompts": len(prompts), "n": n, "seconds": seconds,
              "tokens": tokens, "tokens_per_s": tokens / seconds,
              "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
              "answers": [rollouts[0].text for rollouts in outputs]}
    Path(a.output).write_text(json.dumps(result, indent=1))
    print(f"fla={fla}: {len(prompts)} prompts x {n}, {tokens} tokens in {seconds:.1f}s = {tokens / seconds:.0f} tok/s, "
          f"peak {result['peak_gb']:.1f} GB -> {a.output}")


if __name__ == "__main__":
    main()
