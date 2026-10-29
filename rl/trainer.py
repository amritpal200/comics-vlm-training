"""Online RL trainer (post_training/00_RL_GENERAL.md + RA_DAPO.md). Reuses the SFT Trainer
for the model, frozen ViT, optimizer, SFT data (forgetting guard), validation and
checkpoints; adds rollouts, rewards, dynamic sampling and the DAPO update.

One step, on every rank:
  1. copy the policy into the generation model;
  2. draw prompts (excluded families skipped, RL-format share), sample `group_size`
     rollouts each, score them with the shared reward; drop groups with reward std
     < min_group_std and refill (up to refill_rounds);
  3. old log-probs with the policy (no grad) on the exact sampled tokens;
  4. DAPO update(s), token-level loss normalized by the global response-token count;
  5. every sft_every steps one normal SFT step; validation and checkpoints as in SFT.
"""
from __future__ import annotations

from collections import defaultdict
import glob
import json
import math
import os
from pathlib import Path
import queue
import random
import threading
import time

import torch
import wandb

from train.logger import logger
from train.train_qwen import Trainer


class RLTrainer(Trainer):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.rl = cfg.rl
        if self.rl.objective not in ("dapo", "gspo"):
            raise ValueError(f"Unknown RL objective: {self.rl.objective}")
        if self.rl.reward not in ("shared", "perception"):
            raise ValueError(f"Unknown RL reward: {self.rl.reward}")
        self.baseline = {}
        if self.rl.baseline_file and Path(self.rl.baseline_file).is_file():
            results = json.loads(Path(self.rl.baseline_file).read_text())["results"]
            self.baseline = {v["family"]: v["mean_reward"] for v in results.values() if v["pool"] == "sft"}
        elif self.rl.baseline_file:   # logging only: never stop a queued run for it
            logger.warning(f"RL baseline file not found, no rl/progress logs: {self.rl.baseline_file}")
        if self.training_args.data_parallel != "ddp" or self.training_args.tp_size != 1:
            raise ValueError("RL needs data_parallel='ddp' and tp_size=1")
        if self.model_args.train_vit:
            raise ValueError("RL keeps the vision encoder frozen (model.train_vit=false)")
        if not self.rl.prompts:
            raise ValueError("Set rl.prompts (utils/build_rl_prompts.py output)")
        from rl.generation import RolloutGenerator
        self.generator = RolloutGenerator(self.training_args.model_dir, self.device,
                                          chat_template=self.rl.generation_chat_template)
        parts = sorted(glob.glob(str(Path(self.rl.prompts) / "items-*.jsonl.gz")))
        if not parts:
            raise ValueError(f"No RL prompt parts in {self.rl.prompts}")
        from rl.prompts import read_items
        items = [item for i, item in enumerate(read_items(parts)) if i % self.dp_size == self.data_rank]
        random.Random(self.rl.seed + self.data_rank).shuffle(items)
        self.items = items
        self.rl_state = {"step": 0, "cursor": 0, "check_cursor": 0, "excluded": sorted(self.rl.exclude_families),
                         "rl_share": self.rl.rl_format_share, "rl_valid": [0, 0], "entered": {},
                         "discard_rate": 0.3}
        self._queue, self._thread, self._stop = None, None, threading.Event()
        self._sft_iterator = None
        if self.if_log_rank():
            logger.info(f"RL: {len(items)} prompts on this rank, excluded at start: {self.rl_state['excluded']}")

    # ---- prompts and rollouts ------------------------------------------------------------

    def _prepare(self, item):
        """Materialize one item (pages from the TARs, resize, render); None if unusable.
        The format pool is drawn from the item's own seed, so prompts are reproducible."""
        from rl.prompts import materialize
        pool = "rl" if random.Random(item["seed"] ^ 0x5DEECE66D).random() < self.rl_state["rl_share"] else "sft"
        try:
            prompt = materialize(item, self.data_args.comic_root, pool=pool, coordinate_format=self.rl.coordinate_format,
                                 max_image_size=self.data_args.comic_max_image_size)
        except (ValueError, OSError) as error:
            logger.warning(f"RL prompt {item['id']} unusable: {error}")
            return None
        if prompt is not None:
            prompt["cap"] = self.rl.family_max_new_tokens.get(item["family"], self.rl.max_new_tokens)
            prompt["expected_tokens"] = self.generator.expected_tokens(prompt["answer"])
        return prompt

    def _prefetch_loop(self):
        """Background thread: keeps the queue filled with ready prompts (CPU work: TAR reads,
        image decoding, resizing, rendering) while the GPU generates and trains."""
        while not self._stop.is_set():
            item = self.items[self.rl_state["cursor"] % len(self.items)]
            self.rl_state["cursor"] += 1
            if item["family"] in self.rl_state["excluded"]:
                continue
            prompt = self._prepare(item)
            if prompt is not None:
                while not self._stop.is_set():
                    try:
                        self._queue.put(prompt, timeout=1.0)
                        break
                    except queue.Full:
                        continue

    def _next_prompts(self, count, families=None):
        """`count` ready prompts: from the prefetch queue, or (families given, for the cold-start
        re-check) read synchronously with a separate cursor."""
        if families is None:
            if self._thread is None:
                self._queue = queue.Queue(maxsize=max(8, 4 * self.rl.prompts_per_rank))
                self._thread = threading.Thread(target=self._prefetch_loop, daemon=True)
                self._thread.start()
            prompts = []
            while len(prompts) < count:
                prompt = self._queue.get()
                if prompt["family"] not in self.rl_state["excluded"]:
                    prompts.append(prompt)
            return prompts
        prompts, tries = [], 0
        while len(prompts) < count and tries < len(self.items):
            tries += 1
            item = self.items[self.rl_state["check_cursor"] % len(self.items)]
            self.rl_state["check_cursor"] += 1
            if item["family"] in families and (prompt := self._prepare(item)) is not None:
                prompts.append(prompt)
        return prompts

    def _iou_weights(self):
        from rl.rewards import EQUAL_IOU_WEIGHTS, iou_schedule
        return iou_schedule(self.rl_state["step"] / max(1, self.rl.steps)) if self.rl.iou_schedule else EQUAL_IOU_WEIGHTS

    def _score(self, prompt, rollouts, stats):
        from rl.perception import RC_FAMILIES, perception_reward
        from rl.rewards import reward
        weights = self._iou_weights()
        values = []
        family, pool = prompt["family"], prompt["pool"]
        perception = self.rl.reward == "perception"
        for r in rollouts:
            if r.truncated:  # overlong: reward 0 (invalid under strict parsing), counted separately
                result_total, valid, shared = 0.0, False, 0.0
                stats[f"truncated/{family}"] += 1
            else:
                result = reward(prompt["task"], prompt["spec"], r.text, iou_weights=weights)
                result_total, valid, shared = result.total, result.valid, result.total
                if perception:
                    result = perception_reward(prompt["task"], prompt["spec"], r.text, iou_weights=weights)
                    result_total, valid = result.total, result.valid
                    if family in RC_FAMILIES:   # each RC reward component, per family
                        for name, value in result.components.items():
                            if isinstance(value, (int, float)) and not isinstance(value, bool):
                                stats[f"component_sum/{family}/{name}"] += value
                        stats[f"component_n/{family}"] += 1
            values.append(result_total)
            # Shared reward on the same rollouts: RA, RB and RC on one scale (equal to the
            # training reward unless rl.reward = "perception").
            stats[f"shared_reward_sum/{family}"] += shared
            stats[f"pass/{family}"] += float(result_total >= 0.9)
            if pool == "sft":
                stats[f"sft_shared_sum/{family}"] += shared
                stats[f"sft_n/{family}"] += 1
            stats[f"reward_sum/{family}"] += result_total
            stats[f"reward_n/{family}"] += 1
            stats[f"pool_reward_sum/{pool}"] += result_total
            stats[f"pool_n/{pool}"] += 1
            stats[f"valid/{pool}"] += int(valid)
            stats["response_tokens"] += len(r.response_ids)
            stats["responses"] += 1
            if pool == "rl":
                self.rl_state["rl_valid"][0] += int(valid)
                self.rl_state["rl_valid"][1] += 1
        return values

    def rollouts(self, stats):
        """Valid prompt groups for this rank: (prompt, rollouts, rewards) with reward std
        >= min_group_std, refilled from the prompt queue up to refill_rounds times."""
        from rl.dapo import group_advantages, keep_groups
        target, groups, rounds = self.rl.prompts_per_rank, [], 0
        kept_total, seen_total = 0, 0
        while len(groups) < target and rounds <= self.rl.refill_rounds:
            need = target - len(groups)
            # Ask for enough prompts that, at the measured discard rate, one generate call
            # fills the batch: fewer, larger generate calls keep the GPU busy.
            keep = max(0.25, 1.0 - self.rl_state["discard_rate"])
            ask = min(3 * need, math.ceil(need / keep) + (1 if rounds else 0))
            t = time.perf_counter()
            prompts = self._next_prompts(ask)
            stats["time/prompts"] += time.perf_counter() - t
            if not prompts:
                break
            seed = self.rl.seed + 1000003 * self.rl_state["step"] + 7919 * rounds + self.data_rank
            t = time.perf_counter()
            outputs = self.generator.generate(prompts, n=self.rl.group_size, max_new_tokens=self.rl.max_new_tokens,
                                              seed=seed, batch_rows=self.rl.generation_rows,
                                              temperature=self.rl.temperature, top_p=self.rl.top_p,
                                              length_ratio=self.rl.length_cap_ratio, min_cap=self.rl.min_length_cap)
            stats["time/generate"] += time.perf_counter() - t
            t = time.perf_counter()
            for prompt, rollouts in zip(prompts, outputs):
                rewards = self._score(prompt, rollouts, stats)
                _, std = group_advantages([rewards])
                stats[f"group_std_sum/{prompt['family']}"] += float(std[0])   # difficulty: reward spread
                stats[f"group_n/{prompt['family']}"] += 1
                stats["groups"] += 1
                seen_total += 1
                if bool(keep_groups(std, self.rl.min_group_std)[0]):
                    kept_total += 1
                    if len(groups) < target:
                        groups.append((prompt, rollouts, rewards))
                else:
                    stats["discarded_groups"] += 1
                    stats[f"discarded/{prompt['family']}"] += 1
            stats["time/rewards"] += time.perf_counter() - t
            stats["generation_rounds"] += 1
            rounds += 1
        if seen_total:  # running estimate of the low-variance share, for the next step's oversampling
            rate = 1.0 - kept_total / seen_total
            self.rl_state["discard_rate"] = 0.8 * self.rl_state["discard_rate"] + 0.2 * rate
        return groups

    # ---- batches ---------------------------------------------------------------------------

    def _samples(self, groups):
        from rl.dapo import group_advantages
        from rl.policy import rl_sample
        samples = []
        for prompt, rollouts, rewards in groups:
            text = self.generator.prompt_text(prompt["messages"])
            inputs = self.processor(text=[text], images=prompt["images"] or None, padding=False, return_tensors="pt")
            prompt_ids = inputs["input_ids"][0].tolist()
            grid = inputs.get("image_grid_thw")
            pixels = inputs.get("pixel_values")
            advantages, _ = group_advantages([rewards])
            for rollout, advantage, value in zip(rollouts, advantages[0].tolist(), rewards):
                sample = rl_sample(prompt_ids, rollout.response_ids, pixels, grid, advantage=advantage,
                                   image_token_id=self.image_token_id, video_token_id=self.video_token_id,
                                   spatial_merge_size=self.spatial_merge_size)
                sample["family"], sample["reward"] = prompt["family"], value
                samples.append(sample)
        return samples

    def _parts(self, groups):
        """Mini-batches split by prompt group (round robin), so every part holds whole groups
        and none is empty while groups remain."""
        parts = [groups[i::self.rl.mini_batches] for i in range(self.rl.mini_batches)]
        return [part for part in parts if part] or [[]]

    def _to_device(self, batch):
        out = {}
        for key, value in batch.items():
            out[key] = value.to(self.device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        if "pixel_values" in out:
            out["pixel_values"] = out["pixel_values"].to(torch.bfloat16)
        return out

    def _micro_batches(self, samples):
        """Packed micro-batches; every rank gets the same count (zero-loss padding batches)."""
        from rl.policy import pack
        rows = self.task_encoder.rows
        batches = pack(samples, self.task_encoder.row_length, rows, self.pad_token_id) if samples else []
        count = torch.tensor(len(batches), device=self.device)
        torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MAX)
        while len(batches) < int(count):
            template = batches[0] if batches else self._padding_batch()
            padding = dict(template)
            padding["labels"] = torch.full_like(template["labels"], -100)
            padding["advantage"] = torch.zeros_like(template["advantage"])
            if "seq_id" in template:
                padding["seq_id"] = torch.full_like(template["seq_id"], -1)
            padding["documents"] = []
            batches.append(padding)
        return batches

    def _padding_batch(self):
        """A one-document batch with no labels, for a rank without valid groups."""
        from rl.policy import pack, rl_sample
        prompt = self._next_prompts(1)[0]
        text = self.generator.prompt_text(prompt["messages"])
        inputs = self.processor(text=[text], images=prompt["images"] or None, padding=False, return_tensors="pt")
        sample = rl_sample(inputs["input_ids"][0].tolist(), [self.generator.eos], inputs.get("pixel_values"),
                           inputs.get("image_grid_thw"), advantage=0.0, image_token_id=self.image_token_id,
                           video_token_id=self.video_token_id, spatial_merge_size=self.spatial_merge_size)
        return pack([sample], self.task_encoder.row_length, self.task_encoder.rows, self.pad_token_id)[0]

    # ---- one RL step ---------------------------------------------------------------------

    def rl_step(self, optimizer, scheduler):
        from rl.policy import dapo_backward, gspo_backward, token_logprobs
        from train.utils import clip_grad_norm_mixed
        start = time.perf_counter()
        stats = defaultdict(float)
        torch.cuda.reset_peak_memory_stats(self.device)
        self.generator.sync(self.model)
        groups = self.rollouts(stats)
        generation_time = time.perf_counter() - start
        stats["max/memory_generation_gb"] = torch.cuda.max_memory_allocated(self.device) / 2 ** 30
        self.generator.offload()  # generation model to CPU; releases the KV cache before the training passes
        torch.cuda.reset_peak_memory_stats(self.device)
        t = time.perf_counter()
        from rl.gspo import length_bucket
        for prompt, rollouts, rewards in groups:   # reward by answer length (stability question of RB)
            for rollout, value in zip(rollouts, rewards):
                bucket = length_bucket(len(rollout.response_ids))
                stats[f"length_reward_sum/{bucket}"] += value
                stats[f"length_n/{bucket}"] += 1
        # Every rank must run the same number of mini-batches: the count is agreed globally.
        parts = self._parts(groups)
        n_parts = torch.tensor(len(parts), device=self.device)
        torch.distributed.all_reduce(n_parts, op=torch.distributed.ReduceOp.MAX)
        parts += [[] for _ in range(int(n_parts) - len(parts))]
        part_batches = [[self._to_device(b) for b in self._micro_batches(self._samples(part))] for part in parts]
        special = {"image_id": self.image_token_id}
        entropy_sum, entropy_n = defaultdict(float), defaultdict(float)
        for batch in (b for batches in part_batches for b in batches):
            # Old log-probs: the policy that generated, on the sampled tokens, computed ONCE before
            # any update and reused unchanged by every mini-batch (off-policy reuse).
            logp, entropy = token_logprobs(self.model, batch, special_tokens=special,
                                           parallel_dims=self.parallel_dims, chunks=self.rl.loss_chunks)
            batch["old_logp"] = logp
            labelled = batch["labels"] != -100
            for doc in batch["documents"]:
                span = slice(doc["start"], doc["start"] + doc["length"])
                keep = labelled[span]
                entropy_sum[doc["family"]] += float(entropy[span][keep].sum())
                entropy_n[doc["family"]] += float(keep.sum())
        stats["time/logprobs"] += time.perf_counter() - t
        t = time.perf_counter()
        sums = defaultdict(float)
        loss_total, gn = 0.0, torch.zeros((), device=self.device)
        for lag, batches in enumerate(part_batches):
            if self.rl.objective == "gspo":   # one term per response, averaged over responses
                count = float(sum(len(b["documents"]) for b in batches))
            else:                              # DAPO: token-level, over all response tokens
                count = float(sum(int((b["labels"] != -100).sum()) for b in batches))
            denom = torch.tensor(count, device=self.device)
            torch.distributed.all_reduce(denom)
            denom = denom.clamp(min=1.0)
            for batch in batches:
                backward = gspo_backward if self.rl.objective == "gspo" else dapo_backward
                loss, part_sums = backward(self.model, batch, denom=denom, eps_low=self.rl.eps_low,
                                           eps_high=self.rl.eps_high, special_tokens=special,
                                           parallel_dims=self.parallel_dims, chunks=self.rl.loss_chunks)
                loss_total += float(loss)
                for k, v in part_sums.items():
                    sums[k] += float(v)
                    if self.rl.objective == "gspo" and k in ("seqs", "seq_clip_low", "seq_clip_high", "seq_log_ratio_sum"):
                        sums[f"lag{lag}/{k}"] += float(v)   # policy lag: index within the rollout batch
            params = [p for p in self.model.parameters() if p.grad is not None]
            grad_norm = clip_grad_norm_mixed(params, self.training_args.max_grad_norm)
            gn = grad_norm.full_tensor() if hasattr(grad_norm, "full_tensor") else grad_norm
            torch._assert_async(torch.isfinite(gn), "RL gradient norm is not finite")
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
            self.global_step += 1
        batches = [b for bs in part_batches for b in bs]
        stats["time/update"] += time.perf_counter() - t
        stats["max/memory_training_gb"] = torch.cuda.max_memory_allocated(self.device) / 2 ** 30
        stats["micro_batches"] += len(batches)
        stats["train_tokens"] += float(sum(int(b["labels"].numel()) for b in batches))
        self.rl_state["step"] += 1
        step_time = time.perf_counter() - start
        for k, v in entropy_sum.items():
            stats[f"entropy_sum/{k}"] += v
            stats[f"entropy_n/{k}"] += entropy_n[k]
        for k, v in sums.items():
            stats[f"policy/{k}"] += v
        stats["loss_sum"] += loss_total
        stats["valid_groups"] += len(groups)
        stats["generation_time"] += generation_time
        stats["step_time"] += step_time
        self._update_format_share()
        self._log_rl(stats, float(gn), optimizer.param_groups[0]["lr"])

    def _update_format_share(self):
        valid, n = self.rl_state["rl_valid"]
        t = torch.tensor([float(valid), float(n)], device=self.device)
        torch.distributed.all_reduce(t)
        if t[1] >= 64 and t[0] / t[1] >= self.rl.rl_format_validity:
            self.rl_state["rl_share"] = self.rl.rl_format_share_max

    def _log_rl(self, stats, grad_norm, lr):
        gathered = [None] * self.world_size
        torch.distributed.all_gather_object(gathered, dict(stats))
        if not self.if_log_rank():
            return
        total = defaultdict(float)
        for g in gathered:
            for k, v in g.items():
                total[k] = max(total[k], v) if k.startswith("max/") else total[k] + v
        log = {"rl/step": self.rl_state["step"], "rl/lr": lr, "rl/grad_norm": grad_norm,
               "rl/rl_format_share": self.rl_state["rl_share"],
               "rl/valid_groups": total["valid_groups"], "rl/groups": total["groups"],
               "rl/discarded_group_rate": total["discarded_groups"] / max(1, total["groups"]),
               "rl/generation_rounds_per_rank": total["generation_rounds"] / self.world_size,
               "rl/response_length": total["response_tokens"] / max(1, total["responses"]),
               "rl/generation_time": total["generation_time"] / self.world_size,
               "rl/step_time": total["step_time"] / self.world_size,
               "rl/rollout_tokens_per_s_per_gpu": total["response_tokens"] / max(1e-9, total["generation_time"])}
        for key in list(total):
            if key.startswith("time/"):
                log[f"rl/{key}"] = total[key] / self.world_size   # mean seconds per rank
            elif key.startswith("max/"):
                log[f"rl/{key[4:]}"] = total[key]                  # worst rank
        log["rl/discard_rate_estimate"] = self.rl_state["discard_rate"]
        log["rl/micro_batches_per_rank"] = total["micro_batches"] / self.world_size
        tokens = max(1.0, total["policy/tokens"])
        log.update({"rl/clip_low_fraction": total["policy/clip_low"] / tokens,
                    "rl/clip_high_fraction": total["policy/clip_high"] / tokens,
                    "rl/ratio_mean": total["policy/ratio_sum"] / tokens,
                    "rl/ratio_std": math.sqrt(max(0.0, total["policy/ratio_sq_sum"] / tokens
                                                  - (total["policy/ratio_sum"] / tokens) ** 2)),
                    "rl/loss": total["loss_sum"]})
        if total.get("policy/seqs"):
            seqs = total["policy/seqs"]
            mean = total["policy/seq_log_ratio_sum"] / seqs
            log.update({"rl/seq_log_ratio_mean": mean,
                        "rl/seq_log_ratio_std": math.sqrt(max(0.0, total["policy/seq_log_ratio_sq_sum"] / seqs - mean ** 2)),
                        "rl/seq_clip_low_fraction": total["policy/seq_clip_low"] / seqs,
                        "rl/seq_clip_high_fraction": total["policy/seq_clip_high"] / seqs,
                        "rl/kl_to_rollout_policy": total["policy/kl_sum"] / max(1.0, total["policy/kl_tokens"])})
        for key in list(total):
            kind, _, name = key.partition("/")
            if kind == "policy" and name.startswith("lag") and name.endswith("/seqs"):
                lag = name.split("/")[0]
                n = max(1.0, total[key])
                log[f"rl/{lag}/seq_clip_fraction"] = (total[f"policy/{lag}/seq_clip_low"] + total[f"policy/{lag}/seq_clip_high"]) / n
                log[f"rl/{lag}/seq_log_ratio_mean"] = total[f"policy/{lag}/seq_log_ratio_sum"] / n
            elif kind == "policy" and name.startswith("bucket_n/"):
                bucket = name.split("/")[1]
                log[f"rl/length/{bucket}/clip_fraction"] = total[f"policy/bucket_clip/{bucket}"] / max(1.0, total[key])
            elif kind == "length_reward_sum":
                log[f"rl/length/{name}/reward"] = total[key] / max(1.0, total[f"length_n/{name}"])
                log[f"rl/length/{name}/share"] = total[f"length_n/{name}"] / max(1.0, total["responses"])
        for key in list(total):
            kind, _, name = key.partition("/")
            if kind == "reward_sum":
                log[f"rl/reward/{name}"] = total[key] / max(1, total[f"reward_n/{name}"])
                log[f"rl/truncation/{name}"] = total.get(f"truncated/{name}", 0) / max(1, total[f"reward_n/{name}"])
            elif kind == "pool_reward_sum":
                log[f"rl/pool_reward/{name}"] = total[key] / max(1, total[f"pool_n/{name}"])
                log[f"rl/pool_validity/{name}"] = total[f"valid/{name}"] / max(1, total[f"pool_n/{name}"])
            elif kind == "entropy_sum":
                log[f"rl/entropy/{name}"] = total[key] / max(1, total[f"entropy_n/{name}"])
            elif kind == "shared_reward_sum":
                n = max(1, total[f"reward_n/{name}"])
                log[f"rl/shared_reward/{name}"] = total[key] / n
                log[f"rl/pass_rate/{name}"] = total[f"pass/{name}"] / n
            elif kind == "group_std_sum":
                log[f"rl/group_reward_std/{name}"] = total[key] / max(1, total[f"group_n/{name}"])
            elif kind == "component_sum":
                family = name.split("/")[0]
                log[f"rl/component/{name}"] = total[key] / max(1, total[f"component_n/{family}"])
            elif kind == "sft_shared_sum" and name in self.baseline:
                log[f"rl/progress/{name}"] = total[key] / max(1, total[f"sft_n/{name}"]) - self.baseline[name]
        if self.rl.reward == "perception":
            log["rl/shared_reward"] = sum(v for k, v in total.items() if k.startswith("shared_reward_sum/")) / max(
                1, total["responses"])
        wandb.log(log, step=self.global_step)
        clip = "seq_clip" if "rl/seq_clip_low_fraction" in log else "clip"   # GSPO: per response; DAPO: per token
        logger.info("RL step %d: reward %s | valid groups %d/%d | %s low %.3f high %.3f | len %.0f | %.1fs (gen %.1fs)",
                    self.rl_state["step"],
                    {k.split("/")[-1]: round(v, 3) for k, v in log.items() if k.startswith("rl/pool_reward/")},
                    total["valid_groups"], total["groups"], clip,
                    log[f"rl/{clip}_low_fraction"], log[f"rl/{clip}_high_fraction"],
                    log["rl/response_length"], log["rl/step_time"], log["rl/generation_time"])

    # ---- cold start: re-enable excluded families (R0.4) --------------------------------------

    def reenable_families(self):
        excluded = list(self.rl_state["excluded"])
        if not excluded:
            return
        from rl.rewards import reward
        self.generator.sync(self.model)   # measure the current policy
        per = max(1, self.rl.reenable_prompts // (len(excluded) * self.world_size))
        totals = torch.zeros(len(excluded), 3, device=self.device)  # passes, reward sum, n
        for i, family in enumerate(excluded):
            prompts = self._next_prompts(per, families={family})
            if not prompts:
                continue
            outputs = self.generator.generate(prompts, n=4, max_new_tokens=self.rl.max_new_tokens,
                                              seed=self.rl.seed + self.rl_state["step"], batch_rows=self.rl.generation_rows,
                                              length_ratio=self.rl.length_cap_ratio, min_cap=self.rl.min_length_cap)
            for prompt, rollouts in zip(prompts, outputs):
                for r in rollouts:
                    value = 0.0 if r.truncated else reward(prompt["task"], prompt["spec"], r.text).total
                    totals[i] += torch.tensor([float(value >= 0.9), value, 1.0], device=self.device)
        self.generator.offload()
        torch.distributed.all_reduce(totals)
        for i, family in enumerate(excluded):
            passes, total, n = totals[i].tolist()
            if n and passes / n >= self.rl.min_pass_rate and total / n >= self.rl.min_mean_reward:
                self.rl_state["excluded"].remove(family)
                self.rl_state["entered"][family] = self.rl_state["step"]
                if self.if_log_rank():
                    logger.info(f"RL: family {family} enters at step {self.rl_state['step']} "
                                f"(pass {passes / n:.3f}, mean reward {total / n:.3f})")

    # ---- forgetting guard ----------------------------------------------------------------

    def sft_step(self, optimizer, scheduler):
        if self._sft_iterator is None:
            self._sft_iterator = self.batch_generator()
        batches = [next(self._sft_iterator) for _ in range(max(1, self.current_accum_target))]
        torch.cuda.empty_cache()   # RL-update blocks cached by PyTorch; the SFT step needs other shapes
        self.train_step(batches, optimizer)   # increments global_step and logs like SFT
        self._flush_log()   # emit now: deferred to the next SFT step, W&B drops it (step already passed)
        scheduler.step()

    # ---- state and loop --------------------------------------------------------------------

    def save_checkpoint(self):
        super().save_checkpoint()
        if self.rank() == 0:
            destination = Path(self.training_args.output_dir) / f"checkpoint-step-{self.global_step}"
            if destination.exists():
                (destination / f"rl_state_rank{self.data_rank}.json").write_text(json.dumps(self.rl_state))
        torch.distributed.barrier()

    def train(self):
        from train.validation import validate, validation_due
        optimizer, scheduler = self.create_optimizer()
        if self.training_args.resume_checkpoint:
            raise NotImplementedError("RL resume is not implemented yet; start a new run")
        self.time_last_log = time.perf_counter()
        while self.rl_state["step"] < self.rl.steps:
            self.rl_step(optimizer, scheduler)
            step = self.rl_state["step"]
            if self.rl.sft_every and step % self.rl.sft_every == 0:
                self.sft_step(optimizer, scheduler)
            if self.rl.reenable_every and step % self.rl.reenable_every == 0:
                self.reenable_families()
            if validation_due(step, self.data_args):
                self._flush_log()
                self._validation_metrics = validate(self)
                self._last_validation_step = self.global_step
            if step % self.training_args.save_steps == 0:
                self.save_checkpoint()
        self._stop.set()
        self.end_run()
