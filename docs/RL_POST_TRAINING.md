# RL post-training: implementation status

Plans: `Code_trainVLM/post_training/00_RL_GENERAL.md` (shared R0), `RA_DAPO.md`, `RB_GSPO.md` and
`RC_PERCEPTION_R1.md` (all implemented).

| part | status | code |
|---|---|---|
| R0.1 generation | done | `rl/generation.py` (transformers Qwen3.5 copy of the policy, synced each step) |
| R0.2 strict parser | done | `data/comic_formats.py`: `render_answer_with_spec`, `parse_answer` |
| R0.2 metrics + shared reward | done | `rl/metrics.py`, `rl/rewards.py` |
| R0.3 prompt set + format pools | done | `rl/prompts.py`, `utils/build_rl_prompts.py`; pools `sft` / `rl` / `heldout` in `comic_formats.POOLS` |
| R0.4 baseline scoring | done (to run) | `utils/rl_baseline.py` |
| R0.4 cold start (exclude + re-enable) | done | `rl/trainer.py: reenable_families` |
| R0.5 loop, SFT guard, dynamic sampling | done | `rl/trainer.py` |
| RA DAPO objective | done | `rl/dapo.py`, `rl/policy.py: dapo_backward` |
| RB GSPO objective | done | `rl/gspo.py`, `rl/policy.py: gspo_backward`; `rl.objective = "gspo"` |
| RC Perception-R1 reward | done | `rl/perception.py`; `rl.reward = "perception"` (DAPO objective unchanged) |
| launch | done | `train/train_rl.py`; `scripts/comic_mn5_experiment.sbatch` picks it for configs with `[rl]` |
| config | done | `configs/mn5/experiments/ra_dapo.toml`, `rb_gspo.toml`, `rc_perception.toml` |

## How a step works (`rl/trainer.py`)

1. **Sync:** the policy is copied into the generation model (0.02 s).
2. **Rollouts:** each rank draws `prompts_per_rank` prompts, skipping excluded families. With probability
   `rl_format_share`, a prompt gets an `rl`-pool format; the share goes from 20% to 40% once those formats
   are ≥ 50% valid. The rank samples 8 rollouts per prompt (temperature 1.0, top_p 1.0, seeded) and scores
   them with the shared reward. Truncated rollouts score 0.
3. **Dynamic sampling:** groups with reward std < 0.02 are dropped and refilled (up to `refill_rounds`).
4. **Mini-batches and old log-probs:** the rollout batch is split into `mini_batches` parts by prompt
   group (round robin, whole groups). Old log-probs are computed for all parts with the training policy
   on the exact sampled token ids, **before any update**, and every part reuses them. The prompt comes
   from the processor (images expanded), followed by the response ids.
5. **DAPO update:** advantages are group-relative. Clipping uses [1−0.20, 1+0.28] with the PPO min. The
   loss is token-level, divided by the global response-token count. Gradients are clipped at 1.0.
   Micro-batch counts are equalized over ranks with zero-loss padding batches. One optimizer step per part.
   **GSPO** (`objective = "gspo"`) instead uses one length-normalized ratio per response,
   `s_i = exp(mean_t(log π − log π_old))`, clipped to [1 − 3e-4, 1 + 4e-4], loss averaged over the
   global number of responses in the part.
6. **Schedule:** every 3 rollout batches (12 optimizer updates) one SFT step (data-v2 pipeline, same lr). Every 100 steps the excluded
   families are re-measured. Teacher-forced validation and checkpoints run every 100 steps.

## Decisions and deviations

- **Generation:** transformers instead of our model. Our model code has no KV or recurrent cache, so
  writing one would take days. The weight keys match our state-dict adapter exactly (617 tensors, tied
  `lm_head`).
- **Old log-probs:** recomputed with the training model, not taken from the generator (as verl does).
  Measured on real rollouts, the two implementations differ by 0.013 nats per token on average (max 0.4,
  bf16 kernels). The generator's numbers would put that noise into the ratio. With recomputation the
  on-policy ratio is exactly 1.
- **Clipping needs more than one update per batch.** With `mini_batches = 1` (as in the plan) every ratio
  is 1, so clip-higher never acts and the update equals the plain policy gradient. DAPO's clipping matters
  only with several updates per rollout batch (the DAPO paper uses mini-batches). RA and RB
  both use `mini_batches = 4`.
- **Rewards:** listed in `rl/rewards.py`. Selection/navigation box answers count as correct at IoU ≥ 0.5.
  Identity grouping answers use pair F1. Rewards are computed inline per rank (≤ 4 ms each; no process
  pool needed).
- **Prompt set:** group shares match the plan within ±2 points. Multi-page items are about 4%, not 20%,
  because only counting, OCR and selection have multi-page families. Forcing 20% would push those groups
  far above their targets. Text tasks with empty answers are skipped.
- **Format pools:** `rl` and `heldout` use key names and corner names SFT never used (e.g. `rect`,
  `left/top/right/bottom` / `location`, `x_min/...`). The instruction wording is shared.
- **Not yet implemented:**
  - RL resume (start a new run instead);
  - the optional curriculum;
  - the per-step logs of predicted vs target box count, duplicate boxes and empty retrieval answers;

## RB GSPO

- **Gradient:** the ratio couples all tokens of a response, but the loss is computed in chunks. So
  `gspo_backward` runs two passes: (1) no-grad log-probs give each response's `s_i` and clip decision;
  (2) the chunked backward of `Σ_t w_t log π_t` with fixed weights `w_t = −A_i s_i / (|y_i| N)` (0 for a
  clipped response). This is exactly the gradient of the GSPO loss (tested against autograd through
  `s_i`). Cost: one extra forward per micro-batch compared with DAPO.
- **Reuse factor:** 4 optimizer steps per rollout batch (as the plan suggests), the same in ra_dapo, so
  RA and RB stay comparable at equal rollout tokens and GPU hours. Mini-batch 1 is on-policy (`s_i = 1`,
  no clipping); mini-batches 2–4 are 1–3 updates off-policy. With 2, only half the updates could differ
  between the objectives, and at lr 1e-6 clipping would rarely act.
- **Logs** (`rl/…`): `seq_log_ratio_mean/std`, `seq_clip_low/high_fraction`, `lag{0..3}/seq_clip_fraction`
  and `lag{k}/seq_log_ratio_mean` (policy lag), `kl_to_rollout_policy` (k3 estimate, diagnostic only),
  `entropy/*`, and the main read-out `length/{lt200,200_800,gt800}/{reward,share,clip_fraction}`.
  The length reward and share are logged for RA too, so both tracks can be compared.
- **Watch in the smoke test:** if `seq_clip_*_fraction` is near 0, the 3e-4/4e-4 band is too wide for
  lr 1e-6; if it is near 1 (most responses get no gradient), it is too tight.

## RC Perception-R1 reward

- **Only the reward changes** (`rl.reward = "perception"`); the DAPO update is the same code as RA.
  `rc_perception.toml` equals `ra_dapo.toml` except `reward` and the run name (tested).
- **RC rows** (`rl/perception.py`), weights exploratory as in the plan:
  - detection / detection_multi: `0.6 F1 + 0.3 matched_IoU + 0.1 count_accuracy`;
  - counting_grounded: `count × agreement + 0.3 F1`, capped at 1 (agreement 1 if count == boxes, else 0.5);
  - identity_retrieval(_crop): `0.7 F1@0.5 + 0.3 matched_IoU`;
  - graph_*: `0.3 node F1 + 0.1 node matched_IoU + 0.6 pair F1`;
  - all other families: the shared reward.
- **matched_IoU:** the 1:1 assignment that maximizes the summed IoU (no IoU threshold, so it is smooth),
  summed IoU / max(predicted, target). Equals the plan's mean matched IoU × matches / max(P, T).
- **F1** uses the same IoU weights (or schedule) as RA.
- **Cold-start re-checks use the shared reward**, so excluded families enter by the same criterion in RA,
  RB and RC.
- **Logs:**
  - `rl/component/<family>/<name>` (f1, matched_iou, count_accuracy, count, agreement, node_f1, …);
  - `rl/shared_reward/<family>` and `rl/shared_reward` (the shared reward on the same rollouts);
  - `rl/pass_rate/<family>`, `rl/group_reward_std/<family>` (difficulty, all tracks);
  - `rl/progress/<family>` (shared reward on the sft pool minus the step-2393 baseline, when
    `rl.baseline_file` is set; all three configs set it).
- **Check:** reference answers score exactly 1 under the RC reward in all three format pools
  (288 real items, 8 RC families).
- **Baseline file:** `baseline_step2393_sft_merged.json` merges the three baseline runs (22 families;
  caption_selection, character_identity, counting and counting_grounded were not in the saved files,
  so they have no progress curve).

## Measured

- **Generation** on a shared, busy L40S: 460 tok/s at 32 sequences, 7.7 GB peak.
- **Real rollouts** from step 2393:
  - detection reward 0.24–0.41, counting 1.0, speaker pairs 0.75–1.0;
  - graph_speaker 0 (never trained: the cold start excludes it until SFT steps teach it).
- **Prompt materialization:** 38 ms per item. Reference answers score 1 on 599/600 real items; the one
  failure was an empty transcription, now skipped.

## Tests

- `models/tests/test_rl_rewards.py` (13 tests): parser round trips and rewards.
- `models/tests/test_rl_dapo.py` (9 tests), covering the list in RA_DAPO.md:
  - asymmetric clipping bounds;
  - token-level aggregation;
  - masks;
  - refill keeps the batch size;
  - identical policies give the plain policy gradient;
  - chunked backward equals the direct loss;
  - prompt build + materialize on the synthetic TARs.
- `models/tests/test_rl_gspo.py` (7 tests), covering the list in RB_GSPO.md:
  - identical policies: `s_i = 1`, plain sequence-level policy gradient;
  - fixed-weight gradient equals autograd through `s_i` (also with clipped responses);
  - length normalization; clip bounds for positive and negative advantages;
  - `gspo_backward` on a tiny model equals the direct loss;
  - old log-probs computed once before the first update and reused by mini-batch 2.
- `models/tests/test_rl_perception.py` (11 tests), covering the list in RC_PERCEPTION_R1.md: rewards in
  [0, 1]; matched_IoU smooth under shifts and not increasing when correct boxes are removed; grounded
  counting consistent-but-wrong < correct with small box error; RC config = RA config except the reward.
- Full suite: 292 passed; the 16 baseline failures are unchanged.

## Run order

1. **Prompt set (CPU):**
   `utils/build_rl_prompts.py --count 300000` for training, plus a small `--split val` set for
   checkpoint selection.
2. **Baseline (GPU):** `utils/rl_baseline.py` on step 2393. Put its `exclude_families` into
   `ra_dapo.toml`.
3. **Copy to MN5:** the step-2393 HF model and the prompt set.
4. **Smoke test:** 1 node, 50 steps (`--rl.steps 50`, `--training.save-steps 50`).
5. **Full run:** 4 nodes, 300 steps.

## GPU utilization (MN5)

Generation dominates an RL step, so utilization comes from large, well-packed generate calls and
from never letting the GPU wait for the CPU:

- **Prefetch:** a background thread prepares the next prompts (TAR reads, image decoding, resizing,
  rendering) while the GPU generates and trains (`rl/trainer.py: _prefetch_loop`).
- **One large generate call per step:** the first round asks for `need / (1 − discard rate)` prompts
  (running estimate), so refill rounds are rare. Each extra round would be a smaller call that also
  makes ranks wait for each other.
- **Large batches:** `prompts_per_rank = 8` × 8 rollouts ≈ 90 sequences per call (`generation_rows`
  up to 256). Prompts are sorted by length cap and expected answer length to reduce padding.
- **Memory:** the generation KV cache is freed before the training passes.
- **Budget (both RA and RB):** 200 rollout batches × 128 prompts × 4 updates = 800 optimizer updates
  and 25.6k prompts, about 8 h on 4 nodes. The plan's 300 updates are reached at batch 75. A checkpoint
  is saved every 100 updates and none is deleted (`checkpoint_keep_last = 0`), so a checkpoint from
  before any late degradation can be chosen by benchmark.
- **Logged per step:**
  - `rl/time/{prompts,generate,rewards,logprobs,update}`;
  - `rl/rollout_tokens_per_s_per_gpu`;
  - `rl/memory_{generation,training}_gb` (worst rank);
  - `rl/discard_rate_estimate`, `rl/micro_batches_per_rank`.

  The smoke test shows from these where time goes.

**Next levers after the smoke test:**

1. **Fast GatedDeltaNet kernels for generation.** transformers uses `flash-linear-attention` (`fla`)
   when it is installed; otherwise it runs plain PyTorch. Install `flash-linear-attention==0.6.0` and
   `fla-core==0.6.0` (Triton, no compilation) into the MN5 environment as offline wheels. Not done:
   installing packages needs the user's go-ahead.
2. **Per-family length caps** (`rl.family_max_new_tokens`) from the baseline's
   `p95_response_tokens` / `max_response_tokens`. One 4,096-token answer holds a whole generate
   batch.
3. **Raise `prompts_per_rank`** if `rl/memory_generation_gb` leaves room and the generation time
   per token keeps falling with batch size.

### Measured 2026-10-28 (local RTX PRO 6000, shared with the baseline run)

- **fla kernels (overlay, opt-in via `COMIC_EXTRA_PYTHONPATH`): same results, little speed.**
  - Greedy answers differ only by bf16 rounding (box coordinates ±1–3); the reward is equal on 23 of
    the 24 differing answers; mean reward 0.608 vs 0.613.
  - Speed-up only 1.09×: the GatedDeltaNet math is not the bottleneck.
- **The bottleneck was answer length spread inside a batch:** median 36 tokens, p90 506, max 1,024
  (cap). A call runs until its longest answer ends, so only 15% of decode steps were useful.
- **Fixes:**
  - **Length buckets:** a generate call now holds one length bucket (powers of two).
  - **Per-prompt caps:** `min(cap, max(64, 3 × reference answer tokens))`.
  - **OOM split:** a call that runs out of memory is split in half.
  - `generation_rows` 256 → 128: 256 rows ran out of memory during image prefill on the shared GPU.

### Smoke tests 2026-10-28 (1 node, 25 rollout batches, 4 mini-batches; jobs 48205072 RA, 48207616 RB)

- **Both trained all 25 rollout batches**: about 110 s per rollout batch (generation about 45 s),
  32 valid groups per step, with 45–55% of groups discarded (all 8 answers scored the same). Mean
  answer length was about 130 tokens. RA token clip fraction was 0.002–0.004 per side.
- **Both crashed at the first family re-check (batch 25)**: cuDNN attention failed with CUDA error 2
  (out of memory) while generating long graph answers. The OOM split did not catch it (it was not
  a `torch.OutOfMemoryError`). Fixed: generation empties the PyTorch cache first, and cuDNN
  out-of-memory errors also split the call. Checkpoint saving and validation (also at batch 25) were
  never reached, so they are still untested.
- **SFT-step logs were dropped by W&B** (deferred one SFT step, then older than the RL steps). Fixed:
  flushed right after the SFT step.
- **The console clip line showed DAPO's token clip (always 0) for GSPO.** It now shows the sequence
  clip fraction.
- **SFT guard:** the first guard step had loss 1.09 and grad norm 45 (clipped to 1). Later steps
  fell to 0.43 / 3.0. The guard uses the data-v2 pipeline (new task forms, integer coordinates),
  which run 1 never trained on, so it also teaches new data, equally for RA and RB.

### Smoke tests 2026-10-29 (1 node, 4 rollout batches; jobs 48223638 RB, 48224748 RC)

- **RB passed every stage:** family re-check at batch 2, SFT step, validation (`val/macro_family_loss`
  0.841) and checkpoint at batch 4.
- **RB sequence clip fraction: 15–20% per side** (about a third of all responses). Mini-batch 1 never
  clips, so about half of the off-policy responses get no gradient. That is higher than the ~15%
  reported in the GSPO paper. We kept the plan's 3e-4 / 4e-4; watch `rl/lag{1,2,3}/seq_clip_fraction`.
- **RC ran out of memory in the SFT guard step** (FSDP gradient accumulation, after batch 3). The GPU
  was near its limit in all runs: the generation model (~4.4 GB) stayed on the GPU while training, and
  blocks cached by the RL update were kept. Fixed: the generation model moves to CPU outside generation
  (2.5 s out, 0.8 s back; weights and greedy answers checked identical on GPU), and the cache is
  released before the SFT step. The re-check now syncs the current policy first.
- **Time costs at 1 node:** family re-check about 10 min (long graph answers), validation 18.5 min
  (about 5 min expected on 16 GPUs).

## rd_e04_dapo: DAPO on e04 (2026-11-01)

- **Why:** ra_dapo (from run 1) improved the rewarded tasks but lost the end-to-end box-pair format
  (PopManga e2e speaker 0.433 → 0.014); e04 has that format (0.632 at step 1700).
- **What:** same DAPO setup as ra_dapo, plus:
  - start from e04's HF export;
  - prompt recipe `e04` (`rl/prompts.py RL_GROUPS_E04`, `utils/build_rl_prompts.py --recipe e04`) with
    end-to-end answers `e2e_speaker_pairs`, `e2e_tail_pairs`, `e2e_character_groups` (~19% of the
    80k-item set `rl_prompts/v2_e04`);
  - SFT guard steps on e04's data settings; v4 validation; no excluded families.
- **Rewards:**
  - box pairs: `rl/rewards.py box_pairs_reward`. Predicted boxes are merged, matched 1:1 to the reference
    at IoU ≥ 0.5, and pairs translated to reference IDs; reward = 0.85 pair F1 + 0.15 box F1. A
    detection-style answer (`{"text_box"}` only) is invalid and scores 0.
  - groups of boxes: `groups_f1`.
- **Checks:** reference answers score 1 on 180 real items in all three format pools; 313 tests pass
  (16 baseline failures unchanged).
