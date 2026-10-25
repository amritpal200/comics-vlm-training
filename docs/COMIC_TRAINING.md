# Qwen3.5-2B comic training

This is the first debugging integration, not a production throughput claim.
It supports **single-page, two-page, three-page, and four-page tasks**. Local runs are for
inspection/debugging; main training belongs on MN5. All commands below are
user-run. No model training or environment installation
was performed by the implementation agent.

For a fixed, family-balanced subset of the held-out validation pool, see
[Fixed comic validation](COMIC_VALIDATION.md). The manifest is optional and
preserves the same selected examples across GPU counts.

## What goes into the model

Images whose resized aspect ratio exceeds 200:1 are skipped with reason
`extreme_aspect_ratio`. Logs include selected page keys, TAR names and original/
resized dimensions. If a selected multipage task contains such an image, that
selected group is skipped; unselected pages remain in the rolling buffer.
No padding, cropping, coordinate changes or dataset rewrites are performed.
Dimension/annotation mismatches still fail explicitly. Fixed-manifest validation
fails if a frozen example becomes unavailable, rather than silently shrinking
the evaluation set. Adapter contract version 7 records this training skip policy;
older checkpoints are not exact-stream compatible.

Images may use `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tif`, `.tiff`, `.gif`,
or `.image` TAR member extensions. `.image` is decoded from its actual image
bytes (for example PNG or JPEG), not treated as a distinct image codec. Invalid
or animated `.image` payloads fail explicitly. Each sample still requires exactly
one image and its prepared `.json`; `.annotation` is not a replacement for that JSON.
This works for both training and CPU inspection without renaming TAR members.

The extension does not determine multipage eligibility. When prepared order is
present, use its sequence and page position. When order is null/missing, assume
adjacent pages in the same TAR belong together, as requested for PopManga and
other sources. No parsing of `old_annotations.path` or `download_metadata` is
required. Temporary order metadata is passed to the task resolver in memory;
stored JSONs and TARs are not changed.

Complete TAR JSONs and the frozen catalog are required. The loader resolves a
selected recipe lazily and constructs `instruction + input` as the user prompt.
The canonical output is serialized as the assistant target in a format that the
prompt's last line requests. The model must follow that instruction: a model
trained on one fixed layout per task ignored benchmark instructions such as
`objects with key "box"` and answered in its training layout. The default
`comic_answer_format="mixed"` samples four lossless formats with equal weights
(change `[data.comic_format_weights]` to change the mix; `data/comic_formats.py`):

- `normal`: plain text for strings, a bare integer for counts, `true`/`false`,
  canonical JSON otherwise. Several instruction wordings.
- `list`: a JSON list. An answer that is already a list is returned unchanged,
  never wrapped again; a scalar or object becomes a one-element list.
- `dictionary`: `{"<key>": answer}`. The key varies (`answer`, `count`, `boxes`,
  `text`, ...) and is always named in the instruction.
- `structured`: a shape-specific layout named in the instruction. Box lists as
  `[{"box"|"bbox"|"bbox_2d"|...: [x1,y1,x2,y2]}]`, corner objects
  (`x1..y2` or `xmin..ymax`) or explicit bare boxes; single boxes likewise;
  identity groups as objects; `yes`/`no` for booleans; JSON strings; text lists
  as plain lines, numbered lines or objects; nested `bbox` fields renamed to a
  requested key. Answers without such a layout (plain counts) use `dictionary`;
  metrics and validation record the format actually used.

Single-page load-time variants and identity balancing (`data/comic_variants.py`,
`data/comic_tasks.py`; stored data unchanged; seeded like formats):

- `character_identity` is ~95% yes/no pairs (~85% "different") by entry count.
  With `comic_identity_balance`, a yes/no pair is chosen with
  `comic_identity_pair_share` (else "group all characters by identity") and a
  "same" pair with `comic_identity_positive_share`, when the page has one.
  Recipes are classified by catalog definition, cached per worker. A local
  simulation gave grouping/different/same 61/22/17% (was 35/44/20%); grouping is
  above 50% because some context buckets contain only grouping tasks.
- `identity_retrieval_crop` (`comic_identity_crop_probability`, default 0.33 of
  coordinate-mode `identity_retrieval`): the full page plus a crop of the
  reference character as a second image (`Page:` / `Character crop:` labels), no
  coordinates. The answer is every appearance on the page, including the cropped
  one, sorted top-to-bottom. It is logged and validated as its own family.
- Extra drawn references (`comic_extra_marked_probability`, default 0.22): a
  coordinate-reference task is drawn with catalog palette outlines, its input
  boxes become `{"color": ...}` and the instruction uses the prepared marked
  wording. With the prepared ~10% marked tasks this gives ~29% drawn references
  (local simulation 28.7%). Masked and multi-page tasks are never converted.

- Combined detection (`comic_multi_detection_probability`, default 0.3 of
  single-page detection draws, family `detection_multi`): 2–4 whole-page
  categories of the same page in one prompt; the answer is an object keyed by
  category (`panels`, `characters`, `texts`, `tails`), keys named in the prompt.
- Question paraphrases (`comic_paraphrases`, `comic_paraphrase_probability` 0.5):
  `assets/comic_question_paraphrases.json` holds 4 meaning-preserving paraphrases
  for each of the 87 single-page and 26 multi-page catalog templates. A task is
  paraphrased only if its template and parameters reproduce its question exactly;
  the table is validated against the catalog at worker start.

Loss and schedule (production):

- `training.loss_normalization = "example"`: every example weighs the same (token
  weight 1/its answer length; normaliser = global example count). With per-token
  loss, a local simulation gave page/sequence structure ~75% of the loss and
  counting/yes-no ~0%. Validation keeps per-token loss per family.
- `training.progress_decay_ratio = 0.15` with `min_lr_ratio = 0.1`: warmup by steps,
  then constant, then cosine decay over the last 15% of data progress (pages
  consumed / training-split pages from `.nv-meta/.info.json`). Logged as
  `train/data_progress`.
- `training.extra_save_steps = [100, 250]`: extra checkpoints never pruned.

Coordinates stay `[x1, y1, x2, y2]` in 0–1000 page coordinates in every format.
Single-page prompts omit the `Page 1:` image label half the time (benchmark
style); multi-page prompts always label pages. The selection is seeded, so
exact resume and fixed validation remain reproducible. Set `comic_answer_format`
to one name to force it. Legacy `json` and `wrapped` keep their old fixed wording.
Benchmark prompts are deliberately not copied into training, so benchmark
results measure instruction following rather than memorized wording.
Final processor token counts, after formatting, enforce the sequence limit.
No new vocabulary entries are added. Saved `$ref`/`$box` operators are resolved,
not sent as model tokens. Literal reference formatting such as `<bbox>` in an
existing recipe stays ordinary text in the existing tokenizer.

Reference outlines and masks are applied to image copies. Target boxes and
provenance never enter the prompt. Full-image resizing preserves normalized
0–1000 coordinates; the comic encoder rejects extreme aspect ratios that would
require padding. Original image dimensions must match prepared task metadata.
The adapter caps the longest side at 1024 pixels, preserving aspect ratio; it
never forces a square. Qwen's processor subsequently rounds to its patch grid
and may upscale small images to its minimum pixel budget. Its requested maximum
pixel budget is 1,048,576. Saved previews are before this final processor resize.

## Multipage sampling and restoration

Comic training reads pages sequentially from each TAR. Training shuffles TAR
order, disables page shuffle buffers and shard interleaving, and preserves arrival
order during packing. Energon may partition a TAR into contiguous worker/rank
ranges; each range remains ordered, and workers can advance independently.

The adapter uses a rolling buffer of at most four pages. After selecting an
example it consumes only its selected pages and refills the buffer. Thus two-page
selection can produce pages 1+2, 3+4, 5+6 without forced single-page block tails.
Groups stop at TAR/dataset boundaries and explicit chapter changes, gaps or duplicate positions;
they never cross worker/rank ranges. Oversized/unavailable tasks can be skipped.
Normal reading does not reopen pages as overlapping context; checkpoint restore
may reread buffered pages by their Energon restore keys.

The four explicit probabilities must be nonnegative and sum to one:

```toml
[data]
comic_single_page_probability = 0.70
comic_double_page_probability = 0.15
comic_triple_page_probability = 0.10
comic_quadruple_page_probability = 0.05
```

These target example counts, not fractions of pages or tokens. Boundary and task
availability fallbacks still affect the achieved mixture; both requested and
accepted page counts are logged. No page shuffle or length-based packing reorder
is applied.

Four-page tasks reuse the existing per-page annotation references and catalog
templates at runtime. No TAR, task JSON, frozen catalog, or Energon metadata
rewrite is needed, even when the legacy catalog declares `max_pages: 3`.
The training adapter extends the resolver in memory; the installed data package
does not need rebuilding. Whole-middle-page masking remains a three-page task.
The final processed 32,768-token limit still applies. A short TAR tail can fall
back to fewer pages. W&B logs requested and actual four-page counts/percentages.
Generic configurations retain the old three-page mix unless the fourth
probability is enabled; the comic TOML above enables four pages by default.
This changes the checkpoint data contract to version 5: start a fresh run for
the new sampling policy, rather than resuming the old exact data-loader state.

There is no additional comic SQLite index and no index-building command.
Existing Energon metadata (`.nv-meta`, `.tar.idx`) remains required. Catalog identity is checked as tasks are resolved. Per-page annotation checksum
verification is disabled in training and inspection to avoid repeated JSON hashing.
References and image dimensions are still checked when used. There is no full-dataset
image-byte checksum scan before training. Changes to raw fields therefore do not
fail just because of the old annotation hash, but removing referenced fields can
still break a task.

Training seeds each selection from its worker seed and checkpointed selection
counter. Validation uses a stable hash of split, sample key and `val_seed`.
Energon checkpoints the lookahead buffer's input keys and the selection counter;
restoring an encoded sample uses its saved input keys and task seed. Keep dataset,
catalog, worker/rank layout and sampling configuration unchanged for exact resume.
The version-4 `comic_contract.json` rejects checkpoints from older indexed or
fixed-block loaders. Dataset identity uses split membership and TAR sizes/mtimes.
Per-rank metric counters are saved beside loader state and restored on resume.
Checkpoint and loader-state errors are fatal for comic runs.

Family probabilities come from `context_index`, not the known incorrect
`family_recipe_indices` shared-prefix field. Zero-weight buckets/families are
excluded. The training tokenizer is reused for online multipage estimates,
so the catalog's preparation-machine tokenizer path need not exist on MN5.
The catalog itself is not changed. Exact processor lengths are still checked.
An oversized selected example is skipped, never truncated.

## Task/context controls and W&B metrics

`[data.comic_family_weights]` controls task **families**, not individual question
templates. Unlisted families have weight 1; zero disables a family. Single-page
selection first chooses an eligible context bucket, then a family with these
weights, then an eligible recipe/wording. Multipage selection makes bounded
attempts to match the requested bucket and may fall back to another enabled
bucket. Weights are conditional on available tasks, not exact global frequencies.

The comic configs use these context weights, fixed throughout training. The 8K
bucket was raised from 0.15 (12K from 0.50, 20K from 0.15) to get more 8K examples:

```toml
[data.comic_context_weights]
4096 = 0.10
8192 = 0.45
12288 = 0.25
20480 = 0.10
28672 = 0.10
```

Weights apply only among buckets a page actually has. In the local dataset
(16,260 pages) every page has 4K single-page tasks, only 5.8% have 8K tasks, and
none have longer single-page tasks; longer examples come from multi-page tasks.
A selector simulation on 3,000 local pages gave achieved shares 4K/8K/12K/20K of
86.9/11.3/1.7/0.1% with the old weights and 83.0/15.8/1.1/0.1% with these, with
an unchanged page-count mix. Raising multi-page probabilities (0.55/0.20/0.15/0.10)
would give about 23% 8K but changes the page mix; it is not enabled.

The task buckets still stop at 28,672. The final 32,768-token limit leaves up to
4,096 tokens of headroom above that estimate for dynamic formatting and processor
differences; this is not a guarantee that every task fits. Exact processed examples
above 32,768 are skipped, never truncated. Buckets use estimates, not a required
output length. Smaller tasks
can be packed together in a row. The catalog itself is not modified.

Automatic validation-driven sampling is **deferred**. Its prerequisite per-family
validation metrics are implemented, but eight debug batches per rank are not a
balanced evaluation of every task. Safely adapting weights also requires versioned
updates across prefetched workers and checkpoint replay. No probability changes
silently during a run; `sampling/adaptive_enabled` is zero.

Every `comic_metrics_interval=10` steps (and the final configured step), W&B adds:

- `data/total/*`: cumulative examples, page-image/annotation pairs consumed,
  nonpadding tokens, vision placeholder tokens, text/control tokens, supervised
  answer tokens, padding tokens, and per-family/format/context/page-count counts.
  Pair counts include repeated presentations; these are not unique-page counts.
- `data/window/*`: those counts since the previous metric snapshot.
- `data/percent/*`: cumulative usage percentages on a 0–100 scale, with all
  consumed training examples as the denominator. `data/window_percent/*` gives
  percentages since the previous metric snapshot. Both cover task families,
  page counts, context buckets, answer formats, and requested page/context counts.
  Counts are summed across ranks before dividing; counters persist across resume.
  For example, `data/total/family/detection=10000` and
  `data/percent/family/detection=25` mean detection was used in 10,000 of 40,000
  examples. `pages/2` counts double-page examples; `context/20480` counts examples
  in the estimated 20K context bucket, not examples with exactly 20,480 tokens.
  Each dimension has its own distribution: one example contributes to a task,
  a page count, a context bucket, and a format. Do not add counts across dimensions.
- `sampling/observed/*`: achieved window frequencies; `sampling/target/*` records
  configured page/context/format targets; `sampling/task_weight/*` records family
  weights (unlisted/observed families use 1). Initial settings are also in run config.
- Fallback and skip counters. Skip events are carried into the next accepted
  example in that worker; terminal skips with no following example are not included.
- `gpu/rank_N/*`: memory allocated/reserved/peak for each rank, plus utilization,
  temperature and power if NVML is available. An availability flag distinguishes
  missing telemetry from zero utilization.

Counts originate from batches consumed by the trainer, never worker prefetch.
Metrics are summed across data-parallel ranks and written by the logging rank.
Vision tokens mean expanded image placeholders seen by the language model,
not raw vision-encoder patches; text counts include chat/control tokens. This
preserves `nonpadding_tokens = vision_tokens + text_tokens`.

Existing loss/LR/gradient norm/throughput/timing/packing/memory plots remain.
Validation now logs loss, supervised token count, example count and
**teacher-forced token accuracy**, broken down by task family, context bucket,
page count and answer format. Token accuracy is not generated-answer accuracy,
IoU, OCR CER or semantic caption quality; generation-based task metrics remain
future work. Only groups encountered in the fixed bounded prefix are reported.
Train/validation metrics at the same optimizer step share the W&B history row.
All logs remain offline on MN5 and can be synchronized manually afterward.

## 1. Install the candidate local environment

```bash
cd /home/asingh/Comics/Code_trainVLM/vlm-training
bash scripts/setup_comics.sh
source scripts/comic_env.sh
```

Storage:

```text
/data/151-3/comics/.cache/uv_cache/cache
/data/151-3/comics/.cache/uv_cache/python
/data/151-3/comics/.cache/uv_cache/envs/comic-vlm
```

`requirements-comics.in` reconciles the documented `attn-gym[linear]` dependency
with `apache-tvm-ffi==0.1.12` / `tilelang==0.1.14`, removes the incompatible
`flash_qla` choice, and adds `spmd-types`. It preserves the repo's requested
torch 2.14 / Transformers 5.16.1. **It is a candidate, not a tested environment
lock.** The user-run resolver creates `training_env_bundle/requirements-comics.txt`.
If resolution fails, stop and keep its error; do not replace versions arbitrarily.
`pyproject.toml` and the legacy `requirements.txt` are not used for this environment.

The setup builds a content-versioned `comic-maestro-data` wheel containing the
existing data modules and JSON resources, without Magi/inference dependencies
or the full package's Python 3.11 restriction. Synthetic checks exercise those
modules on Python 3.13; production compatibility still needs the checks below.
Do not install `comic-maestro` alongside this data wheel (same import namespace).

Setup uses uv's `--torch-backend cu130` for PyTorch packages and PyPI for ordinary
dependencies. This avoids older packages on the PyTorch index shadowing PyPI.

Setup refuses an existing environment unless explicitly resumed. After a failed
installation, retry with `bash scripts/setup_comics.sh --resume`. This checks that
the existing environment uses Python 3.13, then repeats dependency resolution,
sync, and data-wheel installation. Sync reconciles installed packages to the
resolved requirements; the environment is not deleted or recreated.

Check imports/config first; then use an allocated local GPU for the tiny kernel
check. This does not load model weights:

```bash
"$COMIC_ENV/bin/python" utils/comic_preflight.py
CUDA_VISIBLE_DEVICES=0 "$COMIC_ENV/bin/python" utils/comic_preflight.py --cuda
```

Both commands read the local model snapshot. No Hugging Face network access is
needed. `compile=false` avoids the known attention-kernel fake-stride issue;
enable compilation only after the debug path and applicable parity tests pass.
The CUDA check covers convolution, not the whole GDN/model/distributed path.
CUDA kernels may still JIT-compile with `compile=false`; the allocated node must
have the compatible CUDA toolkit available, including `nvcc` where required.

The current mixed-source split intentionally permits series overlap for debugging;
validation/test results are pipeline diagnostics, not unbiased generalization scores.
When adding TARs or changing splits, update Energon metadata between runs. The
original preparation tool's series-disjoint guard still applies to this deliberately
overlapping debug split. No comic sequence-index rebuild is needed.

## 2. Inspect actual model inputs (CPU, bounded)

Run all four commands. Each examines at most 200 input pages, writes 12 accepted
examples (or fewer if unavailable), and prints skips/fallback counts:

```bash
"$COMIC_ENV/bin/python" utils/comic_data.py inspect \
  --config configs/local/comic_qwen3_5_2b.toml --split train --force-pages 1 \
  --output /data/151-3/comics/training_checks/single
"$COMIC_ENV/bin/python" utils/comic_data.py inspect \
  --config configs/local/comic_qwen3_5_2b.toml --split train --force-pages 2 \
  --output /data/151-3/comics/training_checks/two
"$COMIC_ENV/bin/python" utils/comic_data.py inspect \
  --config configs/local/comic_qwen3_5_2b.toml --split train --force-pages 3 \
  --output /data/151-3/comics/training_checks/three
"$COMIC_ENV/bin/python" utils/comic_data.py inspect \
  --config configs/local/comic_qwen3_5_2b.toml --split train --force-pages 4 \
  --output /data/151-3/comics/training_checks/four
```

Each example has images and a JSON containing exact messages, page keys, selected
family, render metadata, token count, supervised-token count and image grids.
Preview PNGs show rendered/resized inputs before the processor's patch resizing.
Existing output directories are refused; use a new directory for each inspection.
`--force-pages` changes inspection sampling only, never the TOML or stored data.
Zero accepted examples is an error. Inspect validation similarly with `--split val`.

The synthetic suite needs no model snapshot or CUDA:

```bash
"$COMIC_ENV/bin/python" -m unittest discover -s models/tests -p test_comic_training.py -v
```

## 3. Local 20-step debugging run (user-run)

On an allocated GPU, choose the GPU IDs explicitly:

```bash
CUDA_VISIBLE_DEVICES=0 NGPUS=1 bash scripts/comic_train.sh
```

Default: pretrained Qwen3.5-2B, full parameter training, DDP TP=1, 32,768-token
packed rows, activation checkpointing, bf16 master weights with stochastic-round
AdamW, compile disabled. All four page counts are enabled. Hardware memory
fit and training correctness remain unverified until this run.

W&B logs stay offline under `/data/151-3/comics/training_runs/wandb`.
Validation runs every 10 steps on a fixed prefix of 8 batches per data rank,
using assistant-token-weighted loss. It is a bounded debug measurement, not a
full validation pass. It uses the `val` split only; test data is untouched.
Periodic validation currently requires TP=1. All DP ranks stop at the shortest
available validation prefix so distributed collectives stay aligned.

To test resume from step 10 without changing the dataset, worker count or original
20-step scheduler horizon:

```bash
CUDA_VISIBLE_DEVICES=0 NGPUS=1 bash scripts/comic_train.sh \
  --training.resume-checkpoint --training.start-step 10 \
  --training.load-dir /data/151-3/comics/training_runs/qwen3_5_2b_debug \
  --training.output-dir /data/151-3/comics/training_runs/qwen3_5_2b_resume_check
```

This resumes into a new output folder. Do not rerun a fresh job into an old run's
output folder. Exact GPU numerical replay may differ with nondeterministic kernels;
the synthetic suite checks exact loader batch restoration independently.

After a successful run, export explicitly (no automatic post-training export):

```bash
"$COMIC_ENV/bin/python" utils/dcp_to_hf.py \
  /data/151-3/comics/training_runs/qwen3_5_2b_debug/checkpoint-step-20 \
  /data/151-3/comics/models/Qwen3.5-2B \
  /data/151-3/comics/training_runs/qwen3_5_2b_debug/hf-step-20
```

## 4. Offline MN5 handoff

Target supplied by the user: x86_64, RHEL 9.6/glibc 2.34, four H100 GPUs reporting
65,247 MiB each, driver 595.91.07. CUDA 13.2 and GCC 13.2 modules are available.
The dependency choice follows the repo's cu130 torch build; extension/kernel
compatibility with the MN5 module still needs the allocated-node preflight.

Only after local validation:

```bash
bash scripts/bundle_comics.sh
```

If a download fails, keep the partial bundle and retry with
`bash scripts/bundle_comics.sh --resume`. Resume checks that installed package
versions still match the saved requirements and reuses existing downloads.
Completed bundles with `SHA256SUMS` are not overwritten. Explicit download
platforms include every manylinux glibc tag from 2.5 through MN5's 2.34,
including the `manylinux_2_27` tag used by NVIDIA cuBLAS.

The Slurm launcher now defaults to `configs/mn5/comic_qwen3_5_2b.toml`:
30,720 tokens per row, 61,440 tokens per microbatch, image limit 960,
64 loss chunks, and 20 steps. Its paths match the confirmed ehpc543/uab637759
layout. Source `scripts/comic_mn5_env.sh` for the project-hosted environment and
scratch-hosted data/model/output paths. See [MN5_TRANSFER.md](MN5_TRANSFER.md)
for the current transfer, installation, and submission commands.
The local debug TOML is independent. Set `COMIC_CONFIG` to select another TOML.
Create the repository's `logs/` directory before submitting the Slurm script.

This freezes installed versions, downloads binary wheels compatible with the
target platform, copies uv and obtains the exact managed Python runtime. uv
manages installation; a uv-managed pip CLI is used solely to download wheels.
Missing binary wheels stop the command rather than triggering an undocumented
offline source build. The resulting bundle is checksummed.
The installation uses uv's documented
[`--offline`, `--no-index` and `--find-links` options](https://docs.astral.sh/uv/reference/cli/).

Transfer manually:

- Committed training repo via your existing `scripts/mn5.sh push` workflow.
- `training_env_bundle/offline/` (includes data-only ComicMaestro wheel).
- Full model snapshot, including config, tokenizer, processor and safetensors.
- Frozen catalog and full dataset directory including hidden `.nv-meta`, `.tar.idx`,
  `energon_metadataset.yaml` and splits.

Preserve TAR mtimes (`rsync -a`) when transferring data for checkpoint resume.
Never modify a dataset while a trainer is using it. Keep the
transferred Python runtime at its install path after creating the MN5 environment.

On MN5:

```bash
cd ~/Comics/vlm-training
source scripts/comic_mn5_env.sh
bash scripts/install_comics_offline.sh "$COMIC_BUNDLE/offline"
mkdir -p logs
```

On an allocated GPU node, source the MN5 environment, load the CUDA/GCC modules,
and run `utils/comic_preflight.py --config configs/mn5/comic_qwen3_5_2b.toml --cuda`
with `$COMIC_ENV/bin/python`. The dedicated TOML already has the MN5 paths.

Submit a short debugging job before any main run:

```bash
sbatch --account=YOUR_ACCOUNT --export=ALL scripts/comic_mn5.sbatch
```

No account or project path is guessed. The script defaults to one node/four GPUs;
it supports `sbatch --nodes N` but scaling is not validated by the local CPU tests.
Main-run steps, context length, split quality and sampling weights should be
chosen after inspection, memory measurement and local/MN5 debug runs.

## Adaptive family weights and sqrt loss (next run)

- `training.loss_normalization = "sqrt"`: token weight 1/sqrt(answer tokens),
  normalised by the global sum of sqrt(answer tokens). Between "token" (long box
  lists dominate) and "example" (box lists starved; lower detection recall in the
  3-pass run). Packed batches carry both weight sets.
- `data.comic_adaptive_family_weights` (optional; on in the production TOML, switch
  per run with `--data.comic-adaptive-family-weights` /
  `--data.no-comic-adaptive-family-weights`): after each validation from
  `comic_adaptive_start_step`, rank 0 appends a version to
  `<output_dir>/adaptive_family_weights.json`. Families whose validation loss fell
  least relative to the first validation get a slightly higher sampling weight:
  multiplier x clip((progress / geometric mean)^rate, 1 - max_step, 1 + max_step),
  bounded to [1/max_ratio, max_ratio]. Masked-caption and load-time variant families
  are excluded. Workers reread the file at most every 10 s; each sample's restore key
  records its weight version, and the file is saved in every checkpoint and restored
  on resume, so buffered samples replay exactly. New samples generated within ~10 s
  of an update may use the previous version, so a resumed stream is not bit-identical
  to an uninterrupted one around updates. W&B: `sampling/adaptive_multiplier/*`.
