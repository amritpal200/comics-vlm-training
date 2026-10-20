# Qwen3.5-2B comic training

This is the first debugging integration, not a production throughput claim.
It supports **single-page, two-page, and three-page tasks**. Local runs are for
inspection/debugging; main training belongs on MN5. All commands below are
user-run. No model training, real dataset index build, or environment installation
was performed by the implementation agent.

## What goes into the model

Complete TAR JSONs and the frozen catalog are required. The loader resolves a
selected recipe lazily and constructs `instruction + input` as the user prompt.
Only the canonical output is the assistant target. The default answer is a JSON
value; `comic_answer_format="wrapped"` requests `{"answer": value}` instead.
No new vocabulary entries are added. Saved `$ref`/`$box` operators are resolved,
not sent as model tokens. Literal reference formatting such as `<bbox>` in an
existing recipe stays ordinary text in the existing tokenizer.

Reference outlines and masks are applied to image copies. Target boxes and
provenance never enter the prompt. Full-image resizing preserves normalized
0–1000 coordinates; the comic encoder rejects extreme aspect ratios that would
require padding. Original image dimensions must match prepared task metadata.

## Multipage sampling and restoration

`comic_data.py index` builds an auxiliary SQLite sequence index, containing
sample keys, split membership, original sequence positions and TAR member
offsets. It reads JSONs, verifies their source/catalog hashes and references,
and checks image bytes against stored image hashes when present,
but does not modify TARs or expand all question variants. This is a new index
for the trainer, separate from Energon's `.nv-meta/index.sqlite`.

Energon distributes/shuffles **anchor pages**. An anchor looks up at most its next
two original positions in the same sequence and split. Neighbours are fetched
by direct byte offsets; there is no per-sample TAR scan or chapter-sized buffer.
This works across TAR/worker boundaries without grouping arbitrary shuffled pages.
Duplicate positions, missing positions, chapter boundaries and split boundaries
stop a window. Gap-tolerant selection is not implemented.

This deliberately differs from ComicMaestro's disjoint streaming `iter_samples`:
every anchor can emit a task, and its neighbours may also appear as other
anchors/context. Probabilities refer to anchor selections, not unique page
coverage or token percentages. Defaults are 20% multipage attempts, with a
50% preference for three pages when three are available. Short chapters,
disabled tasks and context filtering change the observed ratio.

Training uses Energon's restorable per-sample random seed. Validation uses a
stable hash of split, sample key and `val_seed`; it never consumes the training
task RNG. Read-only SQLite/catalog resources are loaded once per worker.
Restore keys stay attached to the anchor and neighbour provenance is retained.
Keep dataset, index, catalog, worker/rank layout and sampling configuration
unchanged for an exact loader resume.
Comic runs save a `comic_contract.json` beside each checkpoint and reject
incompatible data/sampling/layout changes at resume. Checkpoint and loader-state
errors are fatal for comic runs rather than silently restarting the data stream.

Family probabilities come from `context_index`, not the known incorrect
`family_recipe_indices` shared-prefix field. Zero-weight buckets/families are
excluded. The training tokenizer is reused for online multipage estimates,
so the catalog's preparation-machine tokenizer path need not exist on MN5.
The catalog itself is not changed. Exact processor lengths are still checked.
An oversized selected example is skipped, never truncated.

Worker logs include available/selected/encoded page counts, selected task
families, fallback and skip counts. These are diagnostic worker-local counters,
not checkpointed global statistics.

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

Setup refuses an existing environment. If interrupted after environment creation,
inspect the failure; resume the printed compile/sync/install steps manually or
choose a fresh `COMIC_ENV`. It does not automatically delete/recreate anything.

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

## 2. Build the sequence index (CPU, user-run)

```bash
"$COMIC_ENV/bin/python" utils/comic_data.py index \
  --root /data/151-3/comics/prova_energonWebdataset \
  --catalog /data/151-3/comics/task_catalog/task_catalog_v1.json \
  --output /data/151-3/comics/prova_energonWebdataset/comic_sequences.sqlite
```

This scans the 16 example TARs, including image bytes for hash checks.
Missing/stale task recipes are fatal:
having Magi/Qwen annotations alone is insufficient. Failures leave the old index
intact; an interrupted build can leave a temporary `.comic-index-*` file.
Rerun from the start. `--overwrite` explicitly replaces a completed index.

The current mixed-source split intentionally permits series overlap for debugging.
The sequence index nevertheless prevents multipage windows crossing splits.
Validation/test results on this dataset are pipeline diagnostics, not unbiased
generalization scores.

When adding TARs or changing splits: update Energon metadata first, then rebuild
this index **between runs**. The original preparation tool's series-disjoint
guard still applies; it will reject the deliberately overlapping debug split.
Do not use its `--overwrite --split-file` command on this debug split expecting
it to waive that guard. The already-prepared split metadata can be used directly.

## 3. Inspect actual model inputs (CPU, bounded)

Run all three commands. Each examines at most 200 anchors, writes 12 accepted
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

## 4. Local 20-step debugging run (user-run)

On an allocated GPU, choose the GPU IDs explicitly:

```bash
CUDA_VISIBLE_DEVICES=0 NGPUS=1 bash scripts/comic_train.sh
```

Default: pretrained Qwen3.5-2B, full parameter training, FSDP TP=1, 8192-token
packed rows, activation checkpointing, bf16 master weights with stochastic-round
AdamW, compile disabled. All three page counts are enabled. Hardware memory
fit and training correctness remain unverified until this run.

W&B logs stay offline under `/data/151-3/comics/training_runs/wandb`.
Validation runs every 10 steps on a fixed prefix of 8 batches per data rank,
using assistant-token-weighted loss. It is a bounded debug measurement, not a
full validation pass. It uses the `val` split only; test data is untouched.
Periodic validation currently requires TP=1. All DP ranks stop at the shortest
available validation prefix so FSDP collectives stay aligned.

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

## 5. Offline MN5 handoff

Target supplied by the user: x86_64, RHEL 9.6/glibc 2.34, four H100 GPUs reporting
65,247 MiB each, driver 595.91.07. CUDA 13.2 and GCC 13.2 modules are available.
The dependency choice follows the repo's cu130 torch build; extension/kernel
compatibility with the MN5 module still needs the allocated-node preflight.

Only after local validation:

```bash
bash scripts/bundle_comics.sh
```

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
  `energon_metadataset.yaml`, splits and `comic_sequences.sqlite`.

Preserve TAR mtimes (`rsync -a`); otherwise rebuild the comic index on MN5.
Never rebuild/modify an index or dataset while a trainer is using it. Keep the
transferred Python runtime at its install path after creating the MN5 environment.

On MN5:

```bash
cd ~/Comics/vlm-training
export COMIC_STORAGE=/YOUR/PROJECT/comics
bash scripts/install_comics_offline.sh "$COMIC_STORAGE/training_env_bundle/offline"
source scripts/comic_env.sh
mkdir -p logs
```

The local config paths need overriding for a standalone MN5 preflight/inspection
config; the supplied Slurm script overrides model/data/catalog/output paths for
the training command. Use a copied TOML with MN5 paths for preflight before
submission. On an allocated GPU node, load the same CUDA/GCC modules and run
`comic_preflight.py --config YOUR_MN5_CONFIG --cuda`.

Submit a short debugging job before any main run:

```bash
sbatch --account=YOUR_ACCOUNT --export=ALL scripts/comic_mn5.sbatch
```

No account or project path is guessed. The script defaults to one node/four GPUs;
it supports `sbatch --nodes N` but scaling is not validated by the local CPU tests.
Main-run steps, context length, split quality and sampling weights should be
chosen after inspection, memory measurement and local/MN5 debug runs.
