# Fixed comic validation

Keep the entire held-out validation split. Periodic validation can evaluate a
smaller, fixed task manifest instead of walking every pair or every possible task.
The default builder requests 160 examples per registered task family (about 5,120
examples for 32 families). This is a starting budget, not a statistical guarantee.

The CPU builder scans only validation TAR headers and JSON metadata. It reservoir
samples candidates across the scan, then decodes and tokenizes shortlisted images.
It writes a new manifest and report; it never rewrites TARs, annotation JSON, splits,
or the task catalog. Run preparation once, not before every validation step.

## Build locally for the MN5 configuration

Run from the repository, replacing the dataset, catalog and output paths:

```bash
source scripts/comic_env.sh
"$COMIC_ENV/bin/python" utils/build_comic_validation.py \
  --config configs/mn5/comic_qwen3_5_2b.toml \
  --model-dir /data/151-3/comics/models/Qwen3.5-2B \
  --dataset-root /path/to/final_energon_dataset \
  --catalog /path/to/task_catalog_v1.json \
  --per-family 160 \
  --seed 1234 \
  --output /path/to/validation_manifests/comics_v1.json
```

Using the MN5 config preserves its sequence length and image size while loading
the processor locally. No model weights, GPU work or internet access are needed.
The dataset must contain `.nv-meta/split.yaml`. TARs must be uncompressed with
members grouped by sample, as in the training dataset.

The adjacent `comics_v1.json.report.json` lists selected families, page counts,
answer formats, estimated context buckets, rejection counts and shortages.
By default a shortage writes the report but does not write a manifest. Review
the report, then choose a new filename and use `--allow-partial` if the missing
coverage is acceptable. A shortage can mean insufficient eligible data or that
the bounded candidate reservoir exhausted usable examples; it is not proof that
the family is absent from the dataset.

For a quick preparation test, use `--max-pages 200 --per-family 2 --allow-partial`.
The default `--max-pages 0` scans all validation metadata. Do not use a bounded
scan as evidence of full validation coverage. `--families captioning detection`
restricts the requested families explicitly for debugging.

Manifests record the answer-format version. Manifests built before the
instruction-driven formats (`answer_format_version` 2) are rejected with
"Validation encoding policy changed"; rebuild them with the current code. New
manifests cycle through `normal`, `list`, `dictionary` and `structured`.

## Use during training

Transfer the manifest alongside your data. TAR references are relative to the
configured `comic_root`, so local and MN5 root paths may differ. Keep the same
catalog, model tokenizer, chat template, sequence length and image settings.

```bash
sbatch scripts/comic_mn5.sbatch \
  --data.comic-val-manifest /path/on/mn5/comics_v1.json \
  --data.val-every 500
```

Alternatively set `comic_val_manifest = "/path/on/mn5/comics_v1.json"` in `[data]`.
With a manifest, **every entry is evaluated** at each validation event;
`val_batches` applies only when the manifest path is empty. `val_every = 0`
still disables periodic validation. No non-existent manifest is enabled in the
default configs.

The manifest freezes page references, resolved tasks/targets, rendering, answer
formats and seeds. Single-page tasks and available 2–4-page tasks use the same
encoder as training. Formats rotate through normal, list and dictionary within
each family. This balances families, not every recipe/question, source, page
count or context bucket; inspect the report for actual coverage. Validation
selection does not follow changing training sampling weights.

Each GPU processes one example per validation forward with one packed row.
Training microbatch settings remain unchanged. Entries are distributed globally,
not sampled independently per rank. Padding forwards keep collective counts
equal when entries do not divide evenly across GPUs; padding is excluded from
all metrics. Thus the same examples are scored on 1, 4 or 32 GPUs, although
floating-point results need not be bit-identical across layouts.

Validation reads selected TAR members directly by offset. File sizes and selected
payload hashes detect stale data; changing or repacking TARs requires rebuilding
the manifest. Keep datasets immutable during training. Version manifests when
changing selection or encoding settings so scores remain comparable.

## Metrics and runtime

W&B receives overall token-weighted loss, per-family/page-count/context/format
loss and teacher-forced token accuracy, example and token counts, macro-average
family loss/accuracy, manifest identity and validation wall time. These are
teacher-forced metrics, not generated-answer exact match or detection AP.

With 5,120 entries and 32 GPUs there are 160 validation forwards per GPU. Actual
time depends on image and token lengths, I/O and synchronization; measure
`val/seconds` before choosing the production interval. A separate larger
manifest can be used for milestone evaluation. Keep frequent validation small
enough that its measured time is a modest fraction of training time.

Implementation is covered by CPU synthetic selection/replay and packing tests;
multi-node GPU validation still requires a smoke test on MN5.
