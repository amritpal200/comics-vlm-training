# Comic data v2: multi-turn, hierarchical sampling, grounded answers

Load-time changes only: the dataset, the catalog and the validation manifest are unchanged
(FORMAT_VERSION 6). Every switch is off by default, and the defaults reproduce the baseline
exactly. This was checked on 120 real pages against commit 117429b: same tasks and
byte-identical prompts. Checkpoints from before data v2 still resume, because default v2
settings are left out of the resume contract.

## Switches (`[data]`)

| switch | default | e02 | what it does |
|---|---|---|---|
| `comic_turns_weights` | `{1: 1.0}` | `{1: .25, 2: .25, 4: .3, 6: .2}` | questions per image view |
| `comic_chain_probability` | 0 | 0.15 | multi-turn sample as detect(X) → count(X) → ID-pair links |
| `comic_hierarchical_sampling` | false | true | group → family → category → recipe sampling |
| `comic_group_weights_file` | "" | `assets/comic_group_weights.json` | fitted group availability correction |
| `comic_density_multiplier` | false | true | crowded pages: more localization/relations/counting |
| `comic_count_with_boxes_probability` | 0 | 0.3 | `counting_grounded`: `{"boxes": [...], "count": n}` |
| `comic_graph_relations_probability` | 0 | 0.3 | `graph_speaker` / `graph_tail` / `graph_groups` page graphs |
| `comic_drawn_references` | true | false | false: no drawn-reference task at all |
| `comic_extra_marked_probability` (existing) | 0.22 | 0 | no extra drawing at load time |
| masked-caption family weights (existing) | 0.2 | 0 | masked-caption tasks removed |

## Multi-turn (`data/comic_encoder.py: extra_turns`, `data/comic_tasks.py: render_conversation`)

- **Turn count:** drawn per training sample. Validation and fixed tasks always stay single-turn.
- **Same image view:** all turns share the images, which only appear in the first user turn.
- **Image-changing tasks:** drawn references, masks and crop queries are used only in single-turn samples.
- **Multi-page samples:** extra turns are multi-page tasks on the same pages.
- **No leakage:** two turns may not share a topic (`data/comic_sampling.py: task_topics`). Examples:
  - no count(X) next to detect(X);
  - no transcript next to OCR;
  - no links or identity next to page structure;
  - one identity task, one caption task and one ordering task per sample.
- **Exception:** the grounded chain shares its topic on purpose.
- **Budget:** turns stop at 90% of `seq_len` (catalog estimates), and nothing is truncated.
- **Loss:** each assistant turn (contiguous supervised run) is one example for the `example` / `sqrt`
  normalization (`supervised_runs` in `data/energon_dataloader.py`). A single-turn sample has
  one run, so its weights are unchanged.

## Hierarchical sampling (`data/comic_sampling.py`)

| level | choice |
|---|---|
| pages | 1/2/3/4 pages, as before |
| group | target share × fitted correction (× density) over the groups the page has |
| family | equal inside the group; caption_selection, reading_order, spatial_relations, essential_text ×0.5, character_identity ×0.6 |
| category | detection/counting: panels .15, characters .35, texts .25, tails .25 (identities .10) |
| recipe | whole-page vs partial window 70/30, then a recipe uniformly, then a question by context weight |
| variant | combined detection, ID pairs, graph, grounded count, paraphrase, answer format, as configured |

**Group shares** (main → late, where "late" is the last `progress_decay_ratio` (15%) of data progress):

| group | main | late |
|---|---|---|
| localization | 22% | 30% |
| relations | 18% | 22% |
| identity | 12% | 10% |
| counting | 10% | 12% |
| text | 12% | 10% |
| structure | 12% | 6% |
| captions | 14% | 10% |

The trainer appends the late phase to the versioned sampling-state file (the same file as
adaptive weights). Each sample's restore key records the version, so resume stays exact.

**Correction:** `utils/fit_comic_group_weights.py` measures which groups each page offers
(3,000 pages, 150 multi-page windows), then fits multipliers so the achieved shares equal the
targets. This is static, so there's no online drift correction and no state. Refit after
changing the shares or groups:

```
python utils/fit_comic_group_weights.py --root <dataset> --catalog <catalog.json> \
  --output assets/comic_group_weights.json --pages 3000 --density
```

## New answer variants (`data/comic_variants.py`)

- **`grounded_count`:** whole-page counts only, and only when the page-structure boxes match the stored
  count.
- **`graph_relations`:** full page, no boxes in the prompt. The answer has numbered node lists
  (IDs from 1; texts in reading order, characters by panel reading order) plus ID links
  (`speaker_links`, `tail_links`) or `groups`. Boxes are stored as `"bbox"`, so the structured
  format renames them (box / bbox_2d / bounding_box).

## Metrics

New W&B metrics:
- `data/turns_per_sample`, `data/vision_token_share`;
- `data/percent/group/*` (shares of turns);
- `data/total/chain_samples`;
- `data/localization_per_sample/<density bucket>`.

`data/percent/family/*` is now a share of turns rather than of samples. For single-turn data
the two are identical.

## Measured on real pages (CPU preview, 150 samples)

| | tokens / sample | supervised / sample | turns / sample |
|---|---:|---:|---:|
| e01 settings | 1,319 | 552 | 1.00 |
| e02 settings | 1,613 | 610 | 2.95 |

So e02 asks about 2.4× more questions per GPU-hour. Expected time: about 1.2× run 2 for the same passes.

## Not implemented (from the proposal), and why

- **Remaining-loss reweighting inside groups:** teacher-forced validation loss misled us in run 2
  (better loss, worse benchmark generation), so it's not a good signal to drive sampling.
- **Loss truncation:** labels are MAGI-v3 predictions, so the highest-loss examples are often the hardest
  correct ones (small tails, crowded pages), which are exactly where we trail MAGI. Possible later
  as a separate ablation.
- **Coordinate tokens:** they need tokenizer and embedding changes, checkpoint conversion, an
  evaluation decoder and a new manifest. That's too risky to add in the same week; it's a separate
  A/B after e02.
- **Online achieved-share correction:** replaced by the static fit above (simpler, and exact on resume).
- **Drawn references:** off in e02 (`comic_drawn_references = false`) to reduce the number of task types.
  The benchmark's drawn identity/retrieval tasks become untrained generalization checks. With the
  switch on, they would be used in single-turn samples only.

## Tests

`models/tests/test_comic_data_v2.py` (14 tests) covers:
- per-turn loss weights;
- leakage rules;
- categories;
- variants;
- phase versions;
- the contract;
- hierarchical families;
- multi-turn encoding;
- exact energon resume with multi-turn + hierarchical + late phase.

Full suite: 245 passed; the 16 failures are the same as the baseline (`baseline_test_failures_dc76770.txt`).

## Coordinate formats (`comic_coordinate_format`)

| value | box in the answer | tokens for 2 boxes | needs |
|---|---|---:|---|
| `""` (default) | `[123.5, 4.5, 789.5, 999.5]` as stored | 52 | — |
| `"integer"` | `[124, 5, 790, 1000]` | 37 | new manifest |
| `"tokens"` | `[<c124>, <c5>, <c790>, <c1000>]` | 24 | `-coord` model + new manifest |

- **Scope:** only answer box coordinates change. Prompt reference boxes keep digits, since benchmarks give
  digits. IDs, counts and page numbers never change: boxes are found by an explicit whitelist
  (`BOX_ANSWER_FAMILIES`, `bbox`/`box`/`boxes` fields, `detection_multi`), never by "a list of 4
  numbers".
- **Rounding:** x + 0.5 toward the nearer integer, clipped to 0..1000.
- **Tokens:** `utils/add_coordinate_tokens.py` makes a copy of the base model:
  - `<c0>`..`<c1000>` are added as regular tokens (ids 248077–249077);
  - the tied embedding grows 248,320 → 249,088 rows; the original rows are bit-identical;
  - each `<cN>` starts as the mean of the digit-token embeddings of "N" plus 2% noise.

  Training, checkpoints and export read the vocabulary from `config.json`, so they need no change:
  `model_dir` just points at the copy. Evaluation decodes `<cN>` to N before scoring
  (`Evaluation/eval_core/scoring.py: decode_coordinates`), which is a no-op for other models.
- **Validation:** the encoding policy records the coordinate format only when it's set, so existing
  manifests stay valid with the default.
- **Measured (150 real samples):** supervised tokens per sample are 610 (stored) → 533 (integer) → 462
  (tokens).

## Base settings from 2026-10-27 (code defaults)

The project decided that these apply to every new run, so they're code defaults:

| setting | default | runs before (pin to reproduce) |
|---|---|---|
| `comic_coordinate_format` | `"integer"` | `""` |
| `comic_sparse_page_panels` | `2` | `0` |
| `comic_sparse_caption_boost` | `2.0` | (unused) |

- **Sparse pages:** a page with ≤ 2 MAGI-v3 panels (covers, title and splash pages; ~23% of pages) gets no
  detection task, and its caption tasks (page and panel descriptions, caption selection/localization)
  get ×2 weight. On real pages: sparse pages 0% detection / 31% captions, normal pages 24% / 14%.
  Grounded chains (which start with detection) skip sparse pages.
- **Reproducing older runs:** e01's frozen config pins `comic_coordinate_format = ""` and
  `comic_sparse_page_panels = 0`. The resume contract treats those old values as absent, so
  checkpoints from before still resume when pinned.
