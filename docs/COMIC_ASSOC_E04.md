# e04: associations as an inline graph

Plan: `Code_trainVLM/sft/d_assoc.md`. Config: `configs/mn5/experiments/e04_assoc.toml` (= e02 + the
switches below). Code: `data/comic_assoc.py`. All switches default to off; with e02's config the data is
byte-identical to before (checked on 200 real windows: inputs, labels and loss weights).

## Data

A graph draw is a speaker_links / tail_links / character_identity draw turned into a page graph
(`comic_graph_relations_probability`, 0.3 as in e02). `comic_graph_layouts` picks its layout:

| layout | share | families | answer |
|---|---:|---|---|
| inline | 60% | graph_inline_full (40% of inline), else graph_inline_speaker / _tail / _identity (the drawn kind) | characters (+identity), tails, texts (+speaker, +tail); every link points to an ID already written |
| edges | 20% | graph_speaker / graph_tail / graph_groups (e02) | node lists, then ID pairs |
| box pairs | 20% | e2e_speaker_pairs / e2e_tail_pairs / e2e_character_groups | box pairs (varied key names) or groups of boxes, as the end-to-end benchmark asks |

- **Order:** characters and texts in reading order (page reading order, else panel then position);
  tails in the order of the texts they belong to, unattached tails last. IDs are 1-based per list.
- **Identity:** cluster numbers by first appearance.
- **Labels:**
  - `null` means the label has no link;
  - pages with a text linked to two speakers are skipped (1 in 400 pages);
  - a tail may serve several texts (102 of 400 pages);
  - only 58% of texts have a speaker label.
- **Eligibility:**
  - speaker variants need ≥ 1 speaker link, tail variants ≥ 1 tail link;
  - identity variants need complete clusters and ≥ 2 characters;
  - the full graph needs all three, else the drawn kind is used.
- **Key names vary:**
  - lists: `characters/people/figures`, `tails/bubble_tails`, `texts/text_regions/text_boxes`;
  - links: `speaker/speaker_id/said_by/character`, `tail/tail_id/tail_ref`, `identity/cluster/person`.

  The instruction names every key and the list a reference points to. Each inline and box-pair family
  has 8 instruction openings plus varied key descriptions; the format system adds normal / list /
  dictionary / renamed-box layouts on top.
- **Sparse pages** (≤ 2 panels): no graph, like detection. **Length:** a graph longer than the enabled
  context buckets is skipped, never truncated.
- **Multi-turn:** a graph turn never shares a sample with detection, counting, links, identity or
  page_structure turns. With `comic_graph_chain_probability` (0.1) a sample starting with an inline graph
  gets the same links as box pairs in turn 2.
- **Measured** on 1,500 real training windows: layouts 61 / 19 / 20%; full graph 33% of inline draws
  (falls back when a page lacks tails or identities); graph draws are ~1.5% of turns, as in e02.

## Link-token weight

- `comic_link_token_weight = 4`: the digits of inline link values and of edge-list IDs. `null` keeps 1
  (missing labels are not always "no link").
- `comic_pair_token_weight = 2`: every ID in speaker_pairs / tail_pairs / identity_pairs answers.
- **How:** the renderer marks character spans; `PackedBatchEncoder.link_multiplier` maps them to tokens
  with the tokenizer's offsets and multiplies both per-token weight vectors (example and sqrt). The
  normalizer is unchanged, so answers with more links weigh somewhat more in total.
- **Checked:** the marked tokens are exactly the link digits (real tokenizer test), and all 214 real
  samples with links got their tokens marked.

## Logs

- Training: `data/total/link_tokens/<family>` (counted per turn).
- Validation (v4 manifest): `val/link/<family>/loss` (loss on link tokens only, from the same logits as
  the family loss, so every rank runs the same head calls) and
  `val/link_loss_share/<family>` (their share of the family's validation loss).

## Validation manifest v4

`utils/build_assoc_validation.py` copies the v3 manifest (same 29 families and examples, comparable with
e02) and adds `--per-family` frozen examples of 13 association families from the same validation pages.
The encoding policy and FORMAT_VERSION are unchanged, so v3 stays valid for e02 and e03.

## Evaluation (Evaluation repo)

PopManga gets `*_inline_e2e` tasks (speaker, tail, groups): the prompt asks for the inline graph with fixed
key names. The answer is converted to box pairs / groups (`eval_core/scoring.py: inline_to_e2e`; a
reference to a missing ID is a false positive) and scored like the official `*_e2e` tasks. Tables show
them as "(inline graph)" rows. MAGI-v3 is compared on the official tasks only.

## e05 (`e05_assoc_groups.toml`): e04 plus fixes for its two weak spots

e04 at step 1700 (REPORT_NOTES §27) had two weak spots:
- end-to-end clustering: 36% of answers are detection-style `{"bbox"}` lists;
- speaker links with boxes given: valid but wrong pairs, a sqrt-loss effect.

e05 changes only:
- `comic_graph_relations_probability_by_family = { character_identity = 0.5 }` (e04 0.3) and
  `comic_graph_layouts_by_family = { character_identity = { inline = 0.4, edges = 0.1, box_pairs = 0.5 } }`.
  Speaker and tail keep the global values. These are new optional fields, empty by default; with e04's
  config the samples are byte-identical to before (200/200 real windows).
- `comic_pair_token_weight = 4` (e04 2) and `comic_relation_pairs_probability = 0.5` (e04 0.3).

Measured on 1,500 real windows (e04 → e05):
- group-of-boxes answers 2 → 9;
- speaker / tail / identity ID pairs 102 / 63 / 21 → 146 / 103 / 31;
- other association answers unchanged.
