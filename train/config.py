from dataclasses import dataclass, field

@dataclass
class Model:
    model_name: str = "NULL"
    """
    Run label only. The model is chosen by `model_type` in the `model_config` JSON:
    "qwen3_5" (`models/qwen3_5`) or "qwen3_vl" (`models/qwen3_vl`).
    """

    # freeze model parts, see `utils.set_trainable_parts`
    train_llm: bool = True
    train_mlp: bool = True
    train_vit: bool = False

    # the architecture and module types
    model_config: str = "NULL"
    """
    HF-format `config.json` that defines the architecture (sizes, layer schedule,
    vision tower), e.g. `configs/models/qwen3_5_9b.json`. `training.model_dir`
    then only provides weights (unless `random_init`) and the processor, and its
    own `config.json` is ignored.
    """
    use_model_dir_config: bool = False
    """
    Take the architecture from `training.model_dir`/config.json instead. Mutually
    exclusive with `model_config`.
    """
    attn_backend: str = "varlen"
    """
    Kernel of the decoder's full-attention layers. "varlen" -- flash `varlen_attn`.
    """
    decoder_mask: str = "causal_doc"
    """
    Decoder attention mask. "causal_doc" -- causal inside each packed document,
    nothing across documents (full attention and GatedDeltaNet alike).
    """
    attention_kind: str = ""
    """
    Replaces the decoder's whole attention schedule. Only for `model_type`
    "qwen3_5_text" (`models/qwen3_5_text`); an error on any other model.

    "" or "hybrid" keeps the snapshot's own schedule -- for stock Qwen3.5 that is
    every `full_attention_interval`-th layer softmax, the rest GatedDeltaNet.
    "full_attention" (alias "softmax") makes every layer softmax attention;
    "linear_attention" (alias "gdn") makes every layer GatedDeltaNet.

    An override does not match the checkpoint -- a layer that trained as
    GatedDeltaNet has no softmax weights to load -- so it needs `random_init`.
    """

@dataclass
class Wandb:
    run_name: str = "default"
    project_name: str = "test_151_qwen_vl"
    entity_name: str = "bsc_runs"

    # per-rank Top-K performance logging
    log_topk: bool = True
    top_k: int = 4
    topk_interval: int = 50
    """Steps between per-rank performance gathers. `_gather_perf` is an
    `all_gather` over WORLD, so at 512 ranks doing it every step puts a
    world-scale collective on the critical path of every step -- measured as a
    tail that grew 0.665 -> 0.706 s across the 4/8/16-node sweep while
    everything else was held constant. The cross-rank spread does not change
    step to step, so sampling it is not a loss of information. Values <= 1 mean
    every step."""

@dataclass
class Training:

    # ALWAYS CHANGE
    model_dir: str = "NULL"
    """
    This defines the model to be used. We perform `.from_pretrained`
    from this directory. The `AutoProcessor` is also defined with this.
    """

    chat_template: str = "NULL"
    """
    Path to a jinja chat template that overrides the one in `model_dir`.

    Qwen ships an *inference* template: it keeps `<think>` spans only for turns
    after the last user query and strips them everywhere else, which is right for
    generation and wrong for SFT on reasoning data. On plotqa_cot it cuts the
    median sample from 4677 to 1686 tokens and on clevr_1 from 12770 to 1528 --
    training on roughly a quarter of the reasoning it was given (`PERFORMANCE.md`
    §17.6). Point this at `assets/chat_template_sft.jinja` for any CoT dataset.

    "NULL" keeps whatever `model_dir` ships, and the trainer warns at startup if
    that template is the reasoning-dropping one.
    """

    # where to checkpoint
    output_dir: str = "checkpoints"

    # whether to resume from previous checkpoints or not
    resume_checkpoint: bool = False

    # directory to load the resume checkpoint from. "NULL" (default) -> load from
    # output_dir. set this to resume a run whose checkpoints live elsewhere while
    # writing new checkpoints into output_dir.
    load_dir: str = "NULL"

    # which checkpoint step to resume from when resume_checkpoint is set.
    # 0 (default) -> resume from the latest checkpoint in the load dir.
    start_step: int = 0

    # "will checkpoint each `save_steps`"
    save_steps: int = 1000
    # Additional one-off checkpoint steps (e.g. [100, 250]); never pruned by retention.
    extra_save_steps: list[int] = field(default_factory=list)
    # 0 keeps all checkpoints. Managed completed checkpoints only are pruned.
    checkpoint_keep_last: int = 0
    save_best_checkpoint: bool = False
    best_checkpoint_metric: str = "val/macro_family_loss" # lower is better
    # Drain one finite pass on every rank; total_steps is not a stopping limit.
    until_data_exhausted: bool = False

    lr_llm: float = 2e-6
    lr_mlp: float = 1e-5
    lr_vit: float = 1e-6

    # init of the projecter and deepstack layers
    random_init: bool = False

    # --- VLM creation: assemble a new VLM from a text decoder + a fresh ViT ------
    # load the decoder from a text-only snapshot, e.g. Qwen3-1.7B into Qwen3-VL-2B
    load_text_model: bool = False
    text_model_dir: str = "NULL"

    # load the vision tower from a pretrained SigLIP2 snapshot
    load_vision_model: bool = False
    vision_model_dir: str = "NULL"

    # gradient accumulation
    tpi_multiplier: float = 1.0

    # more training args
    eps: float =  1e-8
    deterministic: bool = True
    """
    `torch.use_deterministic_algorithms(True)` plus cuDNN/cuBLAS determinism. It is
    not free: profiled on Qwen3.5-2B (models/qwen3_5, 1 GPU, 8192 x 2) it selects
    the deterministic flash-attention backward (122 vs 33 ms/step), fills every
    `torch.empty` (5,867 fill kernels, 101 ms/step) and sorts inside `index_put` --
    ~210 ms of a 1.65 s step. torchtitan leaves it off by default.
    """
    adam_betas: tuple[float, float] = (0.9, 0.999)
    """
    AdamW (beta1, beta2). torchtitan's `default_adamw` uses (0.9, 0.95). `eps` and
    this are passed to "foreach_sr" and the torch.optim implementations; torchao's
    ignore them.
    """
    weight_decay: float = 0.01

    max_grad_norm: float = 1.0

    # SCHEDULER -----
    # "wsd" or "cosine"
    scheduler_type: str = "wsd"

    # the run will end
    # it defines the lenght of the scheduler
    total_steps: int = 1_000
    warmup_steps: int = 50

    # length of the final decay ("cooldown") phase, only for WSD.
    # give it either as a raw number of steps (wsd_decay_steps > 0 wins) or as a
    # fraction of total_steps (wsd_decay_ratio). exactly one is used per run.
    wsd_decay_steps: int = 0
    wsd_decay_ratio: float = 0.1
    """
    Use `0.0` to disable the decay.
    """

    # percentage of minumum lr to decay, for COSINE and progress-based WSD decay
    min_lr_ratio: float = 0.1

    data_passes: float = 0.0
    """
    >0: train until the pages consumed on all ranks reach data_passes x the training
    split (Energon shard counts), with repeat=true so ranks never run dry. Avoids the
    until_data_exhausted tail where ranks drop out one by one (job 47903474: last 19%
    of steps carried 7.7% of samples and validation loss rose 0.386 -> 0.495).
    Each pass draws new task variants for the same pages. total_steps is ignored.
    """

    progress_decay_ratio: float = 0.0
    """
    WSD decay driven by DATA progress for one finite comic pass of unknown step
    count: LR holds after warmup until consumed pages reach (1 - ratio) of the
    training split's pages (Energon shard counts), then follows a cosine to
    min_lr_ratio at the end of the data. 0 disables it. Needs until_data_exhausted
    and comic data; step-based wsd_decay_* must stay 0.
    """
    # ---------------

    data_parallel: str = "ddp" # fsdp, ddp
    tp_size: int = 1 # 1 means disabled

    dp_shard_size: int = 0
    """
    FSDP only. How many ranks share one copy of the parameters. 0 shards over
    every rank (plain FSDP). Any other value gives HSDP: the world splits into
    `world_size / (tp_size * dp_shard_size)` replicas, FSDP inside a replica and
    a gradient all-reduce between them. `tp_size * dp_shard_size = 4` keeps both
    collectives on NVLink and leaves the inter-node traffic to the all-reduce.
    """

    reshard_after_forward: str = "never"
    """
    FSDP only. "never" keeps the all-gathered parameters resident for the whole
    step -- fastest, but each rank pays the full model size no matter how large
    `dp` is. "always" frees them after the forward and re-gathers in the
    backward: one extra all-gather per block, and the parameter memory drops by
    roughly `1 - 1/dp`.

    At 9B on 16 nodes "never" OOM'd on the third step with 75.23 GiB allocated.
    Use "always" whenever the model is large relative to the GPU.
    """

    selective_ac_freq: int = 0
    """
    Layer-selective activation checkpointing: recompute every Nth block in the
    backward instead of keeping its activations. 0 (default) disables it, 1
    checkpoints every block, 2 is torchtitan's default.

    This is the only lever here that reduces *activation* memory, which is what
    scales with tokens and with the number of images in a packed row -- the
    others (`reshard_after_forward`, `dp_shard_size`) only touch parameter and
    optimizer state. A 9B run that sits near capacity and then dies on a heavy
    batch is the case this fixes; peak memory tracking `nsamples` is the tell.

    It costs forward recompute, so every throughput number in BENCHMARKS.md was
    measured with this off. Turning it on is a different operating point, not a
    free win -- state it when comparing.
    """

    selective_ac_op: bool = False
    """
    Per-op selective checkpointing instead of whole-block. Needs
    `selective_ac_freq > 0` to switch AC on at all, but then ignores its value:
    op-level SAC applies to every block, as it does upstream.

    Whole-block AC reruns everything in the block. Op-level keeps the expensive
    results -- attention (`varlen_attn`, `flex_attention`), the `attn_gym` GDN
    kernels, the reduce-scatter -- and recomputes the cheap pointwise ops, plus
    every second matmul. Strictly less recompute than `selective_ac_freq=1`, so
    expect a smaller memory saving for a much smaller throughput cost.
    """

    sequence_parallel: bool = True
    """
    With `tp_size > 1`: shard the residual stream over TP
    between blocks (torchtitan's default). Without it torchtitan b21f7d43e
    double-counted `attention_norm` gradients; fixed in `models/qwen3_5/sharding.py`.
    """

    loss_normalization: str = "token"
    """
    "token": every supervised token weighs the same, so long answers (page
    structure, captions) dominate the gradient. "example": every example weighs
    the same (token weight 1/its answer length; normaliser = global example count),
    so task probabilities set how much each task is trained. "sqrt": token weight
    1/sqrt(answer length), normaliser = global sum of sqrt(answer length); an example
    contributes sqrt(n), between the two. The 3-pass run with "example" lost box
    recall/tightness on PopManga, so the next comic run uses "sqrt".
    """

    loss_chunks: int = 8
    """
    Split the micro-batch into this many chunks for
    lm_head + cross-entropy (torchtitan's ChunkedLossWrapper), so full [T, V]
    logits never exist. `seq_len` must be divisible by it; 1 disables chunking.
    Measured on Qwen3.5-2B at 8192, one GPU: peak 50.6 -> 29.9 GiB (text row),
    63.5 -> 42.7 GiB (16k-patch image row).
    """

    adamw_impl: str = "torchao"
    """
    Which AdamW implementation to use: "foreach_sr", "torchao", "foreach",
    "fused", "forloop", "fp8", "8bit" or "4bit". `train/utils.py:ADAMW_IMPLS`
    is the authority.

    "foreach_sr" (`train/adamw_sr.py`) is ours and is what production runs: the
    same update as torchao's `_AdamW` including stochastic rounding, but batched
    through `_foreach_*` instead of a per-parameter compiled step. Measured
    1.790 -> 1.267 s per step single-node on the 9B, +41% throughput.

    "torchao" is torchao's unquantized `_AdamW`. It also honours
    `adamw_stochastic_round`, which is what makes `master_dtype = "bfloat16"`
    safe. Its step is a per-parameter
    `torch.compile(single_param_adam)` rather than a `_foreach_*` batch, so it
    trades a few hundred kernel launches per step for halving the optimizer
    state. Switch to "foreach" (and accept round-to-nearest) if that shows up.

    `fused` is **not compatible with `tp_size > 1`**: TP leaves some parameters
    as DTensors and some as plain tensors, and the fused kernel does not support them

    "fp8" is torchao's `AdamWFp8`,  quantizes only the two AdamW moments,

    "8bit" and "4bit" are torchao's `AdamW8bit` / `AdamW4bit`
    """

    adamw_stochastic_round: bool = True
    """
    Round the parameter update stochastically instead of to nearest. Only has
    an effect on bf16 parameters (`master_dtype = "bfloat16"`) and only with
    the torchao implementations; with any other `adamw_impl` it is ignored with
    a warning.
    """

    master_dtype: str = "bfloat16"
    """
    Dtype of the master weights the optimizer updates: "float32" or "bfloat16".
    Storage only, and parameters only: compute is bf16 (FSDP `param_dtype`).

    "bfloat16" is the default and needs `adamw_stochastic_round` to stay true,
    which needs a torchao `adamw_impl`. It takes the optimizer's per-parameter
    footprint from 16 bytes (4 param + 4 grad + 8 moments) to 8, i.e. 35.1 -> 17.5
    GiB per GPU for 9B at tp=4, dp=1. FSDP keeps this: `MixedPrecisionPolicy`
    reduces gradients in fp32 but casts the sharded gradient back to the parameter
    dtype (`_fsdp_collectives.py`, `_to_dtype_if_needed(reduce_output, orig_dtype)`),
    so the fp32 buffer is transient, per bucket.
    """

    # torch dynamo compiler
    compile: bool = True
    """
    Always on by default, unless you have an error.
    """

    async_tp: bool = False
    """
    Inductor's `_micro_pipeline_tp`: split `all_gather -> mm` and
    `mm -> reduce_scatter` into chunks so the collective overlaps the matmul.

    Needs `compile` and `tp_size > 1`, and is only worth anything with
    `sequence_parallel` on -- without SP the same layers emit an all-reduce, which
    the pass cannot decompose (`train/parallel/compile.py`). Off by default: it
    rewrites the collectives, so re-run the TP parity tests after enabling it.
    """

    precompile: bool = False
    """
    Before step 1, run forward+backward over a fixed list of synthetic batches and
    throw the gradients away (`train/precompile.py`).

    A step stalls whenever ANY rank recompiles, because every other rank blocks at
    the next collective. Each rank only compiles ~9 graphs, but it reaches them on
    its own data shard's schedule, so at 32 nodes the union is still not settled at
    step 400 and 42.7% of wall clock goes to stalls. Running identical batches on
    every rank first makes them compile together. Costs roughly the ~73s a rank
    already spends compiling, moved to before the loop.
    """

    dynamo_recompile_limit: int = 0
    """
    `torch._dynamo.config.recompile_limit`, per code object. 0 leaves torch's
    default of 8. Raise it only as a safety net: a run that needs a high limit
    is usually specialising on something that should have been marked dynamic,
    and `TORCH_TRACE` + `tlparse` will say what.
    """

    grad_reduce_dtype: str = "float32"
    """
    `MixedPrecisionPolicy.reduce_dtype` -- the dtype FSDP reduce-scatters
    gradients in. "float32" halves the rounding error of the dp reduction at twice
    the wire bytes; "bfloat16" halves the bytes. The *stored* sharded gradient is
    cast back to the parameter dtype either way, so this costs no standing memory.
    Only applies with `data_parallel = 'fsdp'`.
    """

    clear_cache_vram: int = 100
    """
    Each optimizer steps to call `torch.cuda.empty_cache()` to clear GPU VRAM.
    Degrates performance. Set to 0 to disable.
    """

@dataclass
class Data:
    def __post_init__(self):
        # TOML table keys are strings; normalize before tyro inspects defaults.
        self.comic_context_weights = {
            int(cap): float(weight) for cap, weight in self.comic_context_weights.items()
        }
        self.comic_turns_weights = {
            int(turns): float(weight) for turns, weight in self.comic_turns_weights.items()
        }

    # must be an energon dataset. currently only CrudeWebdatasets are expected
    data_path: str = "NULL"
    num_workers: int = 2
    seed: int = 42

    # ComicMaestro adapter. Empty catalog keeps the existing dataset behavior.
    comic_catalog: str = ""
    comic_root: str = ""
    comic_single_page_probability: float = 0.70
    comic_double_page_probability: float = 0.15
    comic_triple_page_probability: float = 0.15
    comic_quadruple_page_probability: float = 0.0
    comic_family_weights: dict[str, float] = field(default_factory=dict)
    comic_context_weights: dict[int, float] = field(default_factory=dict)
    comic_answer_format: str = "mixed"
    comic_format_weights: dict[str, float] = field(
        default_factory=lambda: {"normal": 1., "list": 1., "dictionary": 1., "structured": 1.})
    # Identity balancing (data/comic_tasks.py): character_identity is ~95% yes/no
    # pairs, ~85% "different". Pick a pair with pair_share (else grouping) and a
    # "same" pair with positive_share, when the page has one.
    comic_identity_balance: bool = True
    comic_identity_pair_share: float = 0.5
    comic_identity_positive_share: float = 0.5
    # Load-time variants (data/comic_variants.py), single-page only. Crop query:
    # identity_retrieval with the reference character given as a cropped second
    # image. Extra marked: draw coordinate references as colored outlines; with
    # the prepared ~10% marked tasks, 0.22 gives ~30% drawn references.
    comic_identity_crop_probability: float = 0.33
    comic_extra_marked_probability: float = 0.22
    # Share of single-page detection draws merged into one prompt with 2-4
    # whole-page categories (panels/characters/texts/tails) and a keyed answer.
    comic_multi_detection_probability: float = 0.3
    # Load-time question paraphrases (data/comic_paraphrase.py): with this probability
    # a catalog question is replaced by one of 4 meaning-preserving alternatives from
    # comic_paraphrases (relative to the repo). "" or 0 disables.
    comic_paraphrases: str = "assets/comic_question_paraphrases.json"
    comic_paraphrase_probability: float = 0.5
    # Share of single-page character_identity / speaker_links / tail_links draws asked
    # as relations between numbered regions with an ID-pair answer (data/comic_variants.py).
    comic_relation_pairs_probability: float = 0.3
    # ---- Data v2 (docs/COMIC_DATA_V2.md). Every default reproduces the baseline. ----
    # False: no drawn-reference task at all (catalog "marked" recipes and extra marking).
    # True keeps them, in single-turn samples only (a drawing changes the shared image).
    comic_drawn_references: bool = True
    # Questions per image view: {turns: weight}. Extra turns are drawn from the same
    # pages, without leakage between turns (data/comic_turns.py). {1: 1.0} = one task.
    comic_turns_weights: dict[int, float] = field(default_factory=lambda: {1: 1.0})
    # Share of multi-turn samples asked as a grounded chain: detect(X) -> count(X) -> links.
    comic_chain_probability: float = 0.0
    # Skill group -> family -> category -> recipe sampling (data/comic_sampling.py)
    # instead of flat family weights; the group mix moves to the late phase in the last
    # 15% of data progress. comic_group_weights_file: availability correction fitted
    # offline by utils/fit_comic_group_weights.py ("" = no correction).
    comic_hierarchical_sampling: bool = False
    comic_group_weights_file: str = ""
    # Hierarchical only: crowded pages get more localization/relation/counting draws.
    comic_density_multiplier: bool = False
    # Share of counting draws answered as {"boxes": [...], "count": n} (counting_grounded).
    comic_count_with_boxes_probability: float = 0.0
    # Share of single-page speaker/tail/identity draws answered as a page graph:
    # numbered node lists plus ID links, no boxes in the prompt (graph_* families).
    comic_graph_relations_probability: float = 0.0
    # e04 associations (data/comic_assoc.py, Code_trainVLM/sft/d_assoc.md). Layout of a graph
    # draw, {inline, edges, box_pairs: weight}; empty = edge list only (e02 behavior).
    comic_graph_layouts: dict[str, float] = field(default_factory=dict)
    # e05: per relation family (speaker_links, tail_links, character_identity) overrides of
    # comic_graph_relations_probability and comic_graph_layouts; empty = global values.
    comic_graph_relations_probability_by_family: dict[str, float] = field(default_factory=dict)
    comic_graph_layouts_by_family: dict[str, dict[str, float]] = field(default_factory=dict)
    # Inline draws: share answered as the full graph (characters, tails, texts, all links).
    comic_graph_inline_full_share: float = 0.4
    # Multi-turn samples starting with an inline graph: share whose second turn writes the
    # same links as box pairs (the benchmark layout).
    comic_graph_chain_probability: float = 0.0
    # Loss weight of link-value tokens (inline speaker/tail/identity numbers, edge-list IDs;
    # not null) and of the ID values in speaker/tail/identity_pairs answers. Multiplies the
    # per-token weights; the normalizer is unchanged. 1 = off.
    comic_link_token_weight: float = 1.0
    comic_pair_token_weight: float = 1.0
    # Box coordinates in answers: "" as stored (e.g. 123.5), "integer" rounded (a box is
    # ~30% fewer tokens), "tokens" one added token <cN> per coordinate; "tokens" needs a
    # model prepared by utils/add_coordinate_tokens.py. Prompts keep digits.
    comic_coordinate_format: str = "integer"  # base from 2026-10-27; "" = as stored (runs before)
    # Pages with at most this many panels (covers, title and splash pages): no detection
    # task; caption tasks (page and panel descriptions) get comic_sparse_caption_boost x
    # weight. 0 disables (runs before 2026-10-27).
    comic_sparse_page_panels: int = 2
    comic_sparse_caption_boost: float = 2.0
    # Adaptive family weights from validation (data/comic_adaptive.py): after each
    # validation from comic_adaptive_start_step, families improving least get a
    # slightly higher sampling weight (<= +-max_step per update, within
    # [1/max_ratio, max_ratio] of the configured weight). Needs fixed-manifest validation.
    comic_adaptive_family_weights: bool = False
    comic_adaptive_start_step: int = 100
    comic_adaptive_rate: float = 0.5
    comic_adaptive_max_step: float = 0.1
    comic_adaptive_max_ratio: float = 1.5
    comic_adaptive_exclude: list[str] = field(default_factory=list)
    # Set by the trainer (output_dir/adaptive_family_weights.json); not configured.
    comic_adaptive_weights_file: str = ""
    comic_metrics_interval: int = 10
    comic_max_image_size: int = 1024
    comic_log_every: int = 100

    # Fixed, finite validation prefix per DP rank. No test data during training.
    val_every: int = 0
    # Denser validation early in training: every `val_early_every` steps up to and
    # including `val_early_until`, then every `val_every`. 0 disables it.
    val_early_every: int = 0
    val_early_until: int = 0
    val_batches: int = 8
    val_seed: int = 1234
    # Optional fixed global validation set; all entries run, independent of DP size.
    # val_batches only controls the legacy prefix mode when this path is empty.
    comic_val_manifest: str = ""

    shuffle_buffer_size: int = 100
    max_samples_per_sequence: int = 100
    packing_buffer_size: int = 100
    """Samples held for first-fit-decreasing packing into rows."""

    repeat: bool = False
    """
    passed to energon `get_train_dataset(repeat=...)`. when False the loader
    raises StopIteration once the dataset is exhausted (finite epoch); when True
    it loops the dataset forever (needed for step-based training that runs more
    steps than there are samples).
    """

    save_dataloader_state: bool = True
    """
    when true `energon` saves and loads the dataloader state like with the train state
    """

    restore_dataloader_state: bool = True
    """
    one-shot escape hatch for resume. when false, a resumed run skips restoring the
    energon dataloader state (the data stream starts from scratch) but still saves
    its own dataloader state on subsequent checkpoints. use it when the saved state
    is structurally incompatible with the new run, e.g. resuming a `repeat=false`
    checkpoint with `repeat=true` (which inserts a `RepeatDataset` node and makes
    the positional state-tree restore fail). only consulted when
    `save_dataloader_state` is true.
    """

    pretrain: bool = False
    """
    Decoder-only pretraining from scratch (`data.PretrainBatchEncoder`): raw text
    with no chat template, loss on every token, and documents longer than
    `seq_len` chunked rather than skipped. False is the SFT path: the chat
    template is applied and only assistant spans are supervised.
    """

    seq_len: int = 4096
    """
    Row length: the longest document kept (longer ones are skipped, or chunked
    when `pretrain`). Every row is packed and padded to exactly this many tokens.
    torchtitan's `seq_len`.
    """

    tokens_per_microbatch: int = 0
    """
    Tokens per micro-batch per DP rank, a multiple of `seq_len`: the micro-batch is
    `tokens_per_microbatch // seq_len` rows, joined into one varlen sequence.
    0 means one row (`seq_len`). torchtitan's `num_tokens_per_microbatch_per_dp_rank`;
    TORCHTITAN_BENCHMARK.md 9.1 is `seq_len = 16384`, `tokens_per_microbatch = 32768`.
    """

    @property
    def microbatch_tokens(self) -> int:
        tokens = self.tokens_per_microbatch or self.seq_len
        if tokens % self.seq_len:
            raise ValueError(f"tokens_per_microbatch {tokens} is not a multiple of seq_len {self.seq_len}")
        return tokens

@dataclass
class RL:
    """RL post-training (post_training/00_RL_GENERAL.md, RA_DAPO.md; rl/trainer.py).
    Unused by supervised training."""
    objective: str = "dapo"
    # Training reward: "shared" (rl/rewards.py, RA/RB) or "perception" (rl/perception.py, RC).
    # With "perception" the shared reward is still computed and logged on the same rollouts.
    reward: str = "shared"
    # Optional utils/rl_baseline.py output: logs rl/progress/<family> = shared reward on the
    # sft pool minus the baseline's mean reward (difficulty and learning progress per family).
    baseline_file: str = ""
    prompts: str = ""                 # directory from utils/build_rl_prompts.py
    steps: int = 300                  # RL optimizer steps (SFT guard steps come on top)
    prompts_per_rank: int = 4         # valid prompt groups per rank per step (after refills)
    group_size: int = 8
    temperature: float = 1.0
    top_p: float = 1.0
    max_new_tokens: int = 4096
    # Per-family caps (others: max_new_tokens), e.g. {"counting": 64}.
    family_max_new_tokens: dict[str, int] = field(default_factory=dict)
    generation_rows: int = 128        # sequences per generate call (split automatically on OOM)
    # Per-prompt length cap: min(cap, max(min_length_cap, length_cap_ratio x reference answer
    # tokens)); 0 disables. Runaway answers stop early instead of holding a whole batch.
    length_cap_ratio: float = 3.0
    min_length_cap: int = 64
    eps_low: float = 0.20
    eps_high: float = 0.28
    min_group_std: float = 0.02       # dynamic sampling threshold
    refill_rounds: int = 4            # extra rollout rounds to refill discarded groups
    mini_batches: int = 1             # optimizer updates per rollout batch (on-policy: 1)
    sft_every: int = 10               # one SFT step every N RL steps (forgetting guard; 0 = off)
    iou_schedule: bool = False        # detection IoU weights (0.6,0.3,0.1) -> (0.2,0.4,0.4)
    # Cold start (R0.4): families excluded at the start; re-measured every reenable_every steps.
    exclude_families: list[str] = field(default_factory=list)
    reenable_every: int = 100
    reenable_prompts: int = 256
    min_pass_rate: float = 0.02
    min_mean_reward: float = 0.05
    # Format pools: share of prompts in RL formats, raised once their validity is high enough.
    rl_format_share: float = 0.2
    rl_format_share_max: float = 0.4
    rl_format_validity: float = 0.5
    coordinate_format: str = "integer"
    seed: int = 1234
    loss_chunks: int = 128
    generation_chat_template: str = "assets/chat_template_comic_inference.jinja"


@dataclass
class Config:
    training: Training = field(default_factory=Training)
    model: Model = field(default_factory=Model)
    data: Data = field(default_factory=Data)
    wandb: Wandb = field(default_factory=Wandb)
    rl: RL = field(default_factory=RL)

    config: str = 'configs/local/qwen3_5_2b.toml'
