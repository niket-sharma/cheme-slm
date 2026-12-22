"""Typed, validated run configuration loaded from `configs/*.yaml`.

Rules (AGENTS.md §3): every tunable value lives in YAML. Dataclass fields without defaults are
required keys; unknown keys are an error so typos cannot silently fall back to a default.
"""

from __future__ import annotations

import dataclasses
import types
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml

PHASES = ("ab", "c")


class ConfigError(ValueError):
    """Raised for a missing, unknown or inconsistent configuration value."""


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    ffn_hidden: int
    max_seq_len: int
    qk_norm: bool
    tie_embeddings: bool
    rope_theta: float
    norm_eps: float
    init_std: float

    def validate(self) -> None:
        if self.d_model != self.n_heads * self.head_dim:
            raise ConfigError(
                f"d_model ({self.d_model}) must equal n_heads*head_dim "
                f"({self.n_heads}*{self.head_dim})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ConfigError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads")
        if self.head_dim % 2 != 0:
            raise ConfigError("head_dim must be even for RoPE")
        for name in ("vocab_size", "d_model", "n_layers", "ffn_hidden", "max_seq_len"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"{name} must be positive")
        if self.vocab_size > 65536:
            raise ConfigError("vocab_size must fit in uint16 shards (<= 65536)")

    def param_count(self) -> int:
        """Closed-form parameter count. F2-01 compares this with the instantiated model.

        Per block: q/k/v/o projections (no biases), a gated SwiGLU FFN (three matrices), two
        RMSNorm scales, and optional QK-norm scales of length head_dim shared across heads.
        Plus tied (or untied) embeddings and a final RMSNorm.
        """
        d, hd = self.d_model, self.head_dim
        attn = d * self.n_heads * hd + 2 * d * self.n_kv_heads * hd + self.n_heads * hd * d
        ffn = 3 * d * self.ffn_hidden
        norms = 2 * d
        qk = 2 * hd if self.qk_norm else 0
        per_block = attn + ffn + norms + qk
        emb = self.vocab_size * d * (1 if self.tie_embeddings else 2)
        return emb + self.n_layers * per_block + d


@dataclass(frozen=True)
class OptimConfig:
    betas: tuple[float, float]
    eps: float
    weight_decay: float
    grad_clip: float
    z_loss_coef: float

    def validate(self) -> None:
        if len(self.betas) != 2 or not all(0.0 <= b < 1.0 for b in self.betas):
            raise ConfigError("betas must be two values in [0, 1)")
        if self.weight_decay < 0 or self.grad_clip <= 0 or self.z_loss_coef < 0:
            raise ConfigError("weight_decay, z_loss_coef >= 0 and grad_clip > 0 required")


@dataclass(frozen=True)
class ScheduleConfig:
    """LR schedule in consumed valid target tokens: warmup -> stable -> 1-sqrt decay.

    `decay_start_tokens` is also where the data mixture switches to phase C.
    """

    peak_lr: float
    min_lr: float
    warmup_tokens: int
    decay_start_tokens: int
    total_tokens: int

    def validate(self) -> None:
        if not 0 < self.min_lr <= self.peak_lr:
            raise ConfigError("need 0 < min_lr <= peak_lr")
        if not 0 <= self.warmup_tokens <= self.decay_start_tokens <= self.total_tokens:
            raise ConfigError("need 0 <= warmup_tokens <= decay_start_tokens <= total_tokens")
        if self.total_tokens <= 0:
            raise ConfigError("total_tokens must be positive")


@dataclass(frozen=True)
class BatchConfig:
    seq_len: int
    tokens_per_update: int
    micro_batch_size: int | None  # None until F4-01 measures it
    loss_chunk_size: int | None = None  # positions per checkpointed CE chunk; None = plain CE

    def validate(self, model: ModelConfig) -> None:
        if self.seq_len > model.max_seq_len:
            raise ConfigError("seq_len exceeds model.max_seq_len")
        if self.tokens_per_update < self.seq_len:
            raise ConfigError("tokens_per_update must be at least one sequence")
        if self.micro_batch_size is not None and self.micro_batch_size <= 0:
            raise ConfigError("micro_batch_size must be positive when set")
        if self.loss_chunk_size is not None and self.loss_chunk_size <= 0:
            raise ConfigError("loss_chunk_size must be positive when set")


@dataclass(frozen=True)
class DataConfig:
    shards_dir: str
    tokenizer_dir: str
    mixture: dict[str, dict[str, float]]  # phase -> bucket -> valid-token weight
    row_cursors: int  # interleaved read cursors per bucket, so consecutive rows are far apart

    def validate(self) -> None:
        if self.row_cursors < 1:
            raise ConfigError("row_cursors must be >= 1")
        if set(self.mixture) != set(PHASES):
            raise ConfigError(f"mixture must define exactly the phases {PHASES}")
        buckets = None
        for phase, weights in self.mixture.items():
            if not weights:
                raise ConfigError(f"phase {phase!r} has no buckets")
            total = sum(weights.values())
            if abs(total - 1.0) > 1e-6:
                raise ConfigError(f"phase {phase!r} weights sum to {total}, not 1")
            if any(w < 0 for w in weights.values()):
                raise ConfigError(f"phase {phase!r} has a negative weight")
            if buckets is None:
                buckets = set(weights)
            elif set(weights) != buckets:
                raise ConfigError("all phases must list the same buckets (use 0 to disable)")


@dataclass(frozen=True)
class RunConfig:
    seed: int
    checkpoint_interval_minutes: float
    eval_interval_tokens: int
    log_interval_updates: int
    budget: str  # key under `runs:` in configs/budget.yaml, or "smoke"
    # Speed settings (F8-01 on Colab). Both default to the behaviour every earlier run used, so
    # older configs and checkpoints are unchanged. They affect training updates only; held-out
    # evaluation and the logit fingerprint always run eager at full FP32 precision.
    # "high": FP32 matmuls during training updates may use TF32 (the tied vocab projection in
    # the loss runs in FP32, which is slow on A100/H100 without it). "highest": no TF32.
    fp32_matmul_precision: str = "highest"
    compile: bool = False  # torch.compile each transformer block for training (CUDA only)

    def validate(self) -> None:
        if self.fp32_matmul_precision not in ("highest", "high"):
            raise ConfigError("run.fp32_matmul_precision must be 'highest' or 'high'")
        if self.checkpoint_interval_minutes <= 0 or self.eval_interval_tokens <= 0:
            raise ConfigError("checkpoint and eval intervals must be positive")
        if self.log_interval_updates <= 0:
            raise ConfigError("log_interval_updates must be positive")


@dataclass(frozen=True)
class OverfitConfig:
    """Settings for `train.cli --mode overfit`: one fixed batch must reach `target_ce`."""

    updates: int
    target_ce: float
    lr: float

    def validate(self) -> None:
        if self.updates <= 0 or self.target_ce <= 0 or self.lr <= 0:
            raise ConfigError("overfit.updates, target_ce and lr must be positive")


@dataclass(frozen=True)
class EvalConfig:
    """Held-out evaluation: per-bucket CE on the first rows of each validation bucket."""

    rows_per_bucket: int
    micro_batch_size: int
    loss_chunk_size: int | None = None  # chunked CE keeps eval logits out of VRAM; None = plain

    def validate(self) -> None:
        if self.rows_per_bucket <= 0 or self.micro_batch_size <= 0:
            raise ConfigError("eval.rows_per_bucket and eval.micro_batch_size must be positive")
        if self.loss_chunk_size is not None and self.loss_chunk_size <= 0:
            raise ConfigError("eval.loss_chunk_size must be positive when set")


@dataclass(frozen=True)
class SweepConfig:
    """`train.cli --mode sweep`: one short run per peak LR, ranked by held-out CE (F4-01)."""

    peak_lrs: tuple[float, ...]
    run_dir: str
    report: str

    def validate(self) -> None:
        if len(self.peak_lrs) < 2 or any(lr <= 0 for lr in self.peak_lrs):
            raise ConfigError("sweep.peak_lrs needs at least two positive values")


@dataclass(frozen=True)
class SftConfig:
    """`posttrain.sft` (F5-01): full fine-tune of a pretrained checkpoint on chat data."""

    base_checkpoint: str  # pretrained checkpoint; never modified
    data_dir: str  # build_sft output: train.jsonl, val.jsonl, manifest.json
    run_dir: str
    report: str
    dev_benchmark: str  # benchmark JSONL used for the base-vs-SFT comparison
    max_new_tokens: int  # generation limit per assistant turn in the comparison

    def validate(self) -> None:
        if self.max_new_tokens <= 0:
            raise ConfigError("sft.max_new_tokens must be positive")


@dataclass(frozen=True)
class Config:
    name: str
    model: ModelConfig
    optim: OptimConfig
    schedule: ScheduleConfig
    batch: BatchConfig
    data: DataConfig
    run: RunConfig
    overfit: OverfitConfig | None = None
    eval: EvalConfig | None = None
    sweep: SweepConfig | None = None
    sft: SftConfig | None = None

    def validate(self) -> None:
        self.model.validate()
        self.optim.validate()
        self.schedule.validate()
        self.batch.validate(self.model)
        self.data.validate()
        self.run.validate()
        if self.overfit is not None:
            self.overfit.validate()
        if self.eval is not None:
            self.eval.validate()
        if self.sweep is not None:
            self.sweep.validate()
            if self.eval is None:
                raise ConfigError("sweep needs an eval section to rank the runs")
        if self.sft is not None:
            self.sft.validate()


def _build(cls: type, raw: Any, path: str) -> Any:
    """Recursively build a dataclass from a mapping, rejecting unknown and missing keys."""
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping, got {type(raw).__name__}")
    hints = get_type_hints(cls)
    names = {f.name for f in fields(cls)}
    unknown = set(raw) - names
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        key = f"{path}.{f.name}"
        if f.name not in raw:
            if f.default is not dataclasses.MISSING:
                kwargs[f.name] = f.default
                continue
            raise ConfigError(f"{key}: missing required key")
        kwargs[f.name] = _coerce(hints[f.name], raw[f.name], key)
    return cls(**kwargs)


def _coerce(hint: Any, value: Any, path: str) -> Any:
    origin = get_origin(hint)
    if origin is types.UnionType:
        args = [a for a in get_args(hint) if a is not type(None)]
        if value is None:
            return None
        if len(args) == 1:
            return _coerce(args[0], value, path)
    if is_dataclass(hint):
        return _build(hint, value, path)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list")
        return tuple(_coerce(get_args(hint)[0], v, path) for v in value)
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected a mapping")
        _, vt = get_args(hint)
        return {str(k): _coerce(vt, v, f"{path}.{k}") for k, v in value.items()}
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: expected an integer, got {value!r}")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path}: expected a number, got {value!r}")
        return float(value)
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: expected a boolean, got {value!r}")
        return value
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected a string, got {value!r}")
        return value
    raise ConfigError(f"{path}: unsupported type {hint!r}")


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def load_config(path: str | Path) -> Config:
    """Load, build and validate a run config. Raises ConfigError on any problem."""
    cfg = _build(Config, load_yaml(path), "config")
    cfg.validate()
    return cfg


def load_model_config(path: str | Path) -> ModelConfig:
    """Load only the `model:` section (for count_params and model-only tools)."""
    raw = load_yaml(path)
    if "model" not in raw:
        raise ConfigError(f"{path}: no `model` section")
    model = _build(ModelConfig, raw["model"], "config.model")
    model.validate()
    return model


# --- Release bundle (F5-02) ----------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationDefaults:
    """Generation settings shipped in a bundle; temperature 0 means greedy decoding."""

    max_new_tokens: int
    temperature: float
    top_k: int | None
    top_p: float | None
    no_repeat_ngram_size: int | None  # never repeat an n-gram of generated tokens; None: off

    def validate(self) -> None:
        if self.no_repeat_ngram_size is not None and self.no_repeat_ngram_size < 0:
            raise ConfigError("generation.no_repeat_ngram_size must be >= 0 when set")
        if self.max_new_tokens <= 0 or self.temperature < 0:
            raise ConfigError("generation: max_new_tokens > 0 and temperature >= 0 required")
        if self.top_k is not None and self.top_k <= 0:
            raise ConfigError("generation.top_k must be positive when set")
        if self.top_p is not None and not 0.0 < self.top_p <= 1.0:
            raise ConfigError("generation.top_p must be in (0, 1] when set")


@dataclass(frozen=True)
class ReferenceCheck:
    """Fixed-input logits stored in a bundle; a fresh process must reproduce them."""

    prompt: str
    atol: float  # max |logit difference| allowed on CPU float32

    def validate(self) -> None:
        if not self.prompt or self.atol <= 0:
            raise ConfigError("reference: non-empty prompt and atol > 0 required")


@dataclass(frozen=True)
class ReleaseConfig:
    """`inference.bundle --config ...`: export a checkpoint as a self-contained bundle."""

    name: str
    checkpoint: str
    tokenizer_dir: str
    out_dir: str
    generation: GenerationDefaults
    reference: ReferenceCheck

    def validate(self) -> None:
        self.generation.validate()
        self.reference.validate()


def load_release_config(path: str | Path) -> ReleaseConfig:
    cfg = _build(ReleaseConfig, load_yaml(path), "release")
    cfg.validate()
    return cfg


# --- Application (F6-01) -------------------------------------------------------------------------

RETRIEVAL_SOURCE_KINDS = ("jsonl_zst", "markdown_dir")


@dataclass(frozen=True)
class RetrievalSource:
    """One permitted reference source for the retrieval index (independent of training data)."""

    id: str
    kind: str  # jsonl_zst: {"id","text","meta":{"title"}} rows; markdown_dir: *.md files
    path: str
    license: str

    def validate(self) -> None:
        if self.kind not in RETRIEVAL_SOURCE_KINDS:
            raise ConfigError(
                f"retrieval source {self.id!r}: kind must be {RETRIEVAL_SOURCE_KINDS}"
            )
        if not self.license:
            raise ConfigError(f"retrieval source {self.id!r}: license required")


@dataclass(frozen=True)
class RetrievalConfig:
    index_dir: str
    sources: tuple[RetrievalSource, ...]
    chunk_words: int  # paragraphs are packed into chunks of at most this many words
    bm25_k1: float
    bm25_b: float
    title_weight: int  # title terms counted this many times in a chunk
    top_k: int
    min_score: float  # best BM25 score below this -> no evidence
    min_query_coverage: float  # share of the query's IDF mass a passage must contain
    passage_max_words: int  # each passage is cut (at a sentence) to this length in the prompt
    max_source_tokens: int  # total model tokens allowed for the sources block

    def validate(self) -> None:
        if not self.sources:
            raise ConfigError("retrieval.sources must not be empty")
        for s in self.sources:
            s.validate()
        if len({s.id for s in self.sources}) != len(self.sources):
            raise ConfigError("retrieval source ids must be unique")
        if self.chunk_words <= 0 or self.top_k <= 0 or self.passage_max_words <= 0:
            raise ConfigError("retrieval: chunk_words, top_k, passage_max_words must be positive")
        if self.bm25_k1 <= 0 or not 0 <= self.bm25_b <= 1:
            raise ConfigError("retrieval: bm25_k1 > 0 and 0 <= bm25_b <= 1 required")
        if self.min_score < 0 or not 0 <= self.min_query_coverage <= 1:
            raise ConfigError("retrieval: min_score >= 0 and min_query_coverage in [0, 1]")
        if self.title_weight < 1:
            raise ConfigError("retrieval.title_weight must be >= 1")
        if self.max_source_tokens <= 0:
            raise ConfigError("retrieval.max_source_tokens must be positive")


@dataclass(frozen=True)
class AnswerValidationConfig:
    min_support: float  # grounded: share of answer content words found in the cited passages
    number_rtol: float  # a number counts as supported within this relative tolerance

    def validate(self) -> None:
        if not 0 <= self.min_support <= 1 or self.number_rtol < 0:
            raise ConfigError("validation: min_support in [0, 1] and number_rtol >= 0")


@dataclass(frozen=True)
class ApplicationConfig:
    bundle: str
    retrieval: RetrievalConfig
    validation: AnswerValidationConfig
    max_new_tokens: int  # per assistant turn
    max_question_chars: int

    def validate(self) -> None:
        self.retrieval.validate()
        self.validation.validate()
        if self.max_new_tokens <= 0 or self.max_question_chars <= 0:
            raise ConfigError("max_new_tokens and max_question_chars must be positive")


def load_application_config(path: str | Path) -> ApplicationConfig:
    cfg = _build(ApplicationConfig, load_yaml(path), "application")
    cfg.validate()
    return cfg


# --- F6-02: local API ----------------------------------------------------------------------------

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


@dataclass(frozen=True)
class ApiConfig:
    application: str  # path to the application config (configs/application.yaml)
    host: str  # loopback only
    port: int
    max_body_bytes: int  # requests larger than this are refused before parsing (413)
    timeout_s: float  # a request waiting longer than this gets 504; the worker is not killed
    max_pending: int  # requests queued behind the single model worker; more get 503
    log_path: str  # JSONL request log
    log_prompts: bool  # write question/answer text to the log only when true
    ui_examples: str | None = None  # example questions for the demo page (examples/ui.json)

    def validate(self) -> None:
        if self.host not in LOOPBACK_HOSTS:
            raise ConfigError(f"api.host must be a loopback address {LOOPBACK_HOSTS}")
        if not 0 <= self.port <= 65535:
            raise ConfigError("api.port must be in [0, 65535]")
        if self.max_body_bytes <= 0 or self.timeout_s <= 0 or self.max_pending < 1:
            raise ConfigError("api limits must be positive (max_pending >= 1)")


def load_api_config(path: str | Path) -> ApiConfig:
    cfg = _build(ApiConfig, load_yaml(path), "api")
    cfg.validate()
    return cfg


# --- F7-01: evaluation and comparison ------------------------------------------------------------


@dataclass(frozen=True)
class ReferenceModel:
    id: str
    repo: str
    revision: str  # pinned commit sha
    kind: str  # base (plain prompt) | chat (chat template)
    license: str
    enable_thinking: bool | None = None  # Qwen3 chat templates only

    def validate(self) -> None:
        if self.kind not in ("base", "chat"):
            raise ConfigError(f"reference {self.id}: kind must be base or chat")
        if len(self.revision) != 40:
            raise ConfigError(f"reference {self.id}: revision must be a pinned 40-char sha")


@dataclass(frozen=True)
class RetrievalRecallConfig:
    source: str  # jsonl.zst documents whose titles become queries
    queries: int
    seed: int
    query_template: str  # "{title}" is replaced by the article title


OWN_SYSTEMS = ("base", "sft", "app_direct", "app_grounded", "app_calculate")


@dataclass(frozen=True)
class ModelVariant:
    """Another of our models in the comparison (F8-02); rows are named ``<id>_<system>``."""

    id: str  # row prefix, e.g. t2
    base_run_dir: str  # its pretraining run
    application: str  # its application config (names the bundle)


@dataclass(frozen=True)
class ComparisonConfig:
    suite: str
    split: str  # test only: the frozen families
    application: str  # configs/application.yaml
    base_run_dir: str  # pretraining run; its latest checkpoint is the base model
    base_tokenizer: str  # the frozen tokenizer the base run was trained with
    systems: tuple[str, ...]  # rows to run, in report order
    final_instruction: str  # appended to the question for every chat model
    max_new_tokens: int
    reference_max_new_tokens: int
    references: tuple[ReferenceModel, ...]
    bootstrap_reps: int
    bootstrap_seed: int
    ci: float
    failure_examples: int
    retrieval_recall: RetrievalRecallConfig
    items_out: str  # per-item JSONL
    json_out: str  # machine-readable summary (read by the release gate)
    variants: tuple[ModelVariant, ...] = ()  # rows beyond the primary model's

    def validate(self) -> None:
        if self.split != "test":
            raise ConfigError("comparison.split must be 'test' (frozen families)")
        known = {*OWN_SYSTEMS, "tools_only"} | {r.id for r in self.references}
        ids = [v.id for v in self.variants]
        rows = {f"{i}_{s}" for i in ids for s in OWN_SYSTEMS}
        if "" in ids or len(set(ids)) != len(ids) or rows & known:
            raise ConfigError(f"comparison.variants: ids must be unique, non-empty names {ids}")
        known |= rows
        bad = set(self.systems) - known
        if bad:
            raise ConfigError(f"comparison.systems: unknown {sorted(bad)}")
        for r in self.references:
            r.validate()
        if not 0 < self.ci < 1 or self.bootstrap_reps < 100:
            raise ConfigError("comparison: ci in (0, 1) and bootstrap_reps >= 100")


def load_comparison_config(path: str | Path) -> ComparisonConfig:
    cfg = _build(ComparisonConfig, load_yaml(path), "comparison")
    cfg.validate()
    return cfg


# --- F9-01: GRPO with verifiable rewards ----------------------------------------------------------


@dataclass(frozen=True)
class GrpoRewards:
    """Reward per outcome of the calculate-mode tool turn (`posttrain.grpo.reward`)."""

    correct: float  # the tool ran and its result equals the reference result
    wrong_result: float  # the tool ran, but its result differs from the reference
    rejected_call: float  # well-formed call the application rejects (invented input, tool error)
    no_call: float  # text or a malformed call where a calculation was asked for
    missing_ok: float  # missing-input prompt: asks for the input (FINAL: missing_data), no call
    missing_wrong: float  # missing-input prompt: anything else

    def validate(self) -> None:
        if not (self.correct > self.wrong_result >= self.rejected_call >= self.no_call):
            raise ConfigError(
                "grpo.rewards: need correct > wrong_result >= rejected_call >= no_call"
            )
        if not self.missing_ok > self.missing_wrong:
            raise ConfigError("grpo.rewards: need missing_ok > missing_wrong")


@dataclass(frozen=True)
class GrpoConfig:
    """`posttrain.grpo` (F9-01): GRPO on the calculate-mode tool turn of an SFT checkpoint."""

    name: str
    base_checkpoint: str  # SFT checkpoint; never modified; also the frozen KL reference
    tokenizer_dir: str
    data_dir: str  # build_sft output: prompts come from train.jsonl, evaluation from val.jsonl
    categories: tuple[str, ...]  # SFT categories used as prompts (calculation, missing_input)
    run_dir: str
    report: str
    dev_benchmark: str  # graded before/after (never the test split)
    budget: str  # key under `runs:` in configs/budget.yaml
    seed: int
    updates: int
    prompts_per_update: int
    group_size: int  # completions sampled per prompt
    max_new_tokens: int  # tool-turn length limit while sampling and in evaluation
    temperature: float
    top_p: float | None
    lr: float
    warmup_updates: int
    betas: tuple[float, ...]
    weight_decay: float
    grad_clip: float
    kl_coef: float  # beta for the k3 KL estimate against the frozen SFT model
    number_rtol: float  # invented-argument check, as in the application's validation
    result_rtol: float  # tool result vs reference result
    eval_interval_updates: int
    checkpoint_interval_updates: int
    explain_max_new_tokens: int  # second (explanation) turn in the dev benchmark
    rewards: GrpoRewards

    def validate(self) -> None:
        if "test" in Path(self.dev_benchmark).name:
            raise ConfigError("grpo.dev_benchmark must not be the test split")
        if self.group_size < 2 or self.prompts_per_update < 1 or self.updates < 1:
            raise ConfigError("grpo: group_size >= 2, prompts_per_update >= 1, updates >= 1")
        if self.max_new_tokens <= 0 or self.explain_max_new_tokens <= 0:
            raise ConfigError("grpo: max_new_tokens must be positive")
        if self.temperature <= 0:
            raise ConfigError("grpo.temperature must be positive (sampling)")
        if self.top_p is not None and not 0 < self.top_p <= 1:
            raise ConfigError("grpo.top_p must be in (0, 1]")
        if self.lr <= 0 or self.kl_coef < 0 or self.grad_clip <= 0 or self.warmup_updates < 0:
            raise ConfigError("grpo: lr > 0, kl_coef >= 0, grad_clip > 0, warmup_updates >= 0")
        if len(self.betas) != 2:
            raise ConfigError("grpo.betas needs two values")
        if self.eval_interval_updates <= 0 or self.checkpoint_interval_updates <= 0:
            raise ConfigError("grpo: eval and checkpoint intervals must be positive")
        if not set(self.categories) <= {"calculation", "missing_input"} or not self.categories:
            raise ConfigError("grpo.categories: calculation and/or missing_input")
        self.rewards.validate()


def load_grpo_config(path: str | Path) -> GrpoConfig:
    cfg = _build(GrpoConfig, load_yaml(path), "grpo")
    cfg.validate()
    return cfg
