"""The repo's config schema: typed `common`, `trainer` and `optimizer`, validated at
submit time.

Built per documents/notes/typed_config_goal.md. Three jobs:

1. IDE support: entry points annotate `cfg: RootSchema`, so Pylance autocompletes
   and typo-checks `cfg.common.*` / `cfg.trainer.*` in code.
2. Compose-time strictness: `base_schema` is registered in Hydra's ConfigStore on
   import and sits first in every runnable config's defaults list. The stored node
   is strict under `common`, `trainer` and `optimizer` only (a mistyped key or
   wrong-typed value there fails on the laptop, not on the cluster) and open
   everywhere else -- the model tree, datasets, infrastructure and ad-hoc
   `+key=...` additions outside the schema'd sections behave exactly as before.
3. Value sanity: `validate(cfg)` holds the range checks the file's original
   pydantic types (PositiveInt and friends) intended. OmegaConf does not run
   `__post_init__` on merged values, so the checks live here, called explicitly
   after composition (main.py) and on every expanded grid point (run_exp.py).

Grid sweeps: `^key: [...]` keys cannot live under a schema'd section of a
schema-backed config -- composition rejects them as unknown keys. A sweep config
using carets under `common`/`trainer` must leave `- base_schema` out of its
defaults list; it loses nothing, because run_exp.py checks every *expanded* grid
point against this schema (`check_point`) before dumping, which is where caret
typos surface anyway.

Policy (accepted in the goal doc): new trainer knobs are declared here, with a
default, BEFORE first use. Once declared, plain `trainer.X=...` works on the
command line; the `+trainer.X=...` spelling is retired for schema'd sections.
"""

from dataclasses import dataclass, field
from typing import Any, List, Optional

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, DictConfig, OmegaConf


@dataclass
class AttentionSchema:
    type: str = MISSING
    # Optional per-layer override, e.g. {type: mla, layers: every_4th} -- see
    # resolve_layer_types in src/core/attention.py, which validates its keys.
    mix: Any = None
    qk_norm: bool = MISSING
    output_gate: bool = MISSING
    # Layers that skip RoPE, same syntax as mix.layers; null = RoPE everywhere.
    no_rope_layers: Any = MISSING
    # QK-Clip's max-logit threshold (src/core/optimizers.py qk_clip_); null is off.
    qk_clip: Optional[float] = MISSING
    document_masking: bool = MISSING


@dataclass
class LoopSchema:
    # Looped depth (TransformerEncoder in src/core/model.py); n_loops 1 = plain stack.
    n_loops: int = MISSING
    n_prelude: int = MISSING
    n_coda: int = MISSING
    injection: str = MISSING


@dataclass
class CommonSchema:
    """The shared model-shape knobs every config sets (union over all runnable
    configs at 6874efe7). All required: a config that drops one fails the
    submit-time missing-keys check instead of crashing on the cluster."""

    h: int = MISSING
    n_blocks: int = MISSING
    dmodel: int = MISSING
    dff: int = MISSING
    dhead: int = MISSING
    q_heads: int = MISSING
    kv_heads: int = MISSING
    vocab_size: int = MISSING
    sequence_length: int = MISSING
    batch_size: int = MISSING
    attention: AttentionSchema = field(default_factory=AttentionSchema)
    loop: LoopSchema = field(default_factory=LoopSchema)
    # Parallel residual streams (mHC, src/core/model.py HyperConnection); 1 = one plain residual.
    residual_streams: int = MISSING


@dataclass
class SchedulerSchema:
    _target_: str = MISSING
    _partial_: bool = MISSING
    warmup_steps: int = MISSING


@dataclass
class CosineSchedulerSchema(SchedulerSchema):
    final_lr_fraction: float = MISSING


@dataclass
class WSDSchedulerSchema(SchedulerSchema):
    decay_steps: int = MISSING
    final_lr_fraction: float = MISSING


# check_point types trainer.scheduler by its _target_; main.py passes n_steps.
SCHEDULER_SCHEMAS = {
    "src.core.schedulers.get_cosine_scheduler_with_warmup": CosineSchedulerSchema,
    "src.core.schedulers.WSDScheduler": WSDSchedulerSchema,
}


@dataclass
class CheckpointSaveSchema:
    type: str = MISSING
    interval: int = MISSING
    path: Optional[str] = MISSING
    model_checkpoint_filename: str = MISSING
    training_state_filename: str = MISSING


@dataclass
class CheckpointLoadSchema:
    type: str = MISSING
    path: Optional[str] = MISSING
    model_checkpoint_filename: str = MISSING
    training_state_filename: Optional[str] = MISSING
    only_weights: bool = MISSING


@dataclass
class CheckpointSchema:
    save: CheckpointSaveSchema = field(default_factory=CheckpointSaveSchema)
    load: CheckpointLoadSchema = field(default_factory=CheckpointLoadSchema)


@dataclass
class DistributedSchema:
    """setup_distributed_training dispatches on exactly these two keys; their
    contents are framework config (FSDP wrapping policy), left untyped."""

    fsdp2: Any = None
    fsdp: Any = None


@dataclass
class BatchSizeWarmupSchema:
    # Global batch size of each warmup stage and its length in steps.
    batch_sizes: List[int] = MISSING
    steps: List[int] = MISSING
    # The batch size after the last stage; must equal common.batch_size.
    final_batch_size: int = MISSING


@dataclass
class TokenSuperpositionSchema:
    bag_size: int = MISSING
    steps: int = MISSING
    # LR re-warmup after the switch, linear over this many steps; 0 is none.
    rewarmup_steps: int = MISSING


@dataclass
class TrainerSchema:
    """Mirror of the yaml-supplied attributes of src.core.trainer.Trainer.
    tests/test_typed_config.py keeps the two from drifting. The runtime-injected
    attributes (model, optimizer, training_state, metric_logger) are not config
    keys and are deliberately absent."""

    _target_: str = MISSING
    _partial_: bool = MISSING
    n_steps: Optional[int] = MISSING
    learning_rate: Optional[float] = MISSING
    weight_decay: float = MISSING
    gradient_accumulation_steps: int = MISSING
    gradient_clipping: Optional[float] = MISSING
    eval_interval: int = MISSING
    n_eval_steps: int = MISSING
    scheduler: SchedulerSchema = field(default_factory=SchedulerSchema)
    checkpoint: CheckpointSchema = field(default_factory=CheckpointSchema)
    distributed: Optional[DistributedSchema] = MISSING
    batch_size_warmup: Optional[BatchSizeWarmupSchema] = MISSING
    # Dataloaders are dataset-world `_target_` trees (out of scope this round).
    train_dataloader: Any = MISSING
    eval_dataloader: Any = MISSING
    # Off is steps: 0, not null: the CLI cannot fill a null structured node.
    token_superposition: TokenSuperpositionSchema = field(
        default_factory=TokenSuperpositionSchema
    )
    # Opt-in instrumentation knobs, declared so `trainer.X=true` composes.
    autocast_bf16: bool = False
    profile_timers: bool = False
    kernel_profile: bool = False
    compile_loss: bool = False
    compile_ce: bool = False


@dataclass
class OptimizerRoleSchema:
    weight_decay: float = MISSING


@dataclass
class OptimizerRolesSchema:
    vector: OptimizerRoleSchema = field(default_factory=OptimizerRoleSchema)
    embedding: OptimizerRoleSchema = field(default_factory=OptimizerRoleSchema)
    head: OptimizerRoleSchema = field(default_factory=OptimizerRoleSchema)
    hidden: OptimizerRoleSchema = field(default_factory=OptimizerRoleSchema)


@dataclass
class MuonSchema:
    momentum: float = MISSING
    ns_steps: int = MISSING


@dataclass
class OptimizerSchema:
    """Root `optimizer`, from configs/_trainer/_optimizer/; null roles is one group."""

    roles: Optional[OptimizerRolesSchema] = MISSING
    # muP's base width (LR rules in src/core/optimizers.py); null is off.
    base_dmodel: Optional[int] = MISSING
    # Muon on the hidden matrices (src/core/optimizers.py); null is AdamW everywhere.
    muon: Optional[MuonSchema] = MISSING


@dataclass
class RootSchema:
    """Top level of every runnable config. Only `common`, `trainer` and
    `optimizer` are strict; the rest are typed Any so Pylance knows they exist
    but composition stays permissive (the registered node reopens the root --
    see register())."""

    common: CommonSchema = field(default_factory=CommonSchema)
    trainer: TrainerSchema = field(default_factory=TrainerSchema)
    optimizer: OptimizerSchema = field(default_factory=OptimizerSchema)
    model: Any = MISSING
    infrastructure: Any = MISSING
    cluster_switch: Any = MISSING
    # Annotation-only extension hook: run() swaps its initializer when a config
    # provides this (hasattr-guarded). Deliberately absent from the stored
    # schema node (_base_schema_node), so no composed config gains the key --
    # a None reaching run() through the guard would crash the initializer swap.
    init_model_opt_sched_fn: Any = None


def _base_schema_node() -> DictConfig:
    """The node stored as `base_schema`: strict exactly where scoped.

    A plain-dict root holding structured `common`/`trainer` children. Typed
    nodes reject unknown keys through their object_type, with no closing struct
    *flag* set anywhere -- flags inherit downward, so flag-based strictness on
    `trainer` would also close its untyped subtrees (train_dataloader,
    distributed.fsdp2), which merge freely today and must stay open. With no
    flags, the root stays open for today's idioms (`_run_: true` from
    _cluster/local.yaml, ad-hoc `+compile_model=true`, the model tree), while
    unknown keys under common/trainer/optimizer still fail composition.
    """
    trainer = OmegaConf.structured(TrainerSchema)
    # Per-scheduler keys differ: open at compose, typed by _target_ in check_point.
    OmegaConf.set_struct(trainer.scheduler, False)
    return OmegaConf.create(
        {
            "common": OmegaConf.structured(CommonSchema),
            "trainer": trainer,
            "optimizer": OmegaConf.structured(OptimizerSchema),
        }
    )


def register() -> None:
    ConfigStore.instance().store(name="base_schema", node=_base_schema_node())


# Executed on import: main.py, run_exp.py and conftest.py import this module, so
# the schema is registered before any of them composes a config.
register()


def check_point(point: "dict | DictConfig | RootSchema") -> DictConfig:
    """Merge one expanded grid point against the schema and range-check it.

    run_exp.py calls this on every point create_grid_config produced, before
    dumping -- caret keys are expanded by then, so a `^trainer.n_stepz` typo in
    a sweep fails here, on the laptop, with the offending key in the error.
    """
    if isinstance(point, DictConfig):
        # Merging a node that already carries the schema's object_type skips
        # per-key validation, which would let a `+trainer.bogus=1` force-add
        # through. A plain container is re-validated key by key.
        point = OmegaConf.to_container(point, resolve=False)
    point = OmegaConf.create(point)
    base = _base_schema_node()
    target = OmegaConf.select(point, "trainer.scheduler._target_")
    schema = SCHEDULER_SCHEMAS.get(target)
    if schema is not None:
        base.trainer.scheduler = OmegaConf.structured(schema)
    merged = OmegaConf.merge(base, point)
    validate(merged)
    return merged


def validate(cfg) -> None:
    """Range checks for type-valid but nonsensical values.

    Duck-typed on purpose: the cluster-side run composes the generated flat
    config without the schema, and main.py validates that too.
    """
    problems: List[str] = []

    def check(ok: bool, message: str) -> None:
        if not ok:
            problems.append(message)

    c = cfg.common
    for name in (
        "h",
        "n_blocks",
        "dmodel",
        "dff",
        "dhead",
        "q_heads",
        "kv_heads",
        "vocab_size",
        "sequence_length",
        "batch_size",
    ):
        value = getattr(c, name)
        check(
            value is not None and value > 0, f"common.{name} must be > 0, got {value!r}"
        )
    if c.q_heads and c.kv_heads:
        check(
            c.q_heads % c.kv_heads == 0,
            f"common.q_heads={c.q_heads} must be a multiple of common.kv_heads="
            f"{c.kv_heads} (grouped-query attention repeats kv heads an integer "
            "number of times)",
        )

    t = cfg.trainer
    check(
        t.learning_rate is not None and t.learning_rate > 0,
        f"trainer.learning_rate must be set and > 0, got {t.learning_rate!r} "
        "(the n = 2**-n convention still means a positive number)",
    )
    check(
        t.weight_decay >= 0,
        f"trainer.weight_decay must be >= 0, got {t.weight_decay!r}",
    )
    check(
        t.gradient_accumulation_steps >= 1,
        f"trainer.gradient_accumulation_steps must be >= 1, got {t.gradient_accumulation_steps!r}",
    )
    check(
        t.gradient_clipping is None or t.gradient_clipping > 0,
        f"trainer.gradient_clipping must be null or > 0, got {t.gradient_clipping!r}",
    )
    check(
        t.eval_interval >= 0,
        f"trainer.eval_interval must be >= 0, got {t.eval_interval!r}",
    )
    check(
        t.n_eval_steps >= 0,
        f"trainer.n_eval_steps must be >= 0, got {t.n_eval_steps!r}",
    )
    # A str is YAML's bare `None`; every run ends with final_ce on this loader.
    check(
        t.eval_dataloader is not None and not isinstance(t.eval_dataloader, str),
        f"trainer.eval_dataloader must be set, got {t.eval_dataloader!r}: every run "
        "reports final_ce on it; switch periodic eval off with eval_interval: 0",
    )

    scheduler_schema = SCHEDULER_SCHEMAS.get(t.scheduler._target_)
    check(
        scheduler_schema is not None,
        f"trainer.scheduler._target_ must be one of {sorted(SCHEDULER_SCHEMAS)}, "
        f"got {t.scheduler._target_!r}",
    )
    if t.n_steps is not None:
        # 0 is legitimate: finalize/conversion passes build a scheduler they
        # never step (see the assert in src/core/schedulers.py).
        check(
            t.n_steps >= 0, f"trainer.n_steps must be null or >= 0, got {t.n_steps!r}"
        )
        warmup = t.scheduler.warmup_steps
        check(
            warmup >= 0, f"trainer.scheduler.warmup_steps must be >= 0, got {warmup!r}"
        )
        if scheduler_schema is CosineSchedulerSchema:
            # Mirrors the assert in get_cosine_scheduler_with_warmup: the cosine
            # phase needs T_max >= 1, i.e. n_steps > warmup_steps + 1.
            check(
                t.n_steps == 0 or t.n_steps > warmup + 1,
                f"trainer.n_steps={t.n_steps} must exceed scheduler.warmup_steps+1="
                f"{warmup + 1}, or the scheduler divides by zero on step 1",
            )
        elif scheduler_schema is WSDSchedulerSchema:
            decay = t.scheduler.decay_steps
            check(
                decay >= 0,
                f"trainer.scheduler.decay_steps must be >= 0, got {decay!r}",
            )
            # WSD's stable phase is n_steps - warmup_steps - decay_steps.
            check(
                t.n_steps == 0 or warmup + decay <= t.n_steps,
                f"trainer.scheduler.warmup_steps+decay_steps={warmup + decay} must "
                f"not exceed trainer.n_steps={t.n_steps}",
            )
            fraction = t.scheduler.final_lr_fraction
            check(
                0.0 <= fraction <= 1.0,
                f"trainer.scheduler.final_lr_fraction must be in [0, 1], got {fraction!r}",
            )

    base_dmodel = OmegaConf.select(cfg, "optimizer.base_dmodel")
    check(
        base_dmodel is None or base_dmodel > 0,
        f"optimizer.base_dmodel must be null or > 0, got {base_dmodel!r}",
    )

    warmup = t.batch_size_warmup
    if warmup is not None:
        final = warmup.final_batch_size
        check(
            final == c.batch_size,
            f"trainer.batch_size_warmup.final_batch_size={final} must equal "
            f"common.batch_size={c.batch_size}, the loader's batch size",
        )
        check(
            len(warmup.batch_sizes) == len(warmup.steps),
            "trainer.batch_size_warmup needs one steps entry per batch_sizes entry",
        )
        for size, steps in zip(warmup.batch_sizes, warmup.steps):
            # A stage cuts each loader batch of final_batch_size into `split` steps.
            check(
                0 < size < final and final % size == 0,
                f"trainer.batch_size_warmup batch size {size} must divide "
                f"final_batch_size={final} and be smaller",
            )
            # A size the check above rejects falls back to 1, so the next ones can't divide by 0.
            split = final // size if 0 < size <= final else 1
            check(
                steps > 0 and steps % split == 0,
                f"trainer.batch_size_warmup stage at batch {size} must end on a loader "
                f"batch: its steps ({steps}) must be a multiple of {split}",
            )
            gas = t.gradient_accumulation_steps
            check(
                split % gas == 0 or gas % split == 0,
                f"trainer.batch_size_warmup stage at batch {size} splits a loader batch "
                f"into {split} steps; that or gradient_accumulation_steps={gas} must "
                "divide the other",
            )

    superposition = t.token_superposition
    check(
        superposition.steps >= 0
        and (t.n_steps is None or superposition.steps <= t.n_steps),
        f"trainer.token_superposition.steps must be in [0, trainer.n_steps] (0 = off), "
        f"got {superposition.steps!r}",
    )
    check(
        superposition.steps == 0 or superposition.bag_size >= 2,
        f"trainer.token_superposition.bag_size must be >= 2 when steps > 0, "
        f"got {superposition.bag_size!r}",
    )
    check(
        superposition.rewarmup_steps >= 0,
        f"trainer.token_superposition.rewarmup_steps must be >= 0, "
        f"got {superposition.rewarmup_steps!r}",
    )
    # Superposition steps splice several loader batches, warmup steps slice one.
    check(
        superposition.steps == 0 or warmup is None,
        "trainer.token_superposition and trainer.batch_size_warmup can't both be on: "
        "set token_superposition.steps to 0 or batch_size_warmup to null",
    )

    save_interval = t.checkpoint.save.interval
    check(
        save_interval >= -1,
        f"trainer.checkpoint.save.interval must be >= -1 (-1 means final-only), got {save_interval!r}",
    )

    downstream = cfg.get("downstream_evaluator")
    if downstream is not None:
        check(
            downstream.eval_interval >= 0,
            f"downstream_evaluator.eval_interval must be >= 0 (0 = off), got {downstream.eval_interval!r}",
        )

    if problems:
        raise ValueError(
            "config failed validation (src/definitions.py validate):\n  "
            + "\n  ".join(problems)
        )
