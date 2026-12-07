"""Tier 1: the checkpoint save-type contract between core and its subclasses.

See documents/notes/main_baseline_audit.md. src/core/trainer.py declares only the save
types it can write itself and lets subclasses widen SUPPORTED_SAVE_TYPES and override
save_final_checkpoint. These tests pin that contract down, so the layering cannot
quietly come undone.

The validation matters beyond tidiness: a save type the trainer cannot write is rejected
before training starts rather than after, which on a multi-hour job is the difference
between a clear error and a lost run.
"""

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from src.core.trainer import Trainer


def _validator(trainer_cls, save_type):
    """Exercise _validate_save_type without building a whole Trainer.

    A Trainer needs a model, dataloaders, an optimizer and a metric logger; the
    validation only reads self.checkpoint and the class's SUPPORTED_SAVE_TYPES.
    """

    class Stub:
        SUPPORTED_SAVE_TYPES = trainer_cls.SUPPORTED_SAVE_TYPES
        FINAL_ONLY_SAVE_TYPES = trainer_cls.FINAL_ONLY_SAVE_TYPES
        _validate_save_type = trainer_cls._validate_save_type

    Stub.__name__ = trainer_cls.__name__
    stub = Stub()
    stub.checkpoint = OmegaConf.create({"save": {"type": save_type}})
    return stub


def test_core_trainer_accepts_its_own_save_type():
    _validator(Trainer, "nano")._validate_save_type()


@pytest.mark.parametrize(
    "save_type", ["pc_finalize", "hf_only", "nano_and_hf", "huggingface", "nonsense"]
)
def test_core_trainer_rejects_save_types_it_cannot_write(save_type):
    """Including the types removed trainers used to accept: a stale config that still
    names one must fail before training starts, not after."""
    with pytest.raises(ValueError, match="save.type"):
        _validator(Trainer, save_type)._validate_save_type()


def test_a_subclass_can_widen_the_supported_set():
    """The contract a future trainer subclass relies on: declaring an extra save type
    on the class is all it takes for validation to accept it, and doing so must not
    drop the types core supports."""

    class WideningTrainer(Trainer):
        SUPPORTED_SAVE_TYPES = Trainer.SUPPORTED_SAVE_TYPES + ("bespoke",)

    _validator(WideningTrainer, "bespoke")._validate_save_type()
    missing = set(Trainer.SUPPORTED_SAVE_TYPES) - set(
        WideningTrainer.SUPPORTED_SAVE_TYPES
    )
    assert not missing, f"WideningTrainer dropped {sorted(missing)}"


def test_final_only_types_are_a_subset_of_supported():
    assert set(Trainer.FINAL_ONLY_SAVE_TYPES) <= set(Trainer.SUPPORTED_SAVE_TYPES)


# ---------------------------------------------------------------------------
# Resuming, and what __attrs_post_init__ does with the eval stream.
#
# __attrs_post_init__ used to advance the eval stream to where a resumed run left off:
#
#     if self.start_step > 0:
#         n_skip_eval_batches = (start_step - 1) // self.eval_interval * n_eval_steps
#
# eval_interval is 0 whenever eval is off, which 31 shipped configs do -- the
# PCD-50 repro among them -- so every such run raised ZeroDivisionError on
# resume, before training began. A preempted job simply could not be restarted.
# It needs no GPU and no data to reproduce, but it only fires on a resume, which
# is why it sat behind the one path nothing routinely runs. Found on helios job
# 25327019.
#
# The skip is now gone entirely, because eval() restarts the stream on every call so
# that each evaluation scores the same held-out samples. A wound-forward iterator is
# discarded unread by that restart, so the skip bought nothing and cost ~10k batches
# through the tokenizer at the start of a long resume. These tests pin both halves:
# construction must not touch the eval stream at all, and must not divide by
# eval_interval.


def _post_init_with(eval_interval, next_step, eval_dataloader=()):
    """Run Trainer.__attrs_post_init__ against the smallest object that satisfies it."""

    class Stub:
        __attrs_post_init__ = Trainer.__attrs_post_init__
        _validate_save_type = Trainer._validate_save_type
        SUPPORTED_SAVE_TYPES = Trainer.SUPPORTED_SAVE_TYPES
        FINAL_ONLY_SAVE_TYPES = Trainer.FINAL_ONLY_SAVE_TYPES

    stub = Stub()
    stub.checkpoint = OmegaConf.create({"save": {"type": "nano"}})
    stub.training_state = {"processed_tokens": 0, "next_step": next_step}
    stub.model = torch.nn.Linear(2, 2)
    stub.eval_dataloader = eval_dataloader
    stub.eval_interval = eval_interval
    stub.n_eval_steps = 2
    stub.__attrs_post_init__()
    return stub


def test_resuming_with_eval_disabled_does_not_divide_by_zero():
    """eval_interval: 0 plus a resume must not raise -- the profile configs ship that way."""
    stub = _post_init_with(eval_interval=0, next_step=10)
    assert stub.start_step == 10
    assert stub.step == 9


def test_construction_never_reads_the_eval_stream():
    """Not one batch, even resuming deep into a run with eval on.

    This is the case the old skip loop was written for: next_step 11 at eval_interval 5
    wound the stream forward by (11 - 1) // 5 * 2 == 4 batches. eval() then threw that
    iterator away and built a fresh one, so the 4 batches were read and dropped. On a
    real resume the number is in the thousands, and every one of them goes through the
    tokenizer before the first training step.
    """
    consumed = []

    class CountingLoader:
        def __iter__(self):
            def gen():
                for i in range(1000):
                    consumed.append(i)
                    yield i

            return gen()

    stub = _post_init_with(
        eval_interval=5, next_step=11, eval_dataloader=CountingLoader()
    )
    assert consumed == [], f"construction read {len(consumed)} eval batches"
    assert stub.eval_iterator is None


def test_starting_from_scratch_skips_nothing():
    stub = _post_init_with(eval_interval=0, next_step=0)
    assert stub.start_step == 0
    assert stub.step == -1


# ---------------------------------------------------------------------------
# Checkpoint folder naming.
#
# Trainer.step is start_step - 1, so -1 before the first step. A run with
# n_steps: 0 -- how every finalize and conversion pass is configured -- never
# advances it, and _should_save_final_checkpoint is satisfied at
# step >= n_steps - 1, so the finalized model was written to a folder named
# literally "step_-1". Observed on helios job 25325254, the first end-to-end run
# of llama_1B_comp_finalize.


def test_a_finalize_pass_does_not_write_to_a_negative_step_folder():
    from src.core.checkpointing import step_checkpoint_path

    path = step_checkpoint_path("/tmp/ckpt", -1)
    assert not path.endswith("step_-1"), f"negative step leaked into the path: {path}"
    assert path.endswith("step_0"), path


@pytest.mark.parametrize("step", [0, 1, 10, 4095])
def test_ordinary_steps_are_unchanged(step):
    from src.core.checkpointing import step_checkpoint_path

    assert step_checkpoint_path("/tmp/ckpt", step).endswith(f"step_{step}")


# ---------------------------------------------------------------------------
# The final eval.
#
# Scores the held-out set once when training ends and logs it as final_ce. It
# has to run before the final checkpoint: a final-only save type is allowed to
# consume the model in place, so after saving there may be no model left.


class _RecordingLogger:
    def __init__(self):
        self.logged = {}
        self.step = 0

    def log(self, name, value):
        self.logged[name] = value

    def flush(self):
        pass

    def flush_accumulated_metrics(self):
        pass

    def set_step(self, step):
        self.step = step


class _FinalEvalStub:
    """The smallest object Trainer.final_eval needs."""

    final_eval = Trainer.final_eval

    def __init__(
        self, loader, max_samples, n_eval_steps=2, gradient_accumulation_steps=1
    ):
        self.eval_dataloader = loader
        loader.dataset = type("D", (), {"max_samples": max_samples})()
        self.n_eval_steps = n_eval_steps
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.device = torch.device("cpu")
        self.metric_logger = _RecordingLogger()
        self.model = torch.nn.Linear(2, 2)
        self.seen = 0

    def _final_eval_ce_sum(self, batch):
        # The k-th batch scores a mean loss of k over its target tokens.
        self.seen += 1
        n_tokens = batch.shape[0] * (batch.shape[1] - 1)
        return torch.tensor(float(self.seen) * n_tokens, dtype=torch.float64), n_tokens


class _Loader(list):
    """A list of batches that also carries a .dataset, like a DataLoader."""


def _batches(n):
    return _Loader(torch.zeros(1, 2) for _ in range(n))


def test_final_eval_logs_final_ce_over_the_whole_fixed_set():
    stub = _FinalEvalStub(_batches(4), max_samples=4)
    stub.final_eval()
    assert "final_ce" in stub.metric_logger.logged, "final_ce was not logged"
    # losses 1,2,3,4 -> mean 2.5; all four batches were read, not just n_eval_steps
    assert stub.metric_logger.logged["final_ce"] == pytest.approx(2.5)
    assert stub.seen == 4


def test_final_eval_does_not_hang_on_an_uncapped_stream():
    """Without max_samples the eval stream is endless, so it must fall back to a budget."""
    stub = _FinalEvalStub(_batches(100), max_samples=None, n_eval_steps=3)
    stub.final_eval()
    assert stub.seen == 3, f"read {stub.seen} batches instead of n_eval_steps"


def test_final_eval_puts_the_model_in_eval_mode():
    stub = _FinalEvalStub(_batches(2), max_samples=2)
    stub.model.train()
    stub.final_eval()
    assert not stub.model.training, "the model was not switched to eval mode"


def test_train_runs_the_final_eval_before_saving():
    """Order matters, and nothing else in the suite would notice if it changed.

    A final-only save type is allowed to consume the model in place (the removed
    pc_finalize save did exactly that), so a final eval placed after the save would
    score a model that no longer exists. This reads the source rather than driving a
    full training run, because the guarantee is about call order, not about what
    either call computes.
    """
    import inspect

    source = inspect.getsource(Trainer.train)
    assert "self.final_eval()" in source, "train() does not run the final eval"
    assert "self.save_final_checkpoint()" in source
    assert source.index("self.final_eval()") < source.index(
        "self.save_final_checkpoint()"
    ), "the final eval runs after the checkpoint, so pc_finalize leaves nothing to score"


# ---------------------------------------------------------------------------
# Every run ends with final_ce, so a trainer without an eval dataloader is refused.
#
# YAML's null is `null` or `~`; a bare `None` is the three-letter string, which once
# passed for a loader until final_eval called .to() on its characters. Both are
# refused at construction, before any training, rather than skipped at the end.


@pytest.mark.parametrize("absent", [None, "None", "null", "~", ""])
def test_a_missing_eval_dataloader_is_refused(absent):
    with pytest.raises(ValueError, match="final_ce"):
        _post_init_with(eval_interval=0, next_step=0, eval_dataloader=absent)


def test_a_real_eval_dataloader_is_kept():
    class Loader:
        def __iter__(self):
            return iter(range(3))

    loader = Loader()
    stub = _post_init_with(eval_interval=2, next_step=0, eval_dataloader=loader)
    assert stub.eval_dataloader is loader


# ---------------------------------------------------------------------------
# final_ce is the loss over the whole eval set, not a mean of batch means.


class _SizedLoader(list):
    """Batches of differing sizes, with a .dataset like a DataLoader's."""


def _sized_stub(sizes, losses, gradient_accumulation_steps=1):
    loader = _SizedLoader(torch.zeros(size, 2) for size in sizes)
    stub = _FinalEvalStub(
        loader,
        max_samples=sum(sizes),
        gradient_accumulation_steps=gradient_accumulation_steps,
    )
    seen = iter(losses)
    # Each batch is size x 2 tokens, so size target tokens.
    stub._final_eval_ce_sum = lambda batch: (
        torch.tensor(next(seen) * batch.shape[0], dtype=torch.float64),
        batch.shape[0],
    )
    return stub


def test_final_ce_weights_each_batch_by_its_size():
    """A short last batch must not count as much as a full one.

    8 samples at loss 1.0 and 2 samples at loss 6.0 is 20 over 10 samples, so 2.0. The
    mean of the two batch means would be 3.5. This matters because a fixed-size eval set
    split across ranks does not divide evenly into batches.
    """
    stub = _sized_stub([8, 2], [1.0, 6.0])
    stub.final_eval()
    assert stub.metric_logger.logged["final_ce"] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# final_ce is fp32 cross-entropy of the model's logits, summed per token.


class _Bf16Logits(torch.nn.Module):
    """Token -> bf16 logits, the dtype FSDP2's mixed precision hands the loss."""

    def __init__(self, vocab):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, vocab)
        self.embed.weight.data.mul_(3)

    def forward(self, input_ids):
        return self.embed(input_ids).bfloat16()


class _RealCeStub(_FinalEvalStub):
    """final_eval with the real per-token loss, on a model that outputs bf16 logits."""

    _final_eval_ce_sum = Trainer._final_eval_ce_sum
    _preprocess_input = Trainer._preprocess_input
    _forward_ctx = Trainer._forward_ctx
    autocast_bf16 = False

    def __init__(self, loader, gradient_accumulation_steps, vocab=50):
        super().__init__(
            loader,
            max_samples=sum(batch.shape[0] for batch in loader),
            gradient_accumulation_steps=gradient_accumulation_steps,
        )
        self.model = _Bf16Logits(vocab)


def test_final_ce_is_fp32_cross_entropy_of_the_bf16_logits():
    """Only the logits are bf16; a bf16 per-batch mean is off by up to half a bf16 step.

    The last batch of 2, split 4 ways, is 2 chunks; summing per token scores it exactly.
    """
    torch.manual_seed(0)
    loader = _Loader(torch.randint(0, 50, (size, 9)) for size in (8, 8, 2))
    stub = _RealCeStub(loader, gradient_accumulation_steps=4)
    stub.final_eval()

    loss_sum, n_tokens, bf16_means = 0.0, 0, []
    with torch.no_grad():
        for batch in loader:
            logits = stub.model(batch[:, :-1]).flatten(0, -2)
            targets = batch[:, 1:].reshape(-1)
            loss_sum += F.cross_entropy(
                logits.double(), targets, reduction="sum"
            ).item()
            n_tokens += targets.numel()
            bf16_means.append(F.cross_entropy(logits, targets).item())
    expected = loss_sum / n_tokens
    assert stub.metric_logger.logged["final_ce"] == pytest.approx(expected, abs=1e-6)
    # The check can tell: the bf16 batch means land well away from the exact value.
    bf16_ce = sum(m * b.shape[0] for m, b in zip(bf16_means, loader)) / 18
    assert abs(bf16_ce - expected) > 1e-4
