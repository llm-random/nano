import gc
import itertools
import os
import random
import time
from contextlib import contextmanager, nullcontext
from attr import define
import numpy as np
import torch
import torch.nn.functional as F
from typing import TYPE_CHECKING, Optional
from torch.utils.data import IterableDataset
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule, FullyShardedDataParallel as FSDP

import torch.distributed.checkpoint as dcp
import logging

from src.core.checkpointing import (
    TrainingState,
    save_training_state,
    step_checkpoint_path,
)
from src.core.metric_loggers import AveDiffMetric, AveMetric, MetricLogger
from src.core.mfu import model_flops_per_token, peak_flops_bf16
from src.core.moe import MoE
from src.core.utils import create_batch_fingerprint

if TYPE_CHECKING:
    # Type-only: importing lm_eval at module load would slow every training start.
    from src.core.eval import Evaluator

logger = logging.getLogger(__name__)

# Logit rows cast to fp32 at once in final_eval: ~1.6 GB per copy at a 50k vocab.
FINAL_CE_ROWS = 8192


@contextmanager
def preserved_rng_state(device: torch.device):
    """Restores torch CPU and CUDA (`device` only), Python and numpy RNG state on exit."""
    on_cuda = device.type == "cuda"
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if on_cuda else None
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    yield
    torch.set_rng_state(torch_state)
    if on_cuda:
        torch.cuda.set_rng_state(cuda_state, device)
    random.setstate(python_state)
    np.random.set_state(numpy_state)


@define(frozen=True)
class LossMetrics:
    total_loss: torch.Tensor
    reported_loss: torch.Tensor
    # MoE.stats averaged over layers, micro-steps and ranks; None without MoE or in eval
    moe_stats: Optional[torch.Tensor]


@define(frozen=True)
class StagedMetrics:
    """One step's train metrics, its tensors copied to the host without a sync; read them after `ready`."""

    step: int
    tokens: int
    flops: int
    lr: float
    bag_size: int
    # the batch size during batch_size_warmup, else None
    batch_size: Optional[int]
    loss: torch.Tensor
    grad_norm: Optional[torch.Tensor]
    moe_stats: Optional[torch.Tensor]
    # None on CPU, where the copies are already done
    ready: Optional[torch.cuda.Event]


class LoopTimers:
    """Section timers for one training-loop iteration, comparable across
    frameworks (the same class is patched into nanoGPT's train.py for the
    side-by-side profile).

    GPU sections use CUDA event pairs: kernels are launched asynchronously, so
    host timestamps around a section measure launch time, not execution; event
    pairs measure the section's span on the stream. Host sections (the wait for
    the next batch) use perf_counter. read() synchronizes once per step and
    returns {section: milliseconds}. Host and GPU sections overlap in wall
    time, so their sum can exceed the step total. Without CUDA, GPU sections
    fall back to host timing so the CPU gate still runs.
    """

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._on_gpu = enabled and torch.cuda.is_available()
        self._host = {}
        self._pairs = []

    @contextmanager
    def gpu(self, name):
        if not self._on_gpu:
            with self.host(name):
                yield
            return
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            # The same section boundaries double as profiler annotations, so a
            # kernel dump can attribute GPU time to forward/backward instead of
            # guessing from kernel names -- which does not work, because GEMMs
            # and elementwise kernels serve both passes under identical names.
            # Free when no profiler is active.
            with torch.profiler.record_function(f"section:{name}"):
                yield
        finally:
            end.record()
            self._pairs.append((name, start, end))

    @contextmanager
    def host(self, name):
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._host[name] = (
                self._host.get(name, 0.0) + (time.perf_counter() - t0) * 1e3
            )

    def read(self):
        """One synchronize, then {section: ms} for this step; resets state."""
        if not self.enabled:
            return {}
        if self._on_gpu:
            torch.cuda.synchronize()
        out = {}
        for name, start, end in self._pairs:
            out[name] = out.get(name, 0.0) + start.elapsed_time(end)
        for name, ms in self._host.items():
            out[name] = out.get(name, 0.0) + ms
        self._pairs.clear()
        self._host.clear()
        return out


@define(slots=False)
class Trainer:
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    gradient_accumulation_steps: int
    training_state: dict
    n_steps: int
    train_dataloader: IterableDataset
    eval_dataloader: IterableDataset
    metric_logger: MetricLogger
    eval_interval: int
    n_eval_steps: int
    gradient_clipping: Optional[float]
    checkpoint: Optional[dict]
    learning_rate: float
    weight_decay: float
    distributed: Optional[dict]
    # lm-eval benchmarks on the evaluator's own cadence; None when the config has none.
    downstream_evaluator: Optional["Evaluator"]
    # Smaller global batches first: batch_sizes and steps per stage, then final_batch_size; null is off.
    batch_size_warmup: Optional[dict]
    # {bag_size, steps}: token superposition (arXiv 2605.06546); steps 0 = off.
    token_superposition: dict
    # The nanoGPT-style single-GPU configuration: a plain (unwrapped) module
    # whose forward+loss run under torch.autocast(bf16) while params, grads
    # and optimizer state stay fp32. Off by default; meant for runs with
    # trainer.distributed=null, where there is no FSDP2 policy to supply bf16.
    autocast_bf16: bool = False
    # Per-step section timers (LoopTimers) printed as a `timers_ms:` log line;
    # measurement-only, off by default. Its synchronize per step is one the loop otherwise
    # avoids, so timed runs are slower (h12, 2xH100 micro 16: 166 vs 159 ms).
    profile_timers: bool = False
    # Kernel-level profile: torch.profiler (CUDA activity) wrapped around
    # steps 12-13, dumped as one `kprof_us:` line per kernel (self time,
    # count, name) for offline aggregation into categories (gemm / attention /
    # fused / eager elementwise / ...). The same dump format is patched into
    # nanoGPT's train.py so the two profiles are directly comparable.
    kernel_profile: bool = False
    # Compile model forward + cross-entropy as ONE inductor graph (what
    # nanoGPT gets by computing the loss inside its compiled model). Use
    # INSTEAD of compile_model, not on top of it: the traced function already
    # contains the model. Speedup-plan item 2.
    compile_loss: bool = False
    # Compile ONLY the cross-entropy, on fp32 logits as torchtitan does, leaving the model's compile scope alone.
    # Unlike compile_loss this never traces self.model, so it composes with
    # FSDP2 and with regional block compile instead of replacing them.
    #
    # 2026-12-07, h12 profile (300 steps, 2xH100, micro 32): -1.5% step time, -3 GiB, and fp32 final_ce
    # 0.075 below eager bf16 CE (run-to-run 0.004); not yet checked on a full-length run.
    # The earlier bf16 compiled CE was harmful (2026-11-03, loss +0.11 at h20; documents/notes/multigpu_efficiency.md 7.9).
    compile_ce: bool = False

    # Checkpoint save types this trainer can actually write. Subclasses widen this;
    # anything outside it is rejected before training starts.
    SUPPORTED_SAVE_TYPES = ("nano",)

    # Of those, the ones written once when training ends rather than on the periodic
    # interval. Subclasses that add such a type widen this too.
    FINAL_ONLY_SAVE_TYPES = ()

    def __attrs_post_init__(self):
        self._validate_save_type()
        self.processed_tokens = self.training_state["processed_tokens"]
        # None from a checkpoint older than the FLOPs axis; filled on first update.
        self.processed_flops = self.training_state.get("processed_flops")
        self.start_step = self.training_state["next_step"]
        self.device = next(self.model.parameters()).device
        self._moe_layers = [m for m in self.model.modules() if isinstance(m, MoE)]

        # Every run ends with final_ce; a str is YAML's bare `None`, not a loader.
        if self.eval_dataloader is None or isinstance(self.eval_dataloader, str):
            raise ValueError(
                f"eval_dataloader is {self.eval_dataloader!r}: every run reports "
                "final_ce on it; switch periodic eval off with eval_interval: 0."
            )

        # Not built here. Resuming used to wind this forward by
        # (start_step - 1) // eval_interval * n_eval_steps batches, because one iterator
        # was carried across the whole run and a resumed run had to land where it left
        # off. eval() now restarts the stream on every call -- that restart is what makes
        # the eval set the same samples every time -- so a wound-forward iterator would
        # be discarded unread, after pulling ~10k batches through the tokenizer on a long
        # resume. Do not add the skip back without first removing that restart.
        self.eval_iterator = None
        self.step = self.start_step - 1
        self._last_downstream_eval_step = None
        # Disabled placeholder so calculate_loss (also called from eval) can
        # always reference it; train() swaps in the enabled instance.
        self._timers = LoopTimers(False)
        # Resolved lazily on first use (calculate_loss): the save-type test
        # stubs borrow this post-init without the rest of the class.
        self._forward_loss_fn = None
        self._ce_fn = None

        self.loss_averaged_100 = AveMetric(100, "100/train/loss")
        self.time_diff_averaged_100 = AveDiffMetric(100, "100/time", time.time())

        # the step whose train metrics _log_staged writes next
        self._staged = None

        # MFU accounting (src/core/mfu.py). Wall time between successive
        # _stage_metrics calls covers one full iteration (optimizer step, data
        # fetch, forward+backward), just shifted by half a step -- fine for the
        # steady-state windows the audit averages over. Filled lazily: the
        # sequence length is only known once the first batch arrives.
        self._prev_log_time = None
        self._prev_log_tokens = None
        self._prev_log_flops = None
        self._flops_per_token = None
        self._peak_flops = None
        self._seq_len_for_flops = None

    @property
    def _should_evaluate(self) -> bool:
        return (
            self.eval_interval > 0
            # last step of each interval, same grid as heavy metrics
            and (self.step + 1) % self.eval_interval == 0
            and self.step != 0
        )

    @property
    def _should_log_eval_input(self) -> bool:
        return (self.step + 1) % (self.eval_interval * 100) == 0

    @property
    def _downstream_interval_hit(self) -> bool:
        if self.downstream_evaluator is None:
            return False
        interval = self.downstream_evaluator.eval_interval
        # Last step of each interval, the same grid as eval and checkpoints.
        return interval > 0 and (self.step + 1) % interval == 0 and self.step != 0

    @property
    def _should_run_downstream_eval(self) -> bool:
        # The last step's eval runs in train() after the final checkpoint.
        return self._downstream_interval_hit and self.step < self.n_steps - 1

    @property
    def _should_run_final_downstream_eval(self) -> bool:
        return (
            self.downstream_evaluator is not None
            and (self.downstream_evaluator.final_eval or self._downstream_interval_hit)
            # Not twice at one step: the loop stops early when the data runs out.
            and self._last_downstream_eval_step != self.step
        )

    @property
    def _should_save_checkpoint(self) -> bool:
        return (
            self.checkpoint.save.interval > 0
            # same grid as eval, so the last periodic save is step_{n_steps-1}
            and (self.step + 1) % self.checkpoint.save.interval == 0
            and self.step != 0
            and self.checkpoint.save.path is not None
        )

    @property
    def _should_save_final_checkpoint(self) -> bool:
        return (
            not self._should_save_checkpoint  # checkpoint was already saved
            and self.step >= self.n_steps - 1
            and self.checkpoint.save.path is not None
        )

    def _batches_from_start_step(self):
        """Training batches, fast-forwarded past the steps a previous run already took.

        The datasets are deterministic iterables that reseed in __iter__ (see
        AbstractDataset), and train() consumes exactly one batch per step. A resumed run
        therefore gets a *fresh* iterator starting at batch 0 and re-trains on data it
        has already seen, while the step counter carries on from the checkpoint.

        That fails quietly in the worst way: the loss after a resume comes out lower,
        not higher, because the model is being shown examples it already learned.

        Skipping start_step batches reproduces the sequence an uninterrupted run would
        have seen. It costs one pass over the skipped batches, which is the price of a
        dataset that cannot seek.
        """
        if self.batch_size_warmup is not None:
            return self._warmup_batches()
        if not self.start_step:
            return self.train_dataloader
        # A token-superposition step took bag_size batches, every other step one.
        skip = sum(self._bag_size(step) for step in range(self.start_step))
        logger.info(
            f"Resuming at step {self.start_step}: skipping {skip} batches so the run "
            "does not repeat data it has already trained on."
        )
        return itertools.islice(self.train_dataloader, skip, None)

    def _warmup_split(self, step):
        """How many steps share one loader batch at `step`: final/stage batch size, 1 after warmup."""
        warmup = self.batch_size_warmup
        stage_end = 0
        for batch_size, steps in zip(warmup.batch_sizes, warmup.steps):
            stage_end += steps
            if step < stage_end:
                return warmup.final_batch_size // batch_size
        return 1

    def _warmup_batches(self):
        """Batches under batch size warmup, from start_step on.

        A warmup step is a 1/split slice of a loader batch, so the data order is the
        one a run without warmup sees. validate() makes every stage end on a loader
        batch. Resuming replays the slicing from step 0.
        """
        step = 0
        for batch in self.train_dataloader:
            split = self._warmup_split(step)
            assert (
                len(batch) % split == 0
            ), f"{len(batch)} rows can't make {split} steps"
            for piece in batch.chunk(split):
                if step >= self.start_step:
                    yield piece
                step += 1

    def _kernel_profile_tick(self, step):
        """Open torch.profiler at step 12, close and dump it at step 14, so
        exactly two steady-state steps (12-13) are covered, warmup and the
        compile steps excluded. One `kprof_us:` line per kernel."""
        if not self.kernel_profile:
            return
        if step == 12:
            # CPU activity is on so the dump carries the operator tree as well
            # as raw kernels: aten ops and autograd nodes name themselves, and
            # the `section:` ranges LoopTimers opens give exact forward/backward
            # attribution of GPU time. Without it only bare kernel names exist,
            # which cannot be split by pass.
            activities = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            self._kprof = torch.profiler.profile(activities=activities)
            self._kprof.__enter__()
        elif step == 14 and getattr(self, "_kprof", None) is not None:
            self._kprof.__exit__(None, None, None)
            # Every rank profiles (the context manager is cheap and symmetric),
            # but only rank 0 prints. The lines carry no rank of their own and
            # all ranks share one job log, so N ranks printing would interleave
            # into a stream no aggregator could split -- and scripts/kprof_agg.py
            # would read N x every kernel's time.
            if int(os.environ.get("RANK", 0)) == 0:
                cpu_rows = []
                for ka in self._kprof.key_averages():
                    # With CPU activity recorded, key_averages() holds both the
                    # operators and the kernels they launch, and an operator can
                    # carry device time of its own. Emitting both into kprof_us
                    # would double-count every GEMM (aten::mm alongside nvjet)
                    # and every collective (nccl:_all_gather_base alongside
                    # ncclDevKernel), so the kernel stream is restricted to
                    # CUDA-side entries and the operators go to kprof_op below.
                    is_kernel = "CUDA" in str(getattr(ka, "device_type", ""))
                    self_us = getattr(ka, "self_device_time_total", 0) or getattr(
                        ka, "self_cuda_time_total", 0
                    )
                    if is_kernel and self_us > 0:
                        logger.info(
                            f"kprof_us: self_cuda={self_us:.0f} count={ka.count} name={ka.key}"
                        )
                    # Operators and `section:` ranges carry GPU time in their
                    # subtree rather than themselves, so they are reported on
                    # the inclusive total: that is what attributes kernels to a
                    # pass or an op. Emitted separately so kprof_agg.py, which
                    # sums self-time, cannot double-count them.
                    total_us = getattr(ka, "device_time_total", 0) or getattr(
                        ka, "cuda_time_total", 0
                    )
                    if not is_kernel and total_us > 0:
                        logger.info(
                            f"kprof_op: cuda_total={total_us:.0f} self={self_us:.0f} "
                            f"count={ka.count} name={ka.key}"
                        )
                    if not is_kernel:
                        cpu_rows.append(ka)
                # Host time: a `section:` range's self_cpu is Python outside any op (profiler overhead inflates all rows).
                cpu_rows.sort(key=lambda ka: ka.self_cpu_time_total, reverse=True)
                for ka in cpu_rows[:60]:
                    logger.info(
                        f"kprof_cpu: self_cpu={ka.self_cpu_time_total:.0f} "
                        f"cpu_total={ka.cpu_time_total:.0f} count={ka.count} name={ka.key}"
                    )
            self._kprof = None

    def _gc_timing(self, phase, info):
        """gc.callbacks hook: time in cyclic GC goes to the timers line as gc (ms) and gc_full (gen-2 runs)."""
        if phase == "start":
            self._gc_t0 = time.perf_counter()
            return
        host = self._timers._host
        host["gc"] = host.get("gc", 0.0) + (time.perf_counter() - self._gc_t0) * 1e3
        host["gc_full"] = host.get("gc_full", 0.0) + (info["generation"] == 2)

    def train(self):
        self._timers = LoopTimers(self.profile_timers)
        if self.profile_timers and self._gc_timing not in gc.callbacks:
            gc.callbacks.append(self._gc_timing)
        batches = iter(self._batches_from_start_step())
        for step in range(self.start_step, self.n_steps):
            self._kernel_profile_tick(step)
            step_t0 = time.perf_counter()
            bag_size = self._bag_size(step)
            # The host-side wait for the next batch (tokenizer workers,
            # collate, pinning) -- the H2D copy itself is timed as data_h2d
            # inside calculate_loss.
            with self._timers.host("data_fetch"):
                try:
                    rows = [next(batches) for _ in range(bag_size)]
                except StopIteration:
                    break
                batch = rows[0] if bag_size == 1 else self._splice_rows(rows)
            self.step = step
            self.metric_logger.set_step(step)
            self.metric_logger.set_tokens(self.processed_tokens)
            self.metric_logger.set_flops(self.processed_flops or 0)
            self.model.train()
            # The model sees (batch width / bag_size) - 1 positions (the shift for
            # targets); that is the sequence length the FLOPs count must use.
            self._seq_len_for_flops = batch.shape[-1] // bag_size - 1
            n_chunks = self.gradient_accumulation_steps
            warmup_batch_size = None
            if self.batch_size_warmup is not None:
                split = self._warmup_split(step)
                final_batch_size = self.batch_size_warmup.final_batch_size
                warmup_batch_size = final_batch_size // split
                # The full batch's micro-batch, in fewer chunks; one chunk below it.
                n_chunks = max(1, n_chunks // split)
                # Warmup's batch sizes made compiled graphs dynamic; recompile them static.
                if step == sum(self.batch_size_warmup.steps):
                    torch._dynamo.reset()
            loss_metrics = self.calculate_loss(batch, n_chunks, bag_size)

            with self._timers.gpu("clip"):
                grad_norm = self.clip_gradient()

            # The previous step's metrics: its kernels are done and this step's are queued, so the GPU never drains.
            with self._timers.host("log"):
                self._log_staged()

            with self._timers.gpu("optim"):
                self._update_expert_biases()
                with self._rewarmed_lr(step):
                    self.optimizer.step()
                self.optimizer.zero_grad()

            with self._timers.host("log"):
                self._stage_metrics(
                    loss_metrics, grad_norm, bag_size, warmup_batch_size
                )
                if self._log_step_now:
                    self._log_staged()
            self.scheduler.step()

            if self.profile_timers:
                sections = self._timers.read()  # synchronizes
                step_total = (time.perf_counter() - step_t0) * 1e3
                parts = " ".join(
                    f"{name}={sections.get(name, 0.0):.1f}"
                    for name in (
                        "data_fetch",
                        "data_h2d",
                        "forward",
                        "backward",
                        "clip",
                        "optim",
                        "log",
                    )
                )
                # Tagged with the rank: all ranks share one job log, and on
                # multi-GPU the spread between ranks is the straggler signal,
                # so these are worth keeping per rank rather than silencing.
                logger.info(
                    f"timers_ms: rank={int(os.environ.get('RANK', 0))} "
                    f"step={step} {parts} step_total={step_total:.1f} "
                    f"gc={sections.get('gc', 0.0):.1f} gc_full={sections.get('gc_full', 0.0):.0f}"
                )

            if self._should_save_checkpoint:
                self.save_checkpoint()

            if self._should_evaluate:
                self.eval()

            # After the save above, so a same-step lm-eval crash can't cost the checkpoint.
            if self._should_run_downstream_eval:
                self.downstream_eval()

            self.metric_logger.flush()

        # A step is still staged when the data ran out before n_steps.
        self._log_staged()
        if torch.cuda.is_available():
            peak_gib = torch.cuda.max_memory_allocated(self.device) / 2**30
            self.metric_logger.log("train/max_memory_gib", peak_gib)
            logger.info(f"Peak CUDA memory: {peak_gib:.2f} GiB")

        self.final_eval()

        if self._should_save_final_checkpoint:
            self.save_final_checkpoint()

        # Last, so an lm-eval crash can't cost the final checkpoint.
        if self._should_run_final_downstream_eval:
            self.downstream_eval()
            self.metric_logger.flush()

    def downstream_eval(self):
        """Score the lm-eval benchmarks at the current step without disturbing training."""
        t0 = time.perf_counter()
        # simple_evaluate reseeds every global RNG.
        with preserved_rng_state(self.device):
            self.downstream_evaluator.eval()
        wall_time = time.perf_counter() - t0
        self.model.train()
        # Otherwise the next step's step_time and MFU would include the eval.
        self._prev_log_time = None
        self._last_downstream_eval_step = self.step
        logger.info(f"Downstream eval at step {self.step} took {wall_time:.1f} s")
        self.metric_logger.log("eval/downstream_wall_time_s", wall_time)

    def final_eval(self):
        """Score the held-out set once, after training, and log it as `final_ce`.

        The periodic eval reads `n_eval_steps` batches so it stays cheap enough to run
        during training. This one reads the whole held-out set, which
        `_dataset/fineweb.yaml` pins to 8192 samples of 2048 tokens -- the same samples
        for every run, so the number is comparable across them.

        It runs before the final checkpoint on purpose. A subclass's final save may
        consume the model -- rewriting its parameters, or dropping them off rank 0 --
        so a score taken afterwards would be of whatever the save left behind.
        """
        dataset = getattr(self.eval_dataloader, "dataset", None)
        max_samples = getattr(dataset, "max_samples", None)
        batches = iter(self.eval_dataloader)
        if max_samples is None:
            # An uncapped eval stream never ends, so read the periodic eval's budget
            # rather than hang. Set max_samples on the eval dataset for a fixed set.
            logger.warning(
                "Eval dataset has no max_samples, so the stream is endless; "
                f"final_ce will cover {self.n_eval_steps} batches instead of a fixed set."
            )
            batches = itertools.islice(batches, self.n_eval_steps)

        self.model.eval()
        saved_step = self.metric_logger.step
        self.metric_logger.set_step(None)  # disables heavy logging, as in eval()
        # Accumulate a weighted sum and a count rather than a list of batch means. The
        # last batch of a fixed-size set is usually short, and with world_size_independent
        # the ranks get within one sample of each other but not exactly the same number,
        # so a mean of means is weighted wrong on both counts.
        loss_sum = torch.zeros((), device=self.device, dtype=torch.float64)
        n_tokens = torch.zeros((), device=self.device, dtype=torch.float64)
        n_samples = torch.zeros((), device=self.device, dtype=torch.float64)
        with torch.no_grad():
            for batch in batches:
                batch_loss, batch_tokens = self._final_eval_ce_sum(
                    batch.to(self.device)
                )
                loss_sum += batch_loss
                n_tokens += batch_tokens
                n_samples += batch.shape[0]
                self.metric_logger.flush_accumulated_metrics()
        self.metric_logger.set_step(saved_step)

        # One reduction, after the loop. Reducing inside it would deadlock the moment
        # two ranks got a different number of batches, which a fixed-size set split
        # across ranks can easily produce.
        if dist.is_initialized():
            dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(n_tokens, op=dist.ReduceOp.SUM)
            dist.all_reduce(n_samples, op=dist.ReduceOp.SUM)

        if n_samples.item() == 0:
            logger.warning("Final eval produced no batches; not logging final_ce.")
            return

        final_ce = (loss_sum / n_tokens).item()
        logger.info(f"final_ce over {int(n_samples.item())} samples: {final_ce}")
        self.metric_logger.log("final_ce", final_ce)
        self.metric_logger.flush()

    def _final_eval_ce_sum(self, batch):
        """Summed fp32 cross-entropy over the target tokens of `batch`, and their count.

        Not calculate_loss: under FSDP2 the logits are bf16, so its per-batch mean is a
        bf16 scalar. Here only the logits are bf16; the softmax and the sums are not.
        """
        loss_sum = torch.zeros((), device=self.device, dtype=torch.float64)
        n_tokens = 0
        # Training's micro-batches, so the forward fits wherever training did.
        for chunk in batch.chunk(self.gradient_accumulation_steps):
            input_ids, target_ids = self._preprocess_input(chunk)
            with self._forward_ctx():
                logits = self.model(input_ids).flatten(0, -2)
            targets = target_ids.reshape(-1).long()
            for rows, row_targets in zip(
                logits.split(FINAL_CE_ROWS), targets.split(FINAL_CE_ROWS)
            ):
                row_loss = F.cross_entropy(rows.float(), row_targets, reduction="sum")
                loss_sum += row_loss.double()
            n_tokens += targets.numel()
        return loss_sum, n_tokens

    def save_final_checkpoint(self):
        """Write the checkpoint that is produced once, when training ends.

        Subclasses that widen SUPPORTED_SAVE_TYPES override this to handle the type they
        added, and defer to super() for the rest.
        """
        if self.checkpoint.save.type == "nano":
            self.save_checkpoint()
        else:
            raise ValueError(
                f"No final-checkpoint writer for save.type="
                f"'{self.checkpoint.save.type}' in {type(self).__name__}."
            )

    def _preprocess_input(self, batch):  # TODO test it
        input_ids = batch[:, :-1].contiguous()
        target_ids = batch[:, 1:].contiguous()

        return input_ids, target_ids

    def _bag_size(self, step) -> int:
        """Tokens per model position: bag_size for the first `steps` steps, then 1."""
        if step >= self.token_superposition["steps"]:
            return 1
        return self.token_superposition["bag_size"]

    def _rewarmup_factor(self, step) -> float:
        """LR multiplier after the switch: linear up to 1 over rewarmup_steps."""
        since_switch = step - self.token_superposition["steps"]
        rewarmup = self.token_superposition["rewarmup_steps"]
        if since_switch < 0 or since_switch >= rewarmup:
            return 1.0
        return (since_switch + 1) / rewarmup

    @contextmanager
    def _rewarmed_lr(self, step):
        """Scale the LR for this optimizer step only; the scheduler never sees it."""
        factor = self._rewarmup_factor(step)
        if factor == 1.0:
            yield
            return
        scheduled = [group["lr"] for group in self.optimizer.param_groups]
        for group in self.optimizer.param_groups:
            group["lr"] *= factor
        try:
            yield
        finally:
            for group, lr in zip(self.optimizer.param_groups, scheduled):
                group["lr"] = lr

    @staticmethod
    def _splice_rows(rows):
        """Concatenate loader batches along the sequence; re-pin for an async H2D."""
        spliced = torch.cat(rows, dim=1)
        return spliced.pin_memory() if rows[0].is_pinned() else spliced

    @staticmethod
    def _preprocess_bags(batch, bag_size):
        """Input j is bag j (tokens j*s .. j*s+s-1), target bag j+1; [rows, pos, s]."""
        rows, width = batch.shape
        positions = width // bag_size - 1
        input_ids = batch[:, : positions * bag_size].reshape(rows, positions, bag_size)
        target_ids = batch[:, bag_size:].reshape(rows, positions, bag_size)
        return input_ids, target_ids

    def _forward_ctx(self):
        if self.autocast_bf16:
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _forward_loss(self, input_ids, target_ids):
        """Model forward + cross-entropy as one function, so compile_loss can
        trace them into a single graph. With the loss outside the compiled
        model (nanoGPT keeps it inside), the logits -- batch x seq x vocab,
        the largest activation there is -- cross the graph boundary every
        micro-step and pay an eager fp32 log-softmax plus bf16<->fp32
        boundary casts; the kernel profile measured that at ~500 ms/step at
        h20 (training_efficiency.md Part 4.2)."""
        predicted_ids = self.model(input_ids)

        # Tensors should be on the same device for loss calculation #TODO check
        target_ids = target_ids.to(predicted_ids.device)

        if target_ids.dim() == 3:
            return self._bag_cross_entropy(predicted_ids, target_ids)

        if self._ce_fn is None:
            # Lazily, like _forward_loss_fn above: the save-type test stubs
            # borrow __attrs_post_init__ without the rest of the class.
            self._ce_fn = (
                torch.compile(type(self)._cross_entropy_fp32)
                if self.compile_ce
                else type(self)._cross_entropy
            )
        return self._ce_fn(predicted_ids, target_ids)

    @staticmethod
    def _cross_entropy(predicted_ids, target_ids):
        """Cross-entropy alone, compilable without tracing the model.

        Split out so `compile_ce` can fuse the log-softmax, the NLL and the
        bf16<->fp32 casts over the logits -- the largest activation in the step
        -- while the model keeps whatever compile scope it was given. Under
        FSDP2 that distinction matters: `compile_loss` traces `self.model`,
        so it is whole-model compile and has to survive the all-gather hooks,
        whereas this does not touch the model at all
        (documents/notes/multigpu_compile_scope_plan.md, R2).
        """
        mask_loss = F.cross_entropy(
            predicted_ids.flatten(0, -2),
            target_ids.reshape(-1).long(),
            reduction="none",
        )
        return mask_loss.mean()

    @staticmethod
    def _cross_entropy_fp32(predicted_ids, target_ids):
        """Cross-entropy on fp32 logits, as torchtitan's compiled loss; compiled, the cast fuses into the softmax."""
        return Trainer._cross_entropy(predicted_ids.float(), target_ids)

    @staticmethod
    def _bag_cross_entropy(predicted_ids, target_ids):
        """Eq. 3 of arXiv 2605.06546: mean CE of a position against each next-bag token.

        One log_softmax serves the whole bag; s F.cross_entropy calls would each keep
        a logits-sized buffer for backward.
        """
        log_probs = F.log_softmax(predicted_ids, dim=-1)
        return -log_probs.gather(-1, target_ids.long()).mean()

    def _fsdp2_reshard_once_per_step(self) -> bool:
        """fsdp2.reshard_once_per_step: all-gather params and reduce grads once per step, not every micro-step."""
        fsdp2 = (self.distributed or {}).get("fsdp2") or {}
        return isinstance(self.model, FSDPModule) and bool(
            fsdp2.get("reshard_once_per_step", False)
        )

    def calculate_loss(
        self, batch, n_chunks: Optional[int] = None, bag_size: int = 1
    ) -> LossMetrics:
        # None: gradient_accumulation_steps; train() passes its own under batch size warmup.
        if n_chunks is None:
            n_chunks = self.gradient_accumulation_steps
        if self._forward_loss_fn is None:
            self._forward_loss_fn = (
                torch.compile(self._forward_loss)
                if self.compile_loss
                else self._forward_loss
            )

        def _hack_for_python_garbage_collection(input_ids, target_ids):
            """we want to have no reference to model output while backpropagating to allow torch to free memory,
            so we wrap loss calculation in a function"""
            with self._forward_ctx():
                reported_loss = self._forward_loss_fn(input_ids, target_ids)
            loss = reported_loss
            if self.model.training and self._moe_layers:
                # train/loss stays pure CE, comparable to eval/loss
                loss = loss + sum(m.aux_loss for m in self._moe_layers)
            reported_loss = reported_loss / n_chunks
            loss = loss / n_chunks
            return loss, reported_loss

        chunks = batch.chunk(n_chunks)

        def _to_device(chunk):
            # chunk() along dim 0 of the loader's pinned, contiguous batch
            # yields contiguous pinned views, so this copy is genuinely
            # asynchronous -- the Python thread moves on to launch kernels
            # instead of stalling until the copy lands. The input/target
            # slicing then happens on the device.
            with self._timers.gpu("data_h2d"):
                return chunk.to(self.device, non_blocking=True)

        total_losses = []
        reported_losses = []
        moe_step_stats = []
        once_per_step = self.model.training and self._fsdp2_reshard_once_per_step()
        in_flight = _to_device(chunks[0])
        for i in range(len(chunks)):
            if bag_size == 1:
                input_ids, target_ids = self._preprocess_input(in_flight)
            else:
                input_ids, target_ids = self._preprocess_bags(in_flight, bag_size)
            if self.model.training:
                self._update_processed_tokens(input_ids, bag_size)
            if once_per_step:
                # unsharded grads accumulate in fp32 (reduce_dtype) until the last micro-step syncs
                last = i == len(chunks) - 1
                self.model.set_requires_gradient_sync(last)
                self.model.set_reshard_after_backward(last)

            with self._timers.gpu("forward"):
                loss, reported_loss = _hack_for_python_garbage_collection(
                    input_ids, target_ids
                )
            if self.model.training:
                with self._timers.gpu("backward"):
                    loss.backward()
            # The next chunk's H2D copy goes out while this chunk's kernels
            # are still executing, not at the top of the next iteration.
            if i + 1 < len(chunks):
                in_flight = _to_device(chunks[i + 1])
            total_losses.append(loss.detach())
            reported_losses.append(reported_loss.detach())
            if self.model.training and self._moe_layers:
                moe_step_stats.append(
                    torch.stack([m.stats for m in self._moe_layers]).mean(0)
                )

        # gloo backend supports only sum reduce operation, therfore we first divide by world size and then sum
        avg_total_loss = torch.stack(total_losses).sum()
        avg_reported_loss = torch.stack(reported_losses).sum()
        if dist.is_initialized():
            dist.all_reduce(avg_total_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(avg_reported_loss, op=dist.ReduceOp.SUM)

        world_size = float(os.environ["WORLD_SIZE"])
        moe_stats = None
        if moe_step_stats:
            moe_stats = torch.stack(moe_step_stats).mean(0)
            if dist.is_initialized():
                dist.all_reduce(moe_stats, op=dist.ReduceOp.SUM)
            moe_stats = moe_stats / world_size
        return LossMetrics(
            total_loss=avg_total_loss / world_size,
            reported_loss=avg_reported_loss / world_size,
            moe_stats=moe_stats,
        )

    def eval(self):
        self.model.eval()
        saved_step = self.step
        self.metric_logger.set_step(None)  # disables heavy logging
        losses = []
        eval_fingerprint = []
        # Restart the eval stream every time. The iterator used to be created once and
        # carried forward, so each evaluation scored whatever came next rather than the
        # same held-out samples -- eval loss then moved between evaluations partly
        # because the data moved, which is not what an eval number is for. The dataset
        # reseeds in __iter__, so a fresh iterator replays the same samples in the same
        # order.
        self.eval_iterator = iter(self.eval_dataloader)
        with torch.no_grad():
            for _ in range(self.n_eval_steps):
                batch = next(self.eval_iterator)
                batch_fingerprint = create_batch_fingerprint(batch)
                eval_fingerprint.extend(batch_fingerprint)
                batch = batch.to(self.device)
                loss_metrics = self.calculate_loss(batch)
                losses.append(loss_metrics.reported_loss.detach())
                self.metric_logger.flush_accumulated_metrics()
            avg_loss = torch.stack(losses).mean()
            self.metric_logger.log("eval/loss", avg_loss.item())

        if self._should_log_eval_input:
            self.metric_logger.log("eval/batch", str(eval_fingerprint))

        self.step = saved_step  # Restore step
        self.metric_logger.set_step(saved_step)

    def clip_gradient(self):
        if self.gradient_clipping is not None:
            if isinstance(self.model, FSDP):
                return self.model.clip_grad_norm_(self.gradient_clipping)
            else:
                # Plain clip_grad_norm_ on FSDP2 DTensor sharded grads only computes
                # the local shard norm without cross-rank reduction, underestimating
                # the global norm by ~sqrt(world_size). Compute it correctly, and in
                # a handful of multi-tensor kernels rather than one norm launch per
                # parameter (~150 serial launches per step on an h16).
                params = [p for p in self.model.parameters() if p.grad is not None]
                local_grads = [
                    p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
                    for p in params
                ]
                local_norm_sq = (
                    torch.nn.utils.get_total_norm(local_grads, 2.0).float() ** 2
                )
                if dist.is_initialized():
                    dist.all_reduce(local_norm_sq, op=dist.ReduceOp.SUM)
                total_norm = local_norm_sq.sqrt()
                torch.nn.utils.clip_grads_with_norm_(
                    params, self.gradient_clipping, total_norm
                )
                return total_norm

    def _update_expert_biases(self):
        """Aux-loss-free MoE balancing: every layer's step load in one all-reduce, then its bias step."""
        layers = [m for m in self._moe_layers if m.expert_bias_update_rate > 0]
        if not layers:
            return
        loads = torch.stack([m.expert_load for m in layers])
        if dist.is_initialized():
            dist.all_reduce(loads, op=dist.ReduceOp.SUM)
        for layer, load in zip(layers, loads):
            layer.update_expert_bias(load)

    def _update_processed_tokens(self, batch, bag_size):
        if self._flops_per_token is None:
            self._flops_per_token = model_flops_per_token(
                self.model, self._seq_len_for_flops
            )
        if self.processed_flops is None:
            # Pre-FLOPs-axis checkpoint: its tokens count as plain positions.
            self.processed_flops = self.processed_tokens * self._flops_per_token
        world_size = int(os.environ["WORLD_SIZE"])
        self.processed_tokens += batch.numel() * world_size
        # A bag of bag_size tokens is one position, so it costs one token's FLOPs.
        positions = batch.numel() // bag_size * world_size
        self.processed_flops += positions * self._flops_per_token

    @property
    def _log_step_now(self) -> bool:
        """Steps that log heavy metrics, save, evaluate or end the run write their train metrics at once."""
        return (
            self.metric_logger.heavy_metrics_this_step
            or self.step == self.n_steps - 1
            or self._should_save_checkpoint
            or self._should_evaluate
            or self._should_run_downstream_eval
        )

    def _stage_metrics(
        self, loss_metrics: LossMetrics, grad_norm, bag_size, batch_size
    ):
        """Start this step's scalars on their way to the host; _log_staged logs them, usually a step later."""

        def to_host(tensor):
            return (
                None if tensor is None else tensor.detach().to("cpu", non_blocking=True)
            )

        loss = loss_metrics.reported_loss
        self._staged = StagedMetrics(
            step=self.step,
            tokens=self.processed_tokens,
            flops=self.processed_flops,
            lr=self.scheduler.get_last_lr()[0] * self._rewarmup_factor(self.step),
            bag_size=bag_size,
            batch_size=batch_size,
            loss=to_host(loss),
            grad_norm=to_host(grad_norm),
            moe_stats=to_host(loss_metrics.moe_stats),
            ready=torch.cuda.Event() if loss.is_cuda else None,
        )
        if self._staged.ready is not None:
            self._staged.ready.record()
        # Clocks and counters only, so they log at this step without waiting for its kernels.
        self.metric_logger.set_tokens(self.processed_tokens)
        self.metric_logger.set_flops(self.processed_flops)
        self.time_diff_averaged_100.log(self.metric_logger, time.time())
        self._log_throughput()

    def _log_staged(self):
        """Log the staged step's train metrics under its own step, tokens and FLOPs, as one W&B row."""
        staged, self._staged = self._staged, None
        if staged is None:
            return
        if staged.ready is not None:
            staged.ready.synchronize()
        ml = self.metric_logger
        current = (ml.step, ml.tokens, ml.flops)
        ml.set_step(staged.step)
        ml.set_tokens(staged.tokens)
        ml.set_flops(staged.flops)
        if staged.batch_size is not None:
            ml.log("train/batch_size", staged.batch_size)
        # Bag loss floors at log(bag_size): own key, kept out of the 100-step average.
        loss = staged.loss.item()
        ml.log("train/loss" if staged.bag_size == 1 else "train/bag_loss", loss)
        ml.log("train/lr", staged.lr)
        if staged.grad_norm is not None:
            ml.log("train/grad_norm", staged.grad_norm.item())
        if staged.moe_stats is not None:
            for name, value in zip(MoE.STAT_NAMES, staged.moe_stats.tolist()):
                ml.log(f"train/moe_{name}", value)
        if staged.bag_size == 1:
            self.loss_averaged_100.log(ml, loss)
        ml.flush_accumulated_metrics()
        ml.flush()
        ml.set_step(current[0])
        ml.set_tokens(current[1])
        ml.set_flops(current[2])

    def _log_throughput(self):
        """step_time, tokens/s and (on a known GPU) MFU, once per step.

        Pure observation: reads clocks and counters, touches no tensor, so a run
        with and without it is bit-identical. The first step logs nothing -- there
        is no previous timestamp to diff against.
        """
        now = time.time()
        if self._prev_log_time is not None:
            step_time = now - self._prev_log_time
            tokens = self.processed_tokens - self._prev_log_tokens
            if step_time > 0 and tokens > 0:
                tokens_per_s = tokens / step_time
                self.metric_logger.log("train/step_time", step_time)
                self.metric_logger.log("train/tokens_per_s", tokens_per_s)
                if self._peak_flops is None and torch.cuda.is_available():
                    device_name = torch.cuda.get_device_name(self.device)
                    # processed_tokens counts GLOBAL tokens (every rank's), so the
                    # denominator must be the GLOBAL peak -- one GPU's peak times
                    # the world size. Dividing global throughput by a single
                    # device's peak reports world_size x the true utilization,
                    # which was invisible while every measured run was world_size 1.
                    world_size = int(os.environ.get("WORLD_SIZE", 1))
                    per_gpu_peak = peak_flops_bf16(device_name)
                    # 0.0, not None, for an unknown GPU: looked up once, no MFU logged.
                    self._peak_flops = (per_gpu_peak or 0.0) * world_size
                    logger.info(
                        f"MFU accounting: {device_name} x{world_size}, "
                        f"{self._flops_per_token / 1e9:.3f} GFLOPs/token at "
                        f"seq_len {self._seq_len_for_flops}, peak "
                        f"{self._peak_flops and self._peak_flops / 1e12} TFLOP/s "
                        f"({per_gpu_peak and per_gpu_peak / 1e12} per GPU)"
                    )
                if self._peak_flops:
                    # FLOPs, not tokens: a bag step reads bag_size tokens per position.
                    flops = self.processed_flops - self._prev_log_flops
                    self.metric_logger.log(
                        "train/mfu", flops / step_time / self._peak_flops
                    )
        self._prev_log_time = now
        self._prev_log_tokens = self.processed_tokens
        self._prev_log_flops = self.processed_flops

    def _validate_save_type(self):
        """Reject a checkpoint save.type this trainer cannot write, before training starts.

        Without this the run trains to completion and only then discovers it has nowhere
        to save to, which on a multi-hour job means losing the whole run.
        """
        save_type = None
        if self.checkpoint is not None and "save" in self.checkpoint:
            save_type = self.checkpoint.save.get("type")

        if save_type is None or save_type in self.SUPPORTED_SAVE_TYPES:
            return

        raise ValueError(
            f"Unknown checkpoint save.type='{save_type}'. {type(self).__name__} supports: "
            f"{', '.join(self.SUPPORTED_SAVE_TYPES)}."
        )

    def save_checkpoint(self):
        save_type = self.checkpoint.save.type  # see SUPPORTED_SAVE_TYPES
        checkpoint_folder = step_checkpoint_path(self.checkpoint.save.path, self.step)

        # Fail before writing anything rather than part-writing a checkpoint.
        self._validate_save_type()

        if save_type in self.FINAL_ONLY_SAVE_TYPES:
            # These are written once, when training ends, by train(). Reaching here means
            # periodic checkpointing was switched on for them, which used to write the
            # training state and no model at all -- a checkpoint interval that silently
            # produced nothing.
            raise NotImplementedError(
                f"Periodic checkpointing is not implemented for save.type='{save_type}', "
                "which is written once when training ends. Set "
                "checkpoint.save.interval: -1, or use save.type='nano' if you need "
                "intermediate checkpoints."
            )

        if save_type == "nano":
            # FSDP2 by class, not by the generated class's __module__, which torch 2.11 changed
            if isinstance(self.model, (FSDP, FSDPModule)):
                # Sharded save
                state_dict = {
                    "app": TrainingState(self.model, self.optimizer, self.scheduler)
                }
                dcp.save(state_dict, checkpoint_id=checkpoint_folder)
                logger.info(f"Saved sharded model checkpoint in {checkpoint_folder}")
            else:
                # Non-sharded save
                if os.environ["RANK"] == "0":
                    os.makedirs(checkpoint_folder, exist_ok=True)
                    checkpoint_path = f"{checkpoint_folder}/{self.checkpoint.save.model_checkpoint_filename}"
                    state_to_save = {
                        "model": self.model.state_dict(),
                        "optim": self.optimizer.state_dict(),
                        "scheduler": self.scheduler.state_dict(),
                    }
                    torch.save(state_to_save, checkpoint_path)
                    logger.info(
                        f"Saved non-sharded model checkpoint in '{checkpoint_path}'"
                    )

        if os.environ["RANK"] == "0":
            save_training_state(
                save_config=self.checkpoint.save,
                step=self.step,
                processed_tokens=self.processed_tokens,
                processed_flops=self.processed_flops,
                metric_logger=self.metric_logger,
            )
