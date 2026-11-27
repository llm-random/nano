# AME inference analysis: plan

**Status: decisions settled 2026-11-27 (Maciej), including the second format (resume checkpoints).
P0 is being built on branch `ame_export` (worktree `~/code/nano-ame-export`). Steps 1-10 are done (step 5 waits for a LEM GPU); see
[Records](#records). W&B rewind turned out to be unavailable, so R3 waits for Maciej's decision.** P0 covers the two checkpoint formats,
the converter, continuation after a failure, and the training-side changes, and has a step-by-step
[implementation plan](#implementation-plan-p0). The evaluation phases P1–P3 are
[scoped](#later-the-evaluation-phases); each gets its own detailed plan once P0 is done.

**Goal of the whole effort:** measure what AME costs and what it loses at inference against dense:
- wall-clock time, for prefill and decode;
- standard benchmarks;
- evals aimed at what AME's attention can and cannot do.

**P0** makes that possible. It gives every run an analysis-ready export, and it lets a long training run survive a failure: a later job continues from its last checkpoint, W&B included.

**Background:**
- What AME is: [ame_implementation.md](ame_implementation.md).
- The FLOPs cost model: [../concepts/ame-model.md](../concepts/ame-model.md).
- Why decode speed is the open question: [long-context-attention.md](long-context-attention.md).
- The baselines being trained: [standard_baselines_report.md](standard_baselines_report.md).

## Decisions (Maciej, 2026-11-27)

| Question | Decision |
|---|---|
| The 10 v3/v4 baseline jobs | Untouched. Another session owns them. They run frozen code, so nothing built here reaches them; their checkpoints are converted after they finish |
| What eval code reads | One format only, the [export](#format-1-the-export). Eval code never reads a training checkpoint |
| Existing checkpoints | Converted to exports by a separate script, the [converter](#the-converter). It is the only code that knows the old layouts, and it is also how the 10 baselines get exported |
| Second format | [Resume checkpoints](#format-2-the-resume-checkpoint). They are distributed (every GPU writes its own files) and tied to the GPU layout that wrote them. Training writes them as it goes. If something goes wrong, another job reads the newest one and continues; W&B continues from the checkpoint's step and overwrites what was logged after it |
| Intermediate exports (analysis snapshots) | None, as now. The export is written once, at the end |
| Export precision | fp32 |
| Checkpoint storage | DCP on 1 GPU too, replacing `torch.save`. The final checkpoint and the resume checkpoints use one save path |
| Where exports live | In the run's experiment dir (its cemetery clone): `<exp dir>/export/<job id>/<task id>/step_<s>/` |
| Other training-side changes | Config and meta beside every checkpoint; named bank sidecars; `count_token_updates` on in `configs/standard` |
| Where it is built | Branch `ame_export`, in the worktree `~/code/nano-ame-export`, cut from `ame_main`. Merged into `ame_main` on Maciej's OK |

## What exists (2026-11-27)

| | State |
|---|---|
| Models | **The 10 baselines:** dense and AME at h12/h16/h20 on 1 GPU, plus 4-GPU copies at h16/h20. **Test material for the converter**, under `llmrandom_cemetery/<run>/checkpoint/` on LEM: `std_ame_h12_lr8_2026-11-21_16-47-08` (AME, 1 GPU, `torch.save` + one sidecar, 13 GB); `std_dense_h12_lr8_2026-11-21_16-47-23` (2.1 GB); `s2c_ps_h20_lr7.0_2026-11-09_08-50-16` (AME, 4 GPUs, DCP + 4 sidecars, 36 GB) |
| Quality numbers | `final_ce` on the fixed FineWeb holdout, and the W&B curves. No downstream evals |
| Inference cost | FLOPs only (the decode table in `ame-model.md`), assuming the V×V score table is precomputed. Nothing timed |
| Inference code | None. Both models have only the training forward: no KV cache, no token-by-token decoding |
| Eval code | `lm_eval` 0.4.11, `safetensors` 0.7.0, `transformers` 4.56.2 and `wandb` 0.23.1 are in the pixi env (torch 2.7.1). The only evaluator is the PC-era one, `src/core/eval.py` on `main`, and it runs HF models only. Nothing on `ame_main` |
| Resuming today | **Manual:** set `checkpoint.load.path` to a step folder, plus `load.training_state_filename`. **Data:** skipped exactly (`Trainer._batches_from_start_step` re-reads and re-tokenizes `start_step` batches). **W&B:** reopened with `resume="allow"` and the same id. Because `WandbLogger.flush` lets W&B number its rows itself, the continued job's rows are appended after the failed job's rows; the `step` axis jumps back, and the steps between the checkpoint and the failure appear twice. **Not restored:** RNG states, token counts (they restart at zero, with a warning), the 100-step averages. **Periodic checkpoints:** `save.interval` works but is off in `configs/standard` (`interval: -1`) |
| Run provenance | Every experiment dir is a shallow `git clone` of the snapshot branch (`run_exp.py:123`), so `git rev-parse HEAD` inside it gives the commit. The job script `exp.job` sits in that dir, so a job can be resubmitted there |

## Two formats

| | Format 1: the export | Format 2: the resume checkpoint |
|---|---|---|
| Purpose | analysis and evaluation | continuing training after a failure, or extending a run |
| Written | once, at the end of the run (by the trainer), or by the converter from an old checkpoint | every `save.interval` steps, on a clean stop, and at the end (the final one) |
| Layout | one file, full tensors, the plain model's names; independent of the GPU count | distributed: every GPU writes its own files, nothing is gathered; tied to the layout that wrote it |
| Contents | fp32 weights, config, meta, token counts | the complete training state: weights, optimizers, scheduler, banks, RNG, counters, data position, W&B position |
| Read by | `load_export`, the only entry point for eval code | the trainer, when a job continues a run |
| Kept | always | the final one always; periodic ones are rotated (`keep_last`) and removed when the run completes |

## Why the export format

What a checkpoint holds today (`Trainer.save_checkpoint`, `src/core/trainer.py:1252`):

| | 1 GPU (and DDP) | FSDP2 (4 GPUs) |
|---|---|---|
| Backbone weights, AdamW, scheduler (fp32) | one `torch.save` file, `__model_checkpoint_filename.pt`, written by rank 0 | DCP shards |
| AME banks: fp32 masters + their AdamW moments | `memory_parallel_rank0.pt` | `memory_parallel_rank{r}.pt`, one per rank. Each holds a column slice `[vocab, width/mp]` at offset `mp_rank·width/mp` |
| Step, tokens, W&B run id | `__training_state_filename.pt` | same |
| Config, code commit | nowhere; only in W&B and the experiment dir | same |

What gets in the way:
- **The bank sidecars are unnamed and tied to the layout that wrote them.**
  - They are a positional list: `masters[i]` follows `_find_banks`' order, i.e. `model.modules()`, with `q_bank` before `k_bank`.
  - `MemoryParallelController.load_state_dict` refuses any other `world_size` or `mem_parallel_size` (`src/core/memory_parallel.py:625`).
  - So a 4-GPU AME checkpoint cannot be opened on one GPU.
- **The backbone comes in two formats.**
- **Nothing records which config or commit produced a checkpoint.**
- **About 2/3 of the bytes are AdamW moments.**

**The way out is simple.** Without a memory-parallel controller, AME's banks are ordinary `nn.Embedding`s (`q_bank` and `k_bank`, `src/core/ame.py:391`) and sit in the state dict under their own names. So the export is just **the plain model's state dict**.

## Format 1: the export

```
<exp dir>/export/<job id>/<task id>/step_<s>/
  model.safetensors   the plain model's state_dict, full tensors, fp32
  config.yaml         the run's resolved config
  meta.json           provenance, and how the model was trained
  token_counts.pt     only when count_token_updates was on
```

- **Path:**
  - `<exp dir>/export/<job id>/<task id>` is `get_full_checkpoint_path(export_path)`, resolved in the run's working directory. For cluster runs that directory is the experiment dir.
  - `step_<s>` follows the checkpoint convention: `s` is the index of the last completed step. The final export is `step_<n_steps-1>`.
- **Plain model:** `instantiate(config.model, _convert_="all")` with nothing applied: no memory-parallel controller, no FSDP2 or DDP, no compile.
  - The export's keys are exactly that model's `state_dict()` keys, strict both ways.
  - The banks are `….q_bank.weight` and `….k_bank.weight` at full width, taken from the fp32 masters.
  - Persistent buffers are included: AME's `slopes` (`src/core/ame.py:459`) and the shift pins. Non-persistent ones, such as the RoPE tables, are rebuilt by the constructor.
- **Values:** fp32, the masters and the backbone exactly as trained. No shared tensors: safetensors refuses them, and nothing is tied today.
- **Size:** about 1/3 of the checkpoint. AME h12 4.4 GB, h16 about 8 GB, h20 12.7 GB; dense h12 0.7 GB, h20 about 2.3 GB.
- **Atomic:** written to `step_<s>.tmp/` and then renamed, so a half-written export never exists under its final name.
- **`config.yaml`:** the resolved config, as W&B received it (`OmegaConf.to_container(cfg, resolve=True)`).
- **`meta.json`:**

| Key | Content |
|---|---|
| `format`, `format_version` | `"nano-export"`, `1`. The loader refuses anything else |
| `created_by`, `created_at` | `"trainer"` or `"convert_checkpoint"`; ISO time |
| `step`, `n_steps`, `processed_tokens`, `final` | where in training this is |
| `final_ce` | the run's `final_ce` when `final`, else null |
| `wandb` | entity, project, run id |
| `code_commit` | the commit that trained the run (`git rev-parse HEAD` in the experiment dir), or null |
| `training_numerics` | `world_size`, `distributed` (`fsdp2` / `ddp` / null), `mem_parallel_size`, `autocast_bf16`, `bank_compute_dtype` |
| `source` | the checkpoint folder it came from. The converter adds the backbone layout (`torch_save` / `dcp`), the sidecar version (`v1` / `v2` / `none`), any key prefix it stripped, and where the config came from |
| `dtype`, `vocab_size`, `sequence_length`, `tokenizer` | for the eval code |

### The loader

`load_export(folder, device, numerics="as_trained")` in `src/core/export.py` is the only way eval code gets a model:
1. Read `meta.json`. Refuse an unknown `format` or `format_version`.
2. Build the plain model from `config.model` and load `model.safetensors` with `strict=True`. If today's code has drifted from the run's, this fails loudly.
3. Apply `numerics`:
   - `"as_trained"`, the default, mirrors training:
     - An `autocast_bf16` run gets fp32 parameters under `torch.autocast(bf16)`, with the banks cast to `bank_compute_dtype`. The controller's compute copy was bf16, and autocast leaves an embedding gather alone.
     - An FSDP2 run gets every parameter in bf16, as `MixedPrecisionPolicy(param_dtype=bf16)` gave it (`src/core/distributed_training.py:65`).
   - `"fp32"`: everything in fp32, as the reference.
4. Return the model in eval mode, with its config, its meta and the forward context to use.

### The converter

The logic lives in `src/core/export.py` (`convert_checkpoint`); the CLI is `scripts/convert_checkpoint.py --checkpoint <step dir> (--config <yaml> | --wandb <entity/project/id>) [--out <dir>]`.

- **Config:** read from `--config`, or fetched from W&B: `run.config` with W&B's internal `_wandb` keys dropped, and `final_ce` from the run summary. The W&B key comes from the environment, never from argv.
- **Names:** build the plain model on the meta device, then walk `named_modules()` the way `_find_banks` walks `modules()`. That gives the bank names in sidecar order.
- **Backbone:**
  - If `<step dir>/.metadata` exists, it is DCP: load only `app.model.*` into CPU tensors, without a process group.
  - Otherwise it is the legacy `torch.save` file: take its `["model"]`, loaded with `mmap=True`.
  - A leading `module.` (DDP) or `_orig_mod.` is stripped and recorded.
- **Banks:**
  - **v1 sidecars:** group the files by `mp_rank` and take one file per slice (dp replicas are identical). Concatenate `masters[i]` along the columns in `mp_rank` order, and name them from the walk. Check the bank count and every shape.
  - **v2 sidecars ([T2](#training-side-changes)):** by name and column offset.
  - **No sidecars:** either the banks are already in the backbone (AME trained without `mem_parallel_size`), or the model has none (dense).
- **Self-checks, before anything is written:**
  - the key set equals the plain model's;
  - every exported tensor equals its source bitwise;
  - the exported banks, re-split into the sidecar layout, equal the sidecars bitwise.
- **Output:** written through the same `write_export` the trainer uses. The converter never modifies the source.
  - Default `--out`: `<exp dir>/export/<job id>/<task id>/step_<s>`. The experiment dir is found by stripping `<save.path>/<job id>/<task id>/step_<s>` (taking `save.path` from the run's config) off the source path.
  - When the path does not have that shape, `--out` is required.
- **Old configs:** if today's code cannot build an old run's model, the converter stops with the `instantiate` error. Record it here, and ask before adding any config shim.

## Format 2: the resume checkpoint

### On disk

```
<save.path>/<job id>/<task id>/step_<s>/            (step_<s>.tmp/ while it is written)
  .metadata, __<rank>_0.distcp      DCP: backbone weights, AdamW, scheduler, every rank's shard
  memory_parallel_slice{r}of{m}.pt  v2 bank sidecars: masters + AdamW moments, by name and column offset
  resume_state_rank{r}.pt           per rank: RNG states (torch CPU and CUDA, python, numpy)
  trainer_state.pt                  rank 0: step, processed tokens, 100-step average windows, W&B position
  token_counts.pt                   when count_token_updates is on (exists today)
  __training_state_filename.pt      kept, so today's loaders still read it
  config.yaml                       the resolved config
  meta.json                         the manifest, written last
```

- **Distributed:** every rank writes its own files in parallel, and nothing is gathered. Model and optimizer go through DCP (T3), the banks through v2 sidecars (T2): the same files the final checkpoint has.
- **The manifest (`meta.json`):** `{format: "nano-checkpoint", format_version: 2, step, n_steps, processed_tokens, final, final_ce, wandb: {entity, project, run_id, step}, code_commit, config_fingerprint, layout: {world_size, nnodes, distributed, mem_parallel_size}, files: {name: bytes}, job: {id, task}, created_at}`.
- **Tied to the GPU layout:** a continuation is exact only on the same layout. The manifest records the layout, and a mismatch is refused. Because the model and optimizer files are DCP + v2, a deliberate change of GPU count is still possible, with `resume_allow: [layout]`: the run continues correctly, but not bitwise. That opt-in is the only cross-layout path.

### Writing: when, atomically, what is kept

- **When:** every `trainer.checkpoint.save.interval` steps (the existing key), on a [clean stop](#stopping-cleanly-and-continuing), and at the end. The final one is format 2 too: it is resumable, for instance to extend a run.
- **Order inside a step:** the step's metrics are flushed to W&B first, then the checkpoint is written. The checkpoint therefore sits after everything step `s` logged, and the manifest's `wandb.step` is the last W&B row it covers. Today the save comes before `eval()` and `flush()`; the loop is reordered.
- **Atomic:**
  - All ranks write into `step_<s>.tmp/`, then meet at a barrier.
  - Rank 0 then writes `config.yaml` and the manifest, and renames the folder to `step_<s>`. Rename is atomic on Lustre.
  - A folder without a manifest, or still named `.tmp`, is never used. A stale `.tmp` from a failed job is deleted by the next save of the same run.
  - The bank `main_grad` buffers are asserted to be zero at the save: a step boundary, with nothing pending.
- **What is kept:**
  - `trainer.checkpoint.save.keep_last` (default 2) complete periodic checkpoints. An older one is deleted only after a newer one is complete.
  - The final checkpoint is never deleted. Once it and the export are complete, the periodic ones are removed.
  - Deletion touches only `step_*` folders whose manifest carries this run's W&B id and `final: false`.
- **Cost, to be measured in step 17:** the write time per size. At AME h20 on 4 GPUs a checkpoint is about 38 GB, about 9.5 GB per GPU. The interval for `configs/standard` is chosen so that writing costs under 1% of training, about one checkpoint per hour.

### Finding and checking a checkpoint

`trainer.checkpoint.resume` takes three values:
- `auto`: continue from the newest complete checkpoint of this run if there is one, otherwise start fresh.
- A step folder: continue from that one.
- `null` (the default): no continuation. An explicit `checkpoint.load` still works as today, e.g. for a weights-only start.

**`auto`** looks in the experiment dir. For an array task it searches `<save.path>/*/<task id>/step_*`, across job ids, because a resubmitted job gets a new id. Otherwise it searches `<save.path>/step_*`. It takes the highest step whose manifest is complete and whose listed files are all present with their sizes.

**Checks before anything is loaded.** Each is refused, with the differences listed, unless `resume_allow` names it:

| Check | Compared against | Allowed with |
|---|---|---|
| Layout | `world_size`, `nnodes`, `distributed`, `mem_parallel_size` | `resume_allow: [layout]` |
| Code | `code_commit` against `git rev-parse HEAD` | `resume_allow: [code]` |
| Config | `config_fingerprint`: a hash of the resolved config without `trainer.checkpoint.load`, `trainer.checkpoint.resume*`, `infrastructure` and the metric logger | `resume_allow: [<key>, …]` for deliberate changes, e.g. `trainer.n_steps` to extend a run |
| Run | the W&B run id in the manifest is the one this job continues | never |

### What a continuation restores

This is the inventory that "everything else works" is checked against. Each row has a test (steps 13–15).

| State | Today | Format 2 |
|---|---|---|
| Backbone weights, AdamW, scheduler | DCP or `torch.save`, from an explicit `load.path` | DCP (T3), through `TrainingState` |
| Bank masters + AdamW moments | v1 sidecars, same layout only | v2 sidecars (T2) |
| Bank compute copy (bf16) | derived from the master on load | same |
| Step, processed tokens | `__training_state_filename.pt` | the same file, plus the manifest |
| LR schedule (backbone and banks) | scheduler state; `Trainer._bank_lr` follows it | same |
| Data position | exact skip of `start_step` batches, re-read and re-tokenized | same, with the cost measured ([data position](#data-position)) |
| Eval stream | restarted on every eval | same; no state |
| RNG: torch CPU and CUDA, python, numpy, per rank | not saved | `resume_state_rank{r}.pt` |
| Token counts | restart at zero, with a warning | restored from `token_counts.pt` |
| 100-step averages (`100/train/loss`, `100/time`) | restart empty | the windows restored (`100/time` restarts its clock) |
| MFU window | restarts | restarts; wall-clock, so the first window after a continuation is skipped |
| W&B | same id, rows appended after the failed job's | rewound to the checkpoint's row; same id; later rows replaced ([W&B](#wb-continuing-and-overwriting)) |
| W&B `run_env` | overwritten by the new job | `run_env` is the current job; each job is appended to `run_env_history` (job id, task, working dir, slurm log, start step) |
| `torch.compile` caches | rebuilt | rebuilt |
| A run that had already finished | n/a | `start_step == n_steps`: no training. Only what is missing is produced (`final_eval`, the final checkpoint, the export); existing complete ones are left alone |

### W&B: continuing and overwriting

- **One row per training step.** `WandbLogger.flush` calls `self.run.log(self._pending)` with no step today, so W&B's own `_step` counts flushes. It becomes `run.log(..., step=self.step)`, so W&B's `_step` is the training step. The custom axes `step` and `token_count` stay as they are. Several flushes within one step merge into its row. Only rank 0 talks to W&B, as today.
- **Continuing:** rank 0 opens the run with `wandb.init(id=run_id, resume_from=f"{run_id}?_step={k}")`, where `k = min(manifest wandb.step, the run's last committed _step)`. W&B calls this rewinding a run:
  - the run id stays;
  - the history after step `k` is cut off, archived and replaced by what the continuation logs;
  - the summary is recomputed;
  - the config is kept, and `run_env_history` is merged in.

  `resume_from` cannot be combined with `resume=`, and `id`, if given, must equal the rewound run's id. It needs SDK ≥ 0.17.1; the env has 0.23.1. Taking the `min` covers a row that the failed job never committed, since a rewind to a step that does not exist is undocumented.
- **Limits** (from W&B's docs, read 2026-11-27):
  - steps must increase monotonically, which they do;
  - after the rewind point W&B logs only new system metrics;
  - console logs restart with the new segment; each job's slurm log is listed in `run_env_history`;
  - artifacts stay with the segment that made them;
  - W&B notes known performance limits of rewind.
- **Availability is the risk.** W&B lists rewind as a preview on its multi-tenant cloud, and its `init` reference calls it beta. Step 1 probes it on a scratch run in a test project:
  - the id stays;
  - the rows after the rewind point are replaced;
  - the custom axes still work;
  - the summary is recomputed;
  - whether `run.log(step=…)` commits its row at once.

  **If rewind is not available to the team: stop and ask Maciej.** The options are W&B enabling it, or `fork_from` (generally available for paid plans; it creates a new run linked to the old one, so a continued run would have two ids).
- **Never on a real run:** a rewind cuts history off. The probes and tests use only scratch runs.

### Data position

The skip is exact today: an uninterrupted run and a continued one see the same batches, since the order is the same at any GPU count since 2026-11-26. But it costs one re-read and re-tokenize of every skipped batch. At the midpoint of a 50-hour h20 run that could take tens of minutes.

Step 15 measures it. If it is under about 10 minutes at the longest run's midpoint, keep the skip. If it is over, make the position resumable instead: save each dataloader worker's stream position (shard, row, shuffle-buffer contents, packer carry-over, `rng` state) and seek to it. The test is the same either way: the batches after a continuation equal the uninterrupted run's batches. Record which way was taken, with the numbers.

### Stopping cleanly and continuing

- **Before the time limit:**
  - At start, rank 0 reads the job's end time (`SLURM_JOB_END_TIME`, or `squeue -o %e`).
  - Every few steps it broadcasts one flag. When less than `trainer.checkpoint.stop_margin_min` (default 10) is left, all ranks finish the step, save a format-2 checkpoint, and exit 0 with a "stopped for continuation" marker in the log.
- **On SIGTERM or SIGUSR1** (preemption on entropy, `scancel --signal`): the same, at the next step boundary. If the grace period is too short, the newest periodic checkpoint is the fallback.
- **Continuing:**
  - `trainer.checkpoint.requeue: true` makes `exp.job` run `scontrol requeue` for its own array task after a clean stop. The job id stays the same, and `resume: auto` finds the checkpoint.
  - When requeue is not allowed, or after a crash, `scripts/resume_run.py <exp dir> [--task N]` resubmits `exp.job` for that task in the same experiment dir: same code, same config, a new job id that `auto` searches across.
  - Both need `resume: auto` in the run's config.
  - Continuing on another cluster is possible (copy the experiment dir, or the checkpoint plus the same commit) but is not automated.
- **One job per run:**
  - The trainer writes `RUNNING.json` (job id, task, host, start time) into the run's checkpoint folder and removes it at a clean exit.
  - A job that finds it, while that job is still alive in `squeue`, refuses to start. If that job is dead, the file is stale and is taken over.
  - `resume_run.py` refuses when a job of the same run is pending or running.

## Training-side changes

| # | Change | Where |
|---|---|---|
| T1 | **Config and manifest in every checkpoint folder.** `config.yaml` + `meta.json` (the [manifest](#on-disk)), written last. `main.py` passes the resolved config and the commit (`git rev-parse HEAD`) to the trainer as two new fields. The trainer keeps `final_ce` from `final_eval`, which already runs before the final save | `main.py`, `trainer.py` |
| T2 | **Named, layout-independent bank sidecars (v2).** At construction the controller records each bank's name (`ShardedBank.fqn`, from the same walk). One file per column slice, `memory_parallel_slice{r}of{m}.pt`, written by the first replica of that slice: `{format_version: 2, mp_size, world_size, param_groups, banks: {fqn: {width, column_offset, master, exp_avg, exp_avg_sq, step}}}`. The loader reads v2 at any `(world_size, mem_parallel_size)`, slicing masters and moments for its own columns (`mmap=True`). It still reads v1 at the same layout only, as today | `memory_parallel.py`, `checkpointing.py` |
| T3 | **DCP for every `nano` save.** The `torch.save` branch goes, so plain, DDP and FSDP2 models all save through `dcp.save({"app": TrainingState(…)})`. `get_state_dict` gives canonical names: no `module.` and no FSDP prefixes. `load_checkpoint_from_file` dispatches on what is on disk, not on the model's type: `.metadata` means DCP (any model; DCP reshards), anything else means the legacy file (plain models only, as today) | `trainer.py`, `checkpointing.py` |
| T4 | **The final export from the trainer**, when `trainer.checkpoint.save.export_path` is set. It is written after the final checkpoint, never at periodic saves. Under FSDP2 the backbone comes from `get_model_state_dict(full_state_dict=True, cpu_offload=True)`, and the banks are gathered to rank 0 one at a time inside rank 0's memory-parallel group. Rank 0 checks the keys against the plain model (meta device), writes the export and copies the token counts in; then all ranks hit a barrier | `trainer.py`, `memory_parallel.py`, `export.py` |
| R1 | **Format 2 written:** the per-rank resume state, `trainer_state.pt`, the `.tmp` → rename protocol, the flush-then-save order, `keep_last` rotation and the end-of-run cleanup | `trainer.py`, `checkpointing.py` |
| R2 | **Format 2 found and checked:** `trainer.checkpoint.resume` (`auto` / path / null), the completeness check, the layout, code, config and run checks, `resume_allow`, and restoring every row of [the inventory](#what-a-continuation-restores) | `main.py`, `checkpointing.py`, `trainer.py` |
| R3 | **W&B continuation:** `_step` = the training step, the rewind on continuation, `run_env_history` | `metric_loggers.py`, `main.py` |
| R4 | **Data position:** measured; a resumable stream position only if the skip is too slow | `trainer.py`, `datasets.py` |
| R5 | **Clean stop and continuation:** the time-limit stop, the SIGTERM/SIGUSR1 stop, `requeue` in `exp.job`, `scripts/resume_run.py`, `RUNNING.json` | `trainer.py`, `grid_generator/sbatch_builder.py`, `scripts/` |
| T5 | **Standard configs** (`configs/standard/*.yaml`): `count_token_updates: true`; `save.export_path: export`; `resume: auto`; `save.interval` = about 1 h of training per size, from the measured s/step; `keep_last: 2`; `requeue` on if step 17 shows `scontrol requeue` works on LEM and entropy | configs |
| T6 | **Schema** (`src/definitions.py`): `export_path: Optional[str]`, `keep_last: int`, `resume: Optional[str]`, `resume_allow: list[str]`, `stop_margin_min: int`, `requeue: bool`, with defaults in `_checkpoints/none.yaml` that keep today's behavior. `validate()` rejects an `export_path` or `resume` without `save.path`, `keep_last < 1`, and unknown `resume_allow` entries | `src/definitions.py`, configs |

## Implementation plan (P0)

**Goal:** branch `ame_export` holds both formats, the loader, the converter, the holdout check, continuation after a failure, and the training-side changes, all CPU-tested. Real checkpoints are converted, and the new save path and continuation are tested on GPUs.

**Done when:**
- The CPU gate has 0 failed and 0 errors, with no more skips than the baseline (step 1).
- The slow CPU tests have 0 failed, and `black --check` is clean.
- The three validation tables below are filled in.
- This file's status says what was built, at which commit.
- Nothing is pushed, and `ame_main` gained only doc commits.

**Rules:**
- Never change the session's working directory. Reach the worktree by absolute path and `git -C`. Run pytest and black in a subshell: `(cd ~/code/nano-ame-export && ~/code/nano/.pixi/envs/default/bin/python -m pytest …)`.
- This file is edited in `~/code/nano` and committed on `ame_main`, staging only your own hunks, because other sessions commit there too. Then cherry-pick it onto `ame_export`.
- Do not merge `ame_export` into `ame_main`; Maciej OKs the merge. Push nothing.
- The 10 baseline jobs and their experiment dirs are read-only: never cancel, resubmit, continue or edit them. The only write is a converted export into a finished run's `export/` folder.
- W&B: rewinds and resumes only on scratch runs in a test project, never on a real run. The key comes from the environment (stdin), never from argv or files.
- GPU work: small jobs on LEM (exclude `r16-11`) or entropy, about 6 GPU-hours in all.
- `documents/scripts/parity_numerics.py` and `ame_ckpt_readouts.py` read the legacy `torch.save` file directly. They keep working on old checkpoints. Leave them alone; they move to `load_export` when they are next used.
- The decisions above are final. If the code contradicts this plan, or a probe fails, ask Maciej.

### Steps

The converter is built first, for two reasons: the baselines need it as soon as they finish, and building it before the save code changes means its legacy test fixtures come from today's real save code. Format 2 builds on T1–T3.

1. **Set up, record a baseline, probe.**
   - Create the worktree: `git -C ~/code/nano worktree add ~/code/nano-ame-export -b ame_export ame_main`.
   - Symlink the gitignored `~/code/nano/data` and `~/code/nano/data_eval` into it.
   - On the untouched tree, run the CPU gate (`pytest -m "not gpu and not slow and not network"`) and the slow CPU tests (`-m "slow and not gpu and not network"`). Record passed, skipped and failed here.
   - Probe whether torch 2.7.1's `dcp.save` and `dcp.load` work without a process group for a plain model and its AdamW (`TrainingState`, `ModelState`).
   - Probe W&B rewind on a scratch run, checking each point listed under [W&B](#wb-continuing-and-overwriting).
   - Record both results. If rewind is unavailable, stop and ask Maciej before building R3.
2. **`src/core/export.py`:** `plain_model(model_config, device)`, `bank_keys(model)`, `write_export(...)` (atomic, with the strict key and shape check), `read_meta`, and `load_export(...)`. Tests:
   - a tiny AME model and a tiny dense one round-trip: same keys, bitwise tensors, bitwise fp32 logits;
   - an unknown format version is refused, and so is a missing or extra key;
   - the `numerics` modes give the documented dtypes.
3. **Legacy fixtures and the converter.** With today's unchanged save code, produce:
   - a 1-GPU AME checkpoint: `torch.save` + the rank-0 sidecar, `mem_parallel_size: 1`;
   - 4-rank gloo checkpoints at `mp=4` and at `mp=2, dp=2`, with the DDP harness in `tests/test_memory_parallel.py`;
   - a dense checkpoint;
   - an AME checkpoint without `mem_parallel_size`.

   Convert each one; the loaded export's fp32 logits must equal the source model's bitwise. Also test that the self-checks catch a swapped bank pair and a missing sidecar, and that the default `--out` lands in the experiment dir.

   When T2 and T3 change the save code, these fixtures switch to a small legacy writer inside the test (the v1 layout is a few keys), so the converter stays tested against v1.
4. **`scripts/eval_holdout.py --export <dir>`:** the holdout CE, computed like `final_eval`. It uses the export's own eval-dataloader config (the same samples) and the trainer's loss code (`Trainer._cross_entropy`) under the loader's numerics. It prints the result and writes it to `--out`.
5. **Check the converter on real checkpoints, on a GPU,** and fill in [table A](#a-the-converter-on-real-checkpoints-step-5).
   - Convert the three test checkpoints and, once they have finished, the h12 baseline pair. Run `eval_holdout` on each.
   - 1-GPU `autocast_bf16` runs must reproduce the logged `final_ce` within 1e-3. The FSDP2 run must be within 0.01; record the gap.
   - The old runs may predate today's holdout. If so, record which eval set was used.
   - A wrong bank mapping would land far above the logged value, so this also checks the naming.
6. **T1:** the config and the manifest in every checkpoint folder.
7. **T2:** v2 sidecars. Tests on the gloo harness:
   - save at `mp=4`; load at `mp=4`, `2` and `1`, and in a single process; masters and moments must be equal;
   - one more optimizer step after the load must equal the uninterrupted run, in float64 as the existing gates do;
   - v1 loading is unchanged, and the existing tests still pass.
8. **T3:** DCP for every `nano` save, and loading that dispatches on the format. Tests:
   - a single-process CPU run writes DCP, with no `torch.save` file;
   - a legacy `torch.save` checkpoint still loads into a plain model;
   - a DCP checkpoint loads into a different layout.

   Update `tests/test_training_smoke.py::test_local_training_writes_a_nano_checkpoint`, which today accepts the `torch.save` file on the CPU.
9. **R1:** format 2 written. Tests:
   - every file listed under [on disk](#on-disk) is present, and the manifest lists them with their sizes;
   - a save killed between the shards and the rename leaves only `.tmp`, which is never used and is deleted by the next save;
   - `keep_last` rotation;
   - the end-of-run cleanup keeps the final checkpoint;
   - deletion never touches another run's folders.
10. **R2:** format 2 found and checked. Tests:
    - `auto` picks the newest complete checkpoint across two job ids, ignores incomplete ones, and starts fresh when there are none;
    - a layout, code, config or run mismatch is refused with the differences listed, and `resume_allow` admits exactly what it names.
11. **R3:** W&B continuation, with a fake `wandb` module in the CPU tests:
    - `init` is called with `id` + `resume_from` and without `resume`;
    - the rewind step is the `min` described above;
    - every flush passes `step=`;
    - `run_env_history` grows by one entry per job;
    - a test logger that applies rewind semantics (truncate after `k`, then append) ends with the same history as an uninterrupted run.

    One network test on a scratch W&B run (marked `network`) repeats this end to end.
12. **R5:** clean stop and continuation. Tests:
    - SIGUSR1 to a CPU run leads to a checkpoint at the next step boundary, an exit with the marker, and a continuation that finishes;
    - the time-limit stop with a faked end time;
    - `exp.job` contains the requeue lines only with `requeue: true`;
    - `resume_run.py` builds the right `sbatch` call and refuses when a job of the run is alive (with `squeue` faked);
    - `RUNNING.json`: taken, released, and taken over when stale.
13. **Continuation, end to end on the CPU.** This is the main test of format 2.
    - An uninterrupted run A of N steps.
    - A run B with `save.interval = k`, killed with `os._exit` partway between checkpoints, then continued by a new process with `resume: auto`.
    - Required: equal per-step losses after the continuation, equal final weights, equal token counts, equal `100/train/loss`, and the same recorded history as A once rewind is applied.
    - Bitwise, in fp32 on the CPU: a single process, then 4 gloo ranks (DDP + banks at `mp=4`).
    - Also: killed during a checkpoint write; killed after the final checkpoint but before the export (the continuation produces only the export); continued after the run finished (nothing retrains).
14. **The cross-layout opt-in:** a 1-process checkpoint continued on 4 gloo ranks with `resume_allow: [layout]`, and the reverse. Losses equal the uninterrupted run, within float tolerance in float64.
15. **R4: data position.** Measure the skip on the FineWeb loader: time per skipped step at h12/h16/h20 batch sizes, extrapolated to the midpoint of each standard run.
    - Under about 10 minutes: keep the skip.
    - Over: implement the resumable position, with the test that the batches after a continuation equal the uninterrupted run's.

    Record the numbers and the choice here.
16. **T4, T5, T6:** the final export from the trainer, the standard configs and the schema. Tests:
    - a CPU run with `export_path` writes the final export only, with `final: true`, `final_ce` and token counts; it loads strict and gives the final model's fp32 logits bitwise;
    - a gloo 4-rank `mp=4` run: the trainer's final export equals the converter's output on the same checkpoint, bitwise;
    - `configs/standard/*` compose with the new keys;
    - bad values are rejected at validation;
    - configs without the keys behave as before.
17. **GPU runs,** filling in tables [B](#b-the-new-save-path-on-gpus-step-17) and [C](#c-continuation-on-gpus-step-17).
    - A short 1-GPU AME h12 run (about 200 steps) and a short 4-GPU AME h16 run (FSDP2 + `mp=4`, about 150 steps), both with `save.interval: 50`:
      - Each is killed with `scancel` at about step 120 and continued with `resume_run.py`.
      - Check: the export's holdout CE reproduces `final_ce`; the redone steps' losses match the first job's (from its slurm log) within GPU nondeterminism; W&B keeps one id and the rows after the checkpoint are replaced; the checkpoint write time per GPU.
    - On entropy, a stop by `scancel --signal=USR1` with `requeue: true`. Check that the same job id comes back and continues.
    - Set the standard intervals from the measured s/step and write times.
18. **Gate, then update this file.**
    - Run the CPU gate, the slow CPU tests and `black --check --extend-exclude='\.ipynb$' .`, and compare them with step 1.
    - Update the status, what was built, and anything that departs from the plan. Commit on `ame_main`, then cherry-pick onto `ame_export`.
    - Report: what was built, test counts before and after, the commits, what is left open.

### Records

**Step 1 (2026-11-27).**
- **Worktree:** `~/code/nano-ame-export` on `ame_export`, cut from `ame_main` at `e5ab45cb`.
- **Baseline on the untouched tree:** CPU gate 580 passed, 0 skipped, 0 failed, 0 errors; slow CPU tests 7 passed, 0 failed. Counted from pytest's progress line: `pytest.ini` already passes `-q`, and a second `-q` hides the summary line.
- **DCP without a process group (torch 2.7.1): works.** `dcp.save` and `dcp.load` fall back to single-process mode, with a warning. Weights, AdamW and the scheduler round-trip exactly, and a weights-only `ModelState` load works.
- **wandb 0.23.1 commits:** `run.log(data, step=s)` without `commit` keeps row `s` open until a higher step arrives, so several flushes in one step merge into one row. `commit=True` writes the row at once and moves W&B past `s`.
- **W&B rewind: not available.** Tried on a scratch run in `ideas_cv/llm-random-test` (`q2agarb6`): "Rewind is in private preview -- contact support@wandb.com to enable it."
- **W&B fork: not available either:** "Forking is in private preview".
- **A plain resume works.** With `resume="must"`, the same id, and steps already logged sent again, W&B drops those re-logged steps silently: the old rows stay, and logging continues after the last row.
- **R3 is on hold** until Maciej decides how a continuation should treat W&B.

**Step 2 (`76945971`).** `src/core/export.py`: the format, the strict writer and `load_export`. 14 tests.

**Step 3 (`7793f087`).** The converter, `scripts/convert_checkpoint.py`, and real fixtures written by the save code.
- **Layouts covered:** 1 process at mp=1; dense; AME without the controller; 4 gloo ranks with DDP at mp=4 and at mp=2/dp=2; 4 ranks with FSDP2 + DCP at mp=4.
- **Result:** every conversion reproduces the saved model's logits bitwise.
- **Departure from the plan:** a swapped q/k pair in a v1 sidecar has identical shapes, so no file-level check can see it. Only computing with the export catches it, and the test now shows exactly that. In v2 the names are authoritative.

**Step 4 (`b8d73a32`).** `src/core/holdout.py` and `scripts/eval_holdout.py`. They replay the trainer's own loss code and arithmetic: per-chunk means in the logits' dtype, summed, ranks averaged. That is why a logged `final_ce` is bf16-quantized.
- **Result:** a real `main.py` CPU run, converted, reproduces its logged `final_ce` within 1e-6, for AME at mp=1 and for dense.
- **Bug found and fixed:** `training_numerics` now records what took effect, not what the config asked. `tiny_local` declares FSDP2, but without CUDA `main.py` neither wraps the model nor autocasts.

**`e6a9f8e1`.** Two fixes found by converting the real W&B configs.
- **Import order.** A fresh process imported the model code for the first time inside `torch.device("meta")`, which tripped a circular import of `torch._dynamo`. Every `_target_` is now imported first, and a fresh-process CLI test covers it.
- **Where `final_ce` lives.** The W&B summary holds it as `steps/final_ce`.

**Step 5.**
- **Configs:** today's code builds all five runs' W&B configs: AME h12 1104M parameters (24 banks), dense h12 184M, AME h20 3163M (40 banks).
- **Conversions** ran on LEM's CPU partition (job 6454528), all self-checks passing. The 4-GPU h20 conversion peaked at 63 GB of RAM.

| Run | Source layout | Convert |
|---|---|---|
| `std_ame_h12_lr8` (11-21) | 1 GPU, `torch.save` + v1 sidecar | 33 s |
| `std_dense_h12_lr8` (11-21) | 1 GPU, `torch.save` | 8 s |
| `s2c_ps_h20_lr7.0` (11-09) | 4 GPUs, DCP + 4 v1 sidecars | 111 s |
| `std_ame_h12_lr8_v4` (baseline) | 1 GPU, `torch.save` + v1 sidecar | 30 s |
| `std_dense_h12_lr8_v3` (baseline) | 1 GPU, `torch.save` | 8 s |

- **The GPU holdout replay** (job 6454529, 1 GPU, 1 h) waits in LEM's queue, estimated 2026-11-30.
- **Entropy cannot stand in.** Its FineWeb is a different copy (`fineweb/train`; LEM reads `fineweb-edu/train/train`), so it could not replay LEM's logged numbers, and its H100 node is busy with the gate runs.

**Step 6 (`d91e0c17`).** T1: `config.yaml` and the `meta.json` manifest in every checkpoint folder. A CPU run with periodic saves shows all three folders carry them.

**Step 7 (`a4660200`, `9fc84d51`).** T2: v2 sidecars.
- **Tests:** saved at mp=4 on 4 ranks, loaded at mp=4, 2 and 1 and in one process. Masters and moments come back exact, and the step after the load equals the uninterrupted run (float64, 1e-12).
- **Existing test updated:** `test_memory_parallel.py`'s round-trip layout assertion moved from one sidecar per rank to one per slice, the layout T2 specifies.

**Step 8 (`32e69219`).** T3: DCP for every `nano` save, and loading that dispatches on the format.
- **Tests:** a 1-process checkpoint loads on 4 gloo ranks (DDP at mp=4, FSDP2 at mp=2), and a 4-rank FSDP2 one loads in 1 process, all with bitwise logits. A legacy file still loads.
- **Two strictness gaps found and closed:**
  - torch's `set_state_dict` reports the memory-parallel banks as missing for a DDP-wrapped model. The load now runs non-strict, and `_strict_except_banks` applies strictness to everything except the banks.
  - DCP reads only the keys it is asked for, so a checkpoint holding tensors the model lacks would have loaded with those tensors dropped. Such a checkpoint is now refused up front.

**Step 9 (`b33db48a`).** R1: format 2 written. That covers the `.tmp` → rename protocol, per-rank random state, `trainer_state.pt`, flushing before saving, and `trainer.checkpoint.save.keep_last` (default 2, typed, ≥ 1) with the end-of-run cleanup.
- **Tests:** a finished run keeps only its final checkpoint, with every format-2 file listed in its manifest. A stale `.tmp` is cleared, and another run's folder is left untouched.
- **Rotation and kill timing:** rotation runs after a newer checkpoint is complete, so a run killed at that moment can briefly hold `keep_last + 1` checkpoints. The test therefore kills after the rotation.
- **Existing tests adjusted:** the T1 test and the smoke test's resume test relied on periodic checkpoints outliving a finished run. They now read them from a twin killed mid-run (`tests/run_helpers.py`).
- **Typed-config test:** `run_config` and `code_commit` join its runtime-injected fields.

**Step 10 (`fb9ca493`).** R2: `trainer.checkpoint.resume` and `resume_allow` (typed); the checks; restoring the 100-step windows, the token counts and the random state.
- **Tests:** the checks are unit-tested. A `main.py` run killed after step 8 is picked up by `resume: auto` and finishes. A changed learning rate is refused, with the key named.

**Step 11, R3: stopped, waiting for Maciej's decision on W&B** (rewind and fork unavailable; see step 1).

### Validation

#### A. The converter on real checkpoints (step 5)

| Checkpoint | Layout | Logged `final_ce` | Export holdout CE | Gap |
|---|---|---|---|---|
| std_ame_h12 (11-21) | 1 GPU, `torch.save` + v1 sidecar | | | |
| std_dense_h12 (11-21) | 1 GPU, `torch.save` | | | |
| s2c_ps_h20 (11-09) | 4 GPUs, DCP + 4 v1 sidecars | | | |
| AME h12 v4 baseline | 1 GPU | | | |
| dense h12 v3 baseline | 1 GPU | | | |

#### B. The new save path on GPUs (step 17)

| Run | Checkpoint files | Write time per GPU | Logged `final_ce` | Export holdout CE |
|---|---|---|---|---|
| AME h12, 1 GPU | | | | |
| AME h16, 4 GPUs | | | | |

#### C. Continuation on GPUs (step 17)

| Run | Stopped at / by | Continued from | Redone losses vs first job | W&B (id, rows replaced) | Final export |
|---|---|---|---|---|---|
| AME h12, 1 GPU | ~120, `scancel` | | | | |
| AME h16, 4 GPUs | ~120, `scancel` | | | | |
| AME h16, 4 GPUs, entropy | `--signal=USR1`, requeue | | | | |

## Still later

- Intermediate exports (analysis snapshots at chosen steps): a knob beside `export_path`, if training-dynamics questions come up.
- Asynchronous checkpoint writes (`dcp.async_save`), if step 17 shows the write time matters.
- Chains of jobs submitted ahead (`--dependency=afterany`), and continuation across clusters.

## Later: the evaluation phases

Each phase gets its own detailed plan once P0 is done. All of them read exports only.

| Phase | Scope |
|---|---|
| P1, quality at 2k | **lm-eval:** an `lm_eval` model (`TemplateLM`, log-likelihood only) over `load_export`. Inputs are padded to a few fixed lengths, because AME's flex kernel compiles once per length (`src/core/ame.py:228`). The PC paper's 9 tasks, 0-shot. **Holdout loss** split by target-token frequency, by position, and by whether the token can be copied from earlier context. **Probes:** repeated random tokens by frequency bucket (R3); recall with 1-token keys against keys that share their last token. AME's scores see only token ids, distance and, through the shift, the previous token, so the second kind of recall is the stress test |
| P2, length | Loss by position on long documents, 2k to 32k, and passkey retrieval. Dense is run with and without its RoPE frequency scaling (`src/core/model.py:194`); its RoPE tables are rebuilt from the configured `length`. AME's trained slopes come back with its weights |
| P3, wall-clock | Decoders for both models; none exist yet. Three systems: dense GQA with a KV cache; AME exact (a V-cache, score rows from the banks); AME top-k (a row cache and a bigram index). Measured on an H100: prefill tokens/s; decode ms/token at batch 1 and tokens/s batched; contexts 2k–32k; memory. Timing needs no trained weights. Top-k accuracy does, and it matters only if P2 passes |
