# AME inference analysis: plan

**Status: decisions settled 2026-11-27 (Maciej); P0 ready to build on branch `ame_export`; nothing
built yet.** P0 covers the checkpoint format, the converter and the training-side changes, and has a
step-by-step [implementation plan](#implementation-plan-p0). The evaluation phases P1–P3 are
[scoped](#later-the-evaluation-phases), and each gets its own detailed plan once P0 is done.

**Goal of the whole effort:** measure what AME costs and what it loses at inference against dense:
- wall-clock time, for prefill and decode;
- standard benchmarks;
- evals aimed at what AME's attention can and cannot do.

Results go into this file, or into a report it links.

**Background:**
- What AME is: [ame_implementation.md](ame_implementation.md).
- The FLOPs cost model: [../concepts/ame-model.md](../concepts/ame-model.md).
- Why decode speed is the open question: [long-context-attention.md](long-context-attention.md).
- The baselines being trained: [standard_baselines_report.md](standard_baselines_report.md).

## Decisions (Maciej, 2026-11-27)

| Question | Decision |
|---|---|
| The 10 v3/v4 baseline jobs | Untouched. Another session owns them. They run frozen code, so nothing built here reaches them; their checkpoints are converted after they finish |
| What eval code reads | One format only, the [export](#the-export-format). Eval code never reads a training checkpoint |
| Existing checkpoints | Converted to exports by a separate script, the [converter](#the-converter). It is the only code that knows the old layouts, and it is also how the 10 baselines get exported |
| Intermediate snapshots | None, as now: each run writes one checkpoint and one export, at the end |
| Export precision | fp32 |
| Checkpoint format | DCP on 1 GPU too, replacing `torch.save`. Today that applies to the final checkpoint. Intermediate checkpoints come later, and [the design must already serve them](#ready-for-intermediate-checkpoints-later) |
| Where exports live | In the run's experiment dir (its cemetery clone): `<exp dir>/export/<job id>/<task id>/step_<s>/` |
| Other training-side changes | Config and meta beside every checkpoint; named, layout-independent bank sidecars; `count_token_updates` on in `configs/standard` |
| Where it is built | Branch `ame_export`, in the worktree `~/code/nano-ame-export`, cut from `ame_main`. Merged into `ame_main` on Maciej's OK |

## What exists (2026-11-27)

| | State |
|---|---|
| Models | **The 10 baselines:** dense and AME at h12/h16/h20 on 1 GPU, plus 4-GPU copies at h16/h20. **Test material for the converter**, under `llmrandom_cemetery/<run>/checkpoint/` on LEM: `std_ame_h12_lr8_2026-11-21_16-47-08` (AME, 1 GPU, `torch.save` + one sidecar, 13 GB); `std_dense_h12_lr8_2026-11-21_16-47-23` (2.1 GB); `s2c_ps_h20_lr7.0_2026-11-09_08-50-16` (AME, 4 GPUs, DCP + 4 sidecars, 36 GB) |
| Quality numbers | `final_ce` on the fixed FineWeb holdout, and the W&B curves. No downstream evals |
| Inference cost | FLOPs only (the decode table in `ame-model.md`), assuming the V×V score table is precomputed. Nothing timed |
| Inference code | None. Both models have only the training forward: no KV cache, no token-by-token decoding |
| Eval code | `lm_eval` 0.4.11, `safetensors` 0.7.0 and `transformers` 4.56.2 are in the pixi env (torch 2.7.1). The only evaluator is the PC-era one, `src/core/eval.py` on `main`, and it runs HF models only. Nothing on `ame_main` |
| Run provenance | Every experiment dir is a shallow `git clone` of the snapshot branch (`run_exp.py:123`), so `git rev-parse HEAD` inside it gives the commit that trained the run |

## Why a new format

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
  - So a 4-GPU AME checkpoint cannot be opened on one GPU, and a run cannot resume at a different GPU count.
- **The backbone comes in two formats.**
- **Nothing records which config or commit produced a checkpoint.**
- **About 2/3 of the bytes are AdamW moments.**

**The way out is simple.** Without a memory-parallel controller, AME's banks are ordinary `nn.Embedding`s (`q_bank` and `k_bank`, `src/core/ame.py:391`) and sit in the state dict under their own names. So the export is just **the plain model's state dict**.

## The export format

```
<exp dir>/export/<job id>/<task id>/step_<s>/
  model.safetensors   the plain model's state_dict, full tensors, fp32
  config.yaml         the run's resolved config
  meta.json           provenance, and how the model was trained
  token_counts.pt     only when count_token_updates was on
```

- **Path:**
  - `<exp dir>/export/<job id>/<task id>` is `get_full_checkpoint_path("export")`, resolved in the run's working directory. For cluster runs that directory is the experiment dir.
  - `step_<s>` follows the checkpoint convention: `s` is the index of the last completed step. The final export is `step_<n_steps-1>`, the same name as the final checkpoint folder.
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

## The loader

`load_export(folder, device, numerics="as_trained")` in `src/core/export.py` is the only way eval code gets a model:
1. Read `meta.json`. Refuse an unknown `format` or `format_version`.
2. Build the plain model from `config.model` and load `model.safetensors` with `strict=True`. If today's code has drifted from the run's, this fails loudly.
3. Apply `numerics`:
   - `"as_trained"`, the default, mirrors training:
     - An `autocast_bf16` run gets fp32 parameters under `torch.autocast(bf16)`, with the banks cast to `bank_compute_dtype`. The controller's compute copy was bf16, and autocast leaves an embedding gather alone.
     - An FSDP2 run gets every parameter in bf16, as `MixedPrecisionPolicy(param_dtype=bf16)` gave it (`src/core/distributed_training.py:65`).
   - `"fp32"`: everything in fp32, as the reference.
4. Return the model in eval mode, with its config, its meta and the forward context to use.

## The converter

The logic lives in `src/core/export.py` (`convert_checkpoint`); the CLI is `scripts/convert_checkpoint.py --checkpoint <step dir> (--config <yaml> | --wandb <entity/project/id>) [--out <dir>]`.

- **Config:** read from `--config`, or fetched from W&B: `run.config` with W&B's internal `_wandb` keys dropped, and `final_ce` from the run summary. The W&B key comes from the environment, never from argv.
- **Names:** build the plain model on the meta device, then walk `named_modules()` the way `_find_banks` walks `modules()`. That gives the bank names in sidecar order.
- **Backbone:**
  - If `<step dir>/.metadata` exists, it is DCP: load only `app.model.*` into CPU tensors, without a process group.
  - Otherwise it is the legacy `torch.save` file: take its `["model"]`, loaded with `mmap=True`.
  - A leading `module.` (DDP) or `_orig_mod.` is stripped and recorded.
- **Banks:**
  - **v1 sidecars:** group the files by `mp_rank` and take one file per slice (dp replicas are identical). Concatenate `masters[i]` along the columns in `mp_rank` order, and name them from the walk. Check the bank count and every shape.
  - **v2 sidecars ([T2](#training-side-changes-t1t6)):** by name and column offset.
  - **No sidecars:** either the banks are already in the backbone (AME trained without `mem_parallel_size`), or the model has none (dense).
- **Self-checks, before anything is written:**
  - the key set equals the plain model's;
  - every exported tensor equals its source bitwise;
  - the exported banks, re-split into the sidecar layout, equal the sidecars bitwise.
- **Output:** written through the same `write_export` the trainer uses. The converter never modifies the source.
  - Default `--out`: `<exp dir>/export/<job id>/<task id>/step_<s>`. The experiment dir is found by stripping `<save.path>/<job id>/<task id>/step_<s>` (taking `save.path` from the run's config) off the source path.
  - When the path does not have that shape, `--out` is required.
- **Old configs:** if today's code cannot build an old run's model, the converter stops with the `instantiate` error. Record it here, and ask before adding any config shim.

## Training-side changes (T1–T6)

| # | Change | Where |
|---|---|---|
| T1 | **Config and meta beside every checkpoint.** `config.yaml` and `meta.json` are written into every checkpoint folder. `meta.json` = `{format: "nano-checkpoint", format_version: 2, step, n_steps, processed_tokens, final, final_ce, wandb, code_commit, training_numerics, created_at}`. `main.py` passes the resolved config and the commit (`git rev-parse HEAD` in the run's working directory, null outside a repo) to the trainer as two new fields. The trainer keeps `final_ce` from `final_eval`, which already runs before the final save | `main.py`, `trainer.py` |
| T2 | **Named, layout-independent bank sidecars (v2).** At construction the controller records each bank's name (`ShardedBank.fqn`, from the same walk). One file per column slice, `memory_parallel_slice{r}of{m}.pt`, written by the first replica of that slice: `{format_version: 2, mp_size, world_size, param_groups, banks: {fqn: {width, column_offset, master, exp_avg, exp_avg_sq, step}}}`. The loader reads v2 at any `(world_size, mem_parallel_size)`, slicing masters and moments for its own columns (`mmap=True`). It still reads v1 at the same layout only, as today | `memory_parallel.py`, `checkpointing.py` |
| T3 | **DCP for every `nano` save.** The `torch.save` branch is gone, so plain, DDP and FSDP2 models all save through `dcp.save({"app": TrainingState(…)})`. `get_state_dict` gives canonical names: no `module.` and no FSDP prefixes. `load_checkpoint_from_file` dispatches on what is on disk, not on the model's type: `.metadata` means DCP (any model, any GPU count; DCP reshards), anything else means the legacy file (plain models only, as today). With T2, a run can resume at any GPU count | `trainer.py`, `checkpointing.py` |
| T4 | **Exports from the trainer.** When `trainer.checkpoint.save.export_path` is set, every checkpoint the trainer saves gets an export; today that means the final one. Under FSDP2 the backbone comes from `get_model_state_dict(full_state_dict=True, cpu_offload=True)`, and the banks are gathered to rank 0 one at a time inside rank 0's memory-parallel group. Rank 0 checks the keys against the plain model (meta device), writes the export and copies the token counts in; then all ranks hit a barrier | `trainer.py`, `memory_parallel.py`, `export.py` |
| T5 | **Standard configs:** `trainer.count_token_updates: true` and `trainer.checkpoint.save.export_path: export` in every `configs/standard/*.yaml` | configs |
| T6 | **Schema:** `CheckpointSaveSchema.export_path: Optional[str] = None`, with `export_path: null` in `_checkpoints/none.yaml`. `validate()` rejects an `export_path` without `save.path`, because nothing would be written | `src/definitions.py`, configs |

## Ready for intermediate checkpoints (later)

Intermediate checkpoints are not part of P0, but nothing in P0 may assume the only checkpoint is the final one.

**What P0 guarantees:**
- Everything is keyed by step: `step_<s>` for checkpoints and exports alike. Only `meta.final` and `final_ce` mark the end of the run.
- `save_checkpoint` is the single path for periodic and final saves, and it writes the same thing in both cases: DCP, v2 sidecars, config, meta, and the export when `export_path` is set.
- P0's tests already save mid-run (`save.interval > 0`, which works today). They also resume from a mid-run checkpoint, including at a different GPU count (gloo), and require the continued run to equal the uninterrupted one.

**What the later work decides:**
- the interval for the standard configs;
- whether every intermediate checkpoint also gets an export (a knob beside `export_path`);
- keeping only the last K full-state checkpoints, while exports are kept;
- token counts across a resume (they restart at zero today, and `_count_tokens` warns about it).

## Implementation plan (P0)

**Goal:** branch `ame_export` holds the export format, the loader, the converter, the holdout check and T1–T6, all CPU-tested. Real checkpoints are converted, and the new save path is smoke-tested on GPUs.

**Done when:**
- The CPU gate has 0 failed and 0 errors, with no more skips than the baseline (step 1).
- The slow CPU tests have 0 failed, and `black --check` is clean.
- Both validation tables below are filled in.
- This file's status says what was built, at which commit.
- Nothing is pushed, and `ame_main` gained only doc commits.

**Rules:**
- Never change the session's working directory. Reach the worktree by absolute path and `git -C`. Run pytest and black in a subshell: `(cd ~/code/nano-ame-export && ~/code/nano/.pixi/envs/default/bin/python -m pytest …)`.
- This file is edited in `~/code/nano` and committed on `ame_main`, staging only your own hunks, because other sessions commit there too. Then cherry-pick it onto `ame_export`.
- Do not merge `ame_export` into `ame_main`; Maciej OKs the merge. Push nothing.
- The 10 baseline jobs and their experiment dirs are read-only: never cancel, resubmit or edit them. The only write is a converted export into a finished run's `export/` folder.
- GPU work: small jobs on LEM (exclude `r16-11`) or entropy, about 3 GPU-hours in all.
- `documents/scripts/parity_numerics.py` and `ame_ckpt_readouts.py` read the legacy `torch.save` file directly. They keep working on old checkpoints. Leave them alone; they move to `load_export` when they are next used.
- The decisions above are final. If the code contradicts this plan, ask Maciej.

### Steps

The converter is built first, for two reasons: the baselines need it as soon as they finish, and building it before the save code changes means its legacy test fixtures come from today's real save code.

1. **Set up and record a baseline.**
   - Create the worktree: `git -C ~/code/nano worktree add ~/code/nano-ame-export -b ame_export ame_main`.
   - Symlink the gitignored `~/code/nano/data` and `~/code/nano/data_eval` into it.
   - On the untouched tree, run the CPU gate (`pytest -m "not gpu and not slow and not network"`) and the slow CPU tests (`-m "slow and not gpu and not network"`). Record passed, skipped and failed here.
   - Probe whether torch 2.7.1's `dcp.save` and `dcp.load` work without a process group for a plain model and its AdamW (`TrainingState`, `ModelState`). T3 and the converter rely on that. Record the result, and any workaround it needs.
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
6. **T1:** config and meta beside every checkpoint. Test: both files are present and correct after a periodic save and after the final save.
7. **T2:** v2 sidecars. Tests on the gloo harness:
   - save at `mp=4`; load at `mp=4`, `2` and `1`, and in a single process; masters and moments must be equal;
   - one more optimizer step after the load must equal the uninterrupted run, in float64 as the existing gates do;
   - v1 loading is unchanged, and the existing tests still pass.
8. **T3:** DCP for every `nano` save, and loading that dispatches on the format. Tests:
   - a single-process CPU run writes DCP, with no `torch.save` file;
   - a resume from a mid-run checkpoint (`save.interval > 0`) equals the uninterrupted run bitwise;
   - a 1-process checkpoint resumes on 4 gloo ranks (DDP + banks at `mp=4`), and the reverse; both equal the uninterrupted run;
   - a legacy `torch.save` checkpoint still loads into a plain model.

   Update `tests/test_training_smoke.py::test_local_training_writes_a_nano_checkpoint`, which today accepts the `torch.save` file on the CPU.
9. **T4:** exports from the trainer. Tests:
   - a CPU smoke run with `export_path` writes `step_<n-1>`, with `final: true` and `final_ce` in its meta, the config, and the token counts when `count_token_updates` is on;
   - that export loads strict and gives the final model's fp32 logits bitwise;
   - with `save.interval > 0`, every periodic checkpoint gets its export too (the intermediate path);
   - a gloo 4-rank `mp=4` run: the trainer's final export equals the converter's output on the same checkpoint, bitwise.
10. **T5 and T6:** configs and schema. Tests:
    - `configs/standard/*` compose with the new keys;
    - an `export_path` without `save.path` is rejected at validation;
    - configs without the key behave as before.
11. **Gate:** the CPU gate, the slow CPU tests and `black --check --extend-exclude='\.ipynb$' .`, compared with step 1.
12. **GPU smoke of the new save path,** filling in [table B](#b-the-new-save-path-on-gpus-step-12):
    - a short 1-GPU AME h12 run from `configs/standard`, at about 200 steps;
    - a short 4-GPU AME h16 run (FSDP2 + `mp=4`), at about 100 steps.

    For each: the checkpoint is DCP + v2 sidecars + config + meta; `eval_holdout` on the export reproduces the run's `final_ce` (within 1e-3 for 1 GPU, 0.01 for FSDP2); and the checkpoint resumes for 20 more steps with a continuous loss. Also resume the 4-GPU checkpoint on 1 GPU.
13. **Update this file:** the status, what was built, and anything that departs from the plan. Commit on `ame_main`, cherry-pick onto `ame_export`, and report: what was built, test counts before and after, the commits, what is left open.

### Validation

#### A. The converter on real checkpoints (step 5)

| Checkpoint | Layout | Logged `final_ce` | Export holdout CE | Gap |
|---|---|---|---|---|
| std_ame_h12 (11-21) | 1 GPU, `torch.save` + v1 sidecar | | | |
| std_dense_h12 (11-21) | 1 GPU, `torch.save` | | | |
| s2c_ps_h20 (11-09) | 4 GPUs, DCP + 4 v1 sidecars | | | |
| AME h12 v4 baseline | 1 GPU | | | |
| dense h12 v3 baseline | 1 GPU | | | |

#### B. The new save path on GPUs (step 12)

| Run | Checkpoint layout | Logged `final_ce` | Export holdout CE | Resume | Resume on 1 GPU |
|---|---|---|---|---|---|
| AME h12, 1 GPU, ~200 steps | | | | | n/a |
| AME h16, 4 GPUs, ~100 steps | | | | | |

## Later: the evaluation phases

Each phase gets its own detailed plan once P0 is done. All of them read exports only.

| Phase | Scope |
|---|---|
| P1, quality at 2k | **lm-eval:** an `lm_eval` model (`TemplateLM`, log-likelihood only) over `load_export`. Inputs are padded to a few fixed lengths, because AME's flex kernel compiles once per length (`src/core/ame.py:228`). The PC paper's 9 tasks, 0-shot. **Holdout loss** split by target-token frequency, by position, and by whether the token can be copied from earlier context. **Probes:** repeated random tokens by frequency bucket (R3); recall with 1-token keys against keys that share their last token. AME's scores see only token ids, distance and, through the shift, the previous token, so the second kind of recall is the stress test |
| P2, length | Loss by position on long documents, 2k to 32k, and passkey retrieval. Dense is run with and without its RoPE frequency scaling (`src/core/model.py:194`); its RoPE tables are rebuilt from the configured `length`. AME's trained slopes come back with its weights |
| P3, wall-clock | Decoders for both models; none exist yet. Three systems: dense GQA with a KV cache; AME exact (a V-cache, score rows from the banks); AME top-k (a row cache and a bigram index). Measured on an H100: prefill tokens/s; decode ms/token at batch 1 and tokens/s batched; contexts 2k–32k; memory. Timing needs no trained weights. Top-k accuracy does, and it matters only if P2 passes |
