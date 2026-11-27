# AME inference analysis: plan

**Status: planned 2026-11-27, nothing built. Waiting for Maciej to settle the
[open points](#open-points-proposed-defaults).** Phase 0 (checkpoint format, converter, training-side
changes) has an [implementation plan](#implementation-plan-p0). The evaluation phases P1–P3 are
[scoped](#later-the-evaluation-phases) and each gets its own detailed plan once P0 is done.

The goal is to measure what AME costs and what it loses at inference against dense:
- wall-clock time (prefill, decode);
- standard benchmarks;
- evals aimed at what AME's attention can and cannot do.

Results go into this file, or into a report it links.

Background:
- What AME is: [ame_implementation.md](ame_implementation.md).
- The FLOPs cost model: [../concepts/ame-model.md](../concepts/ame-model.md).
- Why decode speed is the open question: [long-context-attention.md](long-context-attention.md).
- The baselines being trained: [standard_baselines_report.md](standard_baselines_report.md).

## Decisions (Maciej, 2026-11-27)

| Question | Decision |
|---|---|
| The 10 v3/v4 baseline jobs | Untouched. Another session owns them. They run frozen code, so nothing built here reaches them; their checkpoints are converted after they finish |
| What eval code reads | One format only, the [export](#the-export-format-v1). Eval code never reads a training checkpoint |
| Existing checkpoints | Converted to exports by a separate script, the [converter](#the-converter). It is the only code that knows the old layouts. It is also how the 10 baselines get exported |
| Training-side changes | All five, [T1–T5](#training-side-changes-t1t5): config and meta beside every checkpoint; named, layout-independent bank sidecars; exports written by the trainer; `count_token_updates` on; intermediate exports |
| Order | This plan first, then P0 |

## What exists (2026-11-27)

| | State |
|---|---|
| Models | The 10 baselines: dense and AME at h12/h16/h20 on 1 GPU, plus 4-GPU copies at h16/h20. Test material for the converter, under `llmrandom_cemetery/<run>/checkpoint/` on LEM: `std_ame_h12_lr8_2026-11-21_16-47-08` (AME, 1 GPU, `torch.save` + one sidecar, 13 GB), `std_dense_h12_lr8_2026-11-21_16-47-23` (2.1 GB), `s2c_ps_h20_lr7.0_2026-11-09_08-50-16` (AME, 4 GPUs, DCP + 4 sidecars, 36 GB) |
| Quality numbers | `final_ce` on the fixed FineWeb holdout, and the W&B curves. No downstream evals |
| Inference cost | FLOPs only (`ame-model.md`, decode table), assuming the V×V score table is precomputed. Nothing timed |
| Inference code | None. Both models have only the training forward: no KV cache, no token-by-token decoding |
| Eval code | `lm_eval` 0.4.11, `safetensors` 0.7.0 and `transformers` 4.56.2 are in the pixi env. The only evaluator is the PC-era one, `src/core/eval.py` on `main`, which runs HF models only. Nothing on `ame_main` |

## Why a new format

What a checkpoint holds today (`Trainer.save_checkpoint`, `src/core/trainer.py:1252`):

| | 1 GPU | FSDP2 (4 GPUs) |
|---|---|---|
| Backbone weights, AdamW, scheduler (fp32) | one `torch.save` file, `__model_checkpoint_filename.pt` | DCP shards |
| AME banks: fp32 masters + their AdamW moments | `memory_parallel_rank0.pt` | `memory_parallel_rank{r}.pt`, one per rank, each a column slice `[vocab, width/mp]` at offset `mp_rank·width/mp` |
| Step, tokens, W&B run id | `__training_state_filename.pt` | same |
| Config, code commit | nowhere; only in W&B and the cemetery clone | same |

What gets in the way:
- **The bank sidecars are unnamed and layout-locked.** They are a positional list: `masters[i]` follows `_find_banks`' order, i.e. `model.modules()` with `q_bank` before `k_bank`. `MemoryParallelController.load_state_dict` refuses any other `world_size` or `mem_parallel_size` (`src/core/memory_parallel.py:625`). A 4-GPU AME checkpoint cannot be opened on one GPU.
- **The backbone comes in two formats.**
- **Nothing records which config or commit produced a checkpoint.**
- **About 2/3 of the bytes are AdamW moments.**

**The new format is just the plain model's state dict.** Without a memory-parallel controller, AME's banks are ordinary `nn.Embedding`s (`q_bank`, `k_bank`, `src/core/ame.py:391`) and sit in the state dict under their own names.

## The export format (v1)

```
<checkpoint root>/export/step_<s>/
  model.safetensors   the plain model's state_dict, full tensors
  config.yaml         the run's resolved config
  meta.json           provenance, and how the model was trained
  token_counts.pt     only when count_token_updates was on
```

- **`<checkpoint root>`** is `get_full_checkpoint_path(save.path)`: `checkpoint/<job id>/<task id>` in a cemetery clone.
- **`step_<s>`** follows the checkpoint convention: `s` is the index of the last completed step. The final export is `step_<n_steps-1>`, the same name as the final checkpoint.
- **Plain model:** `instantiate(config.model, _convert_="all")` with nothing applied: no memory-parallel controller, no FSDP2 or DDP, no compile.
  - The export's keys are exactly that model's `state_dict()` keys, strict both ways.
  - Banks are `….q_bank.weight` / `….k_bank.weight` at full width, taken from the fp32 masters.
  - Persistent buffers are included (AME's `slopes`, `src/core/ame.py:459`, and the shift pins). Non-persistent ones, such as the RoPE tables, are rebuilt by the constructor.
- **Values:** fp32 by default, the masters and the backbone exactly as trained. No shared tensors: safetensors refuses them, and nothing is tied today.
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
| `code_commit` | the commit that trained the run, or null |
| `training_numerics` | `world_size`, `distributed` (`fsdp2` / `ddp` / null), `mem_parallel_size`, `autocast_bf16`, `bank_compute_dtype` |
| `source` | converter only: the source path, the backbone layout (`torch_save` / `dcp`), the sidecar version (`v1` / `v2` / `none`), any key prefix stripped |
| `dtype`, `vocab_size`, `sequence_length`, `tokenizer` | for the eval code |

## The loader

`load_export(folder, device, numerics="as_trained")` in `src/core/export.py` is the only way eval code gets a model:
1. Read `meta.json`. Refuse an unknown `format` or `format_version`.
2. Build the plain model from `config.model` and load `model.safetensors` with `strict=True`. If today's code has drifted from the run's, this fails loudly.
3. Apply `numerics`:
   - `"as_trained"` (the default) mirrors training.
     - An `autocast_bf16` run gets fp32 parameters under `torch.autocast(bf16)`. Its banks are cast to `bank_compute_dtype`, because the controller's compute copy was bf16 and autocast leaves an embedding gather alone.
     - An FSDP2 run gets every parameter in bf16, as `MixedPrecisionPolicy(param_dtype=bf16)` gave it (`src/core/distributed_training.py:65`).
   - `"fp32"`: everything in fp32, as the reference.
4. Return the model in eval mode, with its config, its meta and the forward context to use.

## The converter

Logic in `src/core/export.py` (`convert_checkpoint`), CLI in
`scripts/convert_checkpoint.py --checkpoint <step dir> (--config <yaml> | --wandb <entity/project/id>) [--out <dir>]`.

- **Config:** read from `--config`, or fetched from W&B (`run.config`, with `final_ce` from the run summary). The W&B key comes from the environment, never from argv.
- **Names:** build the plain model on the meta device, and walk `named_modules()` the way `_find_banks` walks `modules()`. That gives the bank names in sidecar order.
- **Backbone:**
  - DCP when `<step dir>/.metadata` exists: load only `app.model.*` into CPU tensors, with no process group.
  - Otherwise the legacy `torch.save` file: its `["model"]`, loaded with `mmap=True`.
  - A leading `module.` (DDP) or `_orig_mod.` is stripped and recorded in `meta.source`.
- **Banks:**
  - **v1 sidecars:** group the files by `mp_rank` and take one per slice (dp replicas are identical). Concatenate `masters[i]` along the columns in `mp_rank` order, and name them from the walk. Check the bank count and every shape.
  - **v2 sidecars ([T2](#training-side-changes-t1t5)):** by name and column offset.
  - **No sidecars:** the banks are already in the backbone (AME trained without `mem_parallel_size`), or the model has none (dense).
- **Self-checks, before anything is written:**
  - the key set equals the plain model's;
  - every exported tensor equals its source bitwise;
  - the exported banks, re-split into the sidecar layout, equal the sidecars bitwise.
- **Writing:** through the same `write_export` the trainer uses. The converter never modifies the source. Default `--out` is `<checkpoint root>/export/step_<s>`, beside the source.
- **Old configs:** if today's code cannot build an old run's model, the converter stops with the `instantiate` error. Record it here and ask before adding any config shim.

## Training-side changes (T1–T5)

| # | Change | Where |
|---|---|---|
| T1 | **Config and meta beside every checkpoint.** `config.yaml` + `meta.json` next to every checkpoint, full state and export alike. `main.py` passes two new fields to the trainer: the resolved config, and the commit (`git rev-parse HEAD` in the run's cwd, null outside a repo) | `main.py`, `trainer.py` |
| T2 | **Named, layout-independent bank sidecars (v2).** At construction the controller records each bank's name (`ShardedBank.fqn`, from the same walk). One file per column slice, `memory_parallel_slice{r}of{m}.pt`, written by the first replica of each slice: `{format_version: 2, mp_size, world_size, param_groups, banks: {fqn: {width, column_offset, master, exp_avg, exp_avg_sq, step}}}`. The loader reads v2 at any `(world_size, mem_parallel_size)`, slicing masters and moments for its own columns (`mmap=True`). It still reads v1 at the same layout only, as today | `memory_parallel.py`, `checkpointing.py` |
| T3 | **Exports from the trainer** at `trainer.checkpoint.export.fractions` of `n_steps`. 1.0 is the final model, written after `final_eval` so that `final_ce` is in its meta. Under FSDP2 the backbone comes from `get_model_state_dict(full_state_dict=True, cpu_offload=True)`, and the banks are gathered to rank 0 one at a time; rank 0 writes, then a barrier. The token counts go into each export | `trainer.py`, `export.py` |
| T4 | **`count_token_updates: true`** in every `configs/standard/*.yaml` | configs |
| T5 | **Schema:** `CheckpointExportSchema {fractions: list[float], dtype: str}` under `trainer.checkpoint.export`. Defaults in `_checkpoints/none.yaml` (`fractions: []`). `validate()` rejects fractions outside (0, 1], duplicates, and exports without `save.path` | `src/definitions.py`, configs |

## Open points (proposed defaults)

1. **Export points in `configs/standard`:** `[0.01, 0.03, 0.1, 0.25, 0.5, 0.75, 1.0]`. Log-spaced early, where copying and induction usually form, then even.
   - fp32 export sizes: AME h12 4.4 GB, h16 about 8 GB, h20 12.7 GB; dense h12 0.7 GB, h20 about 2.3 GB.
   - Seven exports of AME h20 come to about 89 GB.
2. **Export dtype:** fp32 everywhere. It is exact; bf16 would halve the size.
3. **Write the 1-GPU backbone in DCP too,** instead of `torch.save`. The loader then dispatches on what is on disk: `.metadata` means DCP, anything else is the legacy file.
   - Recommended: together with T2 it makes a resume at any GPU count work, since DCP already reshards the backbone.
   - Old `torch.save` checkpoints stay loadable.
4. **Where exports live:** beside their checkpoints, for converted and trainer-written exports alike.
5. **Merging:** branch `ame_export`, merged into `ame_main` on Maciej's OK, once the CPU gate and the GPU validation pass.

## Implementation plan (P0)

**Goal:** branch `ame_export` holds the export format, the loader, the converter, the holdout check and T1–T5, all CPU-tested. Real checkpoints are converted and checked on a GPU. The worktree is `~/code/nano-ame-export`, cut from `ame_main`.

**Done when:**
- The CPU gate has 0 failed and 0 errors, with no more skips than the baseline (step 1).
- The slow CPU tests have 0 failed, and `black --check` is clean.
- The [validation table](#validation-filled-in-by-step-5) is filled in.
- This file's status says what was built, at which commit.
- Nothing is pushed, and `ame_main` gained only doc commits.

**Rules:**
- Never change the session's working directory. Reach the worktree by absolute path and `git -C`.
- This file is edited in `~/code/nano` and committed on `ame_main`, staging only your own hunks (other sessions commit there too). Then cherry-pick it onto `ame_export`.
- The 10 baseline jobs and their clones are read-only: never cancel, resubmit or edit them. The only write is a converted export beside a finished checkpoint.
- GPU work: one small job at a time on LEM (exclude `r16-11`) or entropy, about 2 GPU-hours in all.
- The decisions above are final. If the code contradicts this plan, ask Maciej.

### Steps

The converter is built first, for two reasons: the baselines need it as soon as they finish, and building it before the save format changes means its legacy test fixtures come from today's real save code.

1. **Set up and record a baseline.** Create the worktree. Symlink the gitignored `data` and `data_eval` into it, as the gate plan did. Run the CPU gate (`pytest -m "not gpu and not slow and not network"`) and the slow CPU tests on the untouched tree, and record the counts here.
2. **`src/core/export.py`:** `plain_model(config)`, `bank_names(model)`, `write_export(...)` (atomic), `read_meta`, `load_export(...)`. Tests:
   - A tiny AME model and a tiny dense one round-trip: same keys, bitwise tensors, bitwise fp32 logits.
   - An unknown format version is refused.
   - The `numerics` modes give the documented dtypes.
3. **Legacy fixtures and the converter.** With today's unchanged save code, produce:
   - a 1-GPU AME checkpoint (`torch.save` + the rank-0 sidecar, `mem_parallel_size: 1`);
   - 4-rank gloo checkpoints at `mp=4` and at `mp=2, dp=2` (DCP + sidecars), using the harness in `tests/test_memory_parallel.py`;
   - a dense checkpoint;
   - an AME checkpoint without `mem_parallel_size`.

   Convert each one; the loaded export's fp32 logits must equal the source model's bitwise. Also test that the self-checks catch a swapped bank pair and a missing sidecar. Once T2 and open point 3 change the save code, these fixtures switch to a small legacy writer inside the test (the v1 layout is a few keys), so the converter stays tested against v1.
4. **`scripts/eval_holdout.py --export <dir>`:** the holdout CE computed exactly as `final_eval` computes it, from the export's own config (same eval set, same loss code). Printed, and written to `--out`.
5. **Check the converter on real checkpoints, on a GPU,** and fill in the table below.
   - Convert the three test checkpoints and, once it has finished, the h12 baseline pair. Run `eval_holdout` on each.
   - 1-GPU `autocast_bf16` runs must reproduce the logged `final_ce` within 1e-3. The FSDP2 run must be within 0.01; record the gap.
   - The old runs may predate today's holdout; if so, record which eval set was used.
   - A wrong bank mapping would land far above the logged value, so this also checks the naming.
6. **T1:** config and meta beside every checkpoint.
7. **T2:** v2 sidecars. Tests on the gloo harness:
   - Save at `mp=4`; load at `mp=4`, `2` and `1`, and in a single process. Masters and moments must be equal.
   - One more optimizer step after the load must equal the uninterrupted run, in float64 as the existing gates do.
   - v1 loading is unchanged, and the existing tests still pass.
8. **Open point 3,** if kept: the 1-GPU backbone in DCP, and loading that dispatches on the format. Test: a 1-GPU checkpoint resumes on 4 gloo ranks and vice versa, with losses equal to the uninterrupted run.
9. **T3:** exports from the trainer.
   - CPU smoke run with fractions, in the style of `tests/test_training_smoke.py`. Exports exist at the expected steps, with meta and config. The final one loads strict and gives the final model's logits bitwise. With `count_token_updates` on, the counts are in each export.
   - Gloo 4-rank run: the final export equals the converter's output on the same checkpoint, bitwise.
10. **T4 and T5:** configs and schema. Tests: bad fractions are rejected at validation; `configs/standard/*` compose with the new keys.
11. **Gate:** the CPU gate, the slow CPU tests and `black --check`, compared with step 1.
12. **Update this file:** the status, what was built, anything that departs from the plan. Commit on `ame_main`, cherry-pick, and report.

### Validation (filled in by step 5)

| Checkpoint | Layout | Logged `final_ce` | Export holdout CE | Gap |
|---|---|---|---|---|
| std_ame_h12 (11-21) | 1 GPU, `torch.save` + v1 sidecar | | | |
| std_dense_h12 (11-21) | 1 GPU, `torch.save` | | | |
| s2c_ps_h20 (11-09) | 4 GPUs, DCP + 4 v1 sidecars | | | |
| AME h12 v4 baseline | 1 GPU | | | |
| dense h12 v3 baseline | 1 GPU | | | |

## Later: the evaluation phases

Each phase gets its own detailed plan once P0 is done. All of them read exports only.

| Phase | Scope |
|---|---|
| P1, quality at 2k | **lm-eval:** an `lm_eval` model (`TemplateLM`, log-likelihood only) over `load_export`. Inputs are padded to a few fixed lengths, because AME's flex kernel compiles once per length (`src/core/ame.py:228`). The PC paper's 9 tasks, 0-shot. **Holdout loss** split by target-token frequency, by position, and by whether the token can be copied from earlier context. **Probes:** repeated random tokens by frequency bucket (R3); recall with 1-token keys against keys that share their last token. AME's scores see only token ids, distance and, through the shift, the previous token, so the second kind of recall is the stress test |
| P2, length | Loss by position on long documents, 2k to 32k, and passkey retrieval. Dense is run with and without its RoPE frequency scaling (`src/core/model.py:194`); its RoPE tables are rebuilt from the configured `length`. AME's trained slopes come back with its weights |
| P3, wall-clock | Decoders for both models; none exist yet. Three systems: dense GQA with a KV cache; AME exact (a V-cache, score rows from the banks); AME top-k (a row cache and a bigram index). Measured on an H100: prefill tokens/s; decode ms/token at batch 1 and tokens/s batched; contexts 2k–32k; memory. Timing needs no trained weights. Top-k accuracy does, and it matters only if P2 passes |
