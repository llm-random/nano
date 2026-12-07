# Line 1: model-code switches

## Human

Line 1 adds seven model-code switches, one task at a time. Now: Task 6/7, Wider residual, done
(task 5 waits for its go/no-go). Every switch is off by default, and off means identical
training to before.

- [x] QK-norm: per-head RMSNorm on q, k before RoPE
- [x] Output gate: sigmoid gate on attention output; extra projection, FLOPs-matched h12 run
- [x] NoPE: skip RoPE on chosen layers; h12 (every 4th) ties baseline
- [x] Document masking: attend only within each document; h12: lower loss, steps 1.6% slower
- [ ] Indexer sparse attention (tentative): attend to top-k keys
- [x] Wider residual: 4 mHC streams; h12: loss −0.023, steps 1.72× slower
- [ ] nGPT: weights and activations on the unit sphere

**Needs Janek:**
- Before task 5: still wanted, and at what sequence length and k?
- Decided 2026-12-02, yes: the loaders read sequence_length + 1 tokens, so the model input is 1024, not 1023.
- Add wider residual to the feature_compare2 runs? Its config now matches the new base (14,850 steps, ~1.7× the baseline's run time).

**Last change:** 2026-12-07: wider residual rebased and ready to land. Its batch-64 h12 run had loss 0.023 below the baseline at equal FLOPs, with steps 1.72× slower; a fused kernel can come later.

## AI

Seven switches that edit the same model code, landed one after another on `pretraining-jm`.
The per-switch survey is `documents/notes/pretraining_switches.md`. This file holds only what
the task agents must share.

Work only from `pretraining-jm`, a plain pretraining branch. AME (`origin/ame_*`) is a separate
project, and branch `pretraining` is someone else's base; neither is a target or a reference
design.

### How to use this file

You are a task agent for one row of the table below.

1. Find your task in the status table. Read **Shared decisions**, then the sections of every
   task before yours (including their "what landed"), then your own section.
2. Do your task. Earlier tasks' code is on your branch, so read it rather than this file's
   summary of it when they disagree.
3. When you finish, in the same diff as your code:
   - keep `## Human` current: tick your checkbox (at most ~8 words on what landed), update
     the status line ("Task N/7, <name>, done"), "Needs Janek" (one line per open decision,
     or "nothing") and "Last change" (one line). Plain words, no file paths, ~15 lines
     total;
   - set your row to `done`;
   - fill "what landed": flag name, config keys, default, anything that departs from your
     section;
   - edit your own section if the plan turned out wrong, so the next agent reads the truth.
   Don't edit other tasks' sections. If a later task's plan is now wrong, say so in your
   final report.

#### Decide yourself, or ask Janek

Janek can't review everything, so most calls are yours.

- **Go ahead without asking**, and record each one in your row or your section:
  - fixing a wrong detail, line number or wording in this file;
  - adding a missing step;
  - reordering steps inside your task;
  - choosing between equivalent implementations.
- **Stop and ask Janek** only for:
  - a blocker;
  - a change to a shared decision (config surface, how flags reach attention, the forward
    contract);
  - anything that touches another line's code or contract;
  - anything that changes behaviour with your switch off;
  - a new dependency;
  - a change to what a switch means;
  - cluster cost beyond the inherited h12 config;
  - re-ordering or dropping tasks in the line.
- **When you ask,** lead with the decision you need, then the options, with your
  recommendation first.

### Status

| # | Task | Status | What landed |
| --- | --- | --- | --- |
| 1 | QK-norm | done | `common.attention.qk_norm`, on (`true`) in `base.yaml` since 2026-11-17, off before. Pick: per-head RMSNorm over `dhead` (eps 1e-6) on q and k before RoPE, k on kv heads before `repeat_kv`, SDPA's default scale, because 3 of the 4 surveyed models with full QK-norm use it (Qwen3.8, MiniMax-M3.1, Gemma 4; `documents/notes/qk_norm_survey.md`). Gain `(1 + w)`, w zero-init (`ZeroCenteredRMSNorm`, as Qwen3.8 and MiniMax), so weight decay pulls it to 1, not 0. No `scale` argument. Plumbing: `SWITCHES` in `attention.py`, `SWITCHES_OFF` in `tests/test_attention_registry.py`. Configs in `configs/jm/feature/`: `tiny_local_qk_norm`, `tiny_local_line1_all`, `h12_qk_norm`. |
| 2 | Attention output gate | done | `common.attention.output_gate`, off (`false`) in `base.yaml`. `_rope_attention` turns it into `g_proj_fn` (a `_linear_fn(dmodel → q_heads·dhead)`, or `None` when off) for `RoPEAttention`, which builds `g_proj` last, after the QK-norm gains, and multiplies the flattened attention output by `sigmoid(g_proj(x))` before `o_proj`. Matches Qwen3-Next's fused-`q_proj` gate exactly (throwaway check, max diff 0). At h12 it adds 7.08M params and 4.97% FLOPs/token, so `h12_output_gate` runs 47_630 steps instead of 50_000 (FLOPs-matched). `h12_output_gate` drops `h12_chinchilla`'s `baseline` tag. Configs in `configs/jm/feature/`: `tiny_local_output_gate`, `h12_output_gate`, and the switch in `tiny_local_line1_all`. |
| 3 | NoPE (RoPE off switch) | done | `common.attention.no_rope_layers`, off (`null`) in `base.yaml`; same syntax as `mix.layers` (`all`, `every_2nd`, `every_4th`, index list). Not in `SWITCHES`: `build_attention` resolves it per layer (`_layer_indices`, factored out of `resolve_layer_types`) and passes `rope: bool` to every builder; `RoPEAttention(rope=False)` builds no `RoPE` module and skips the rotation; `_planned` raises naming `no_rope_layers` when `rope` is false. Tests: `SWITCHES_ON` (an on value per key) beside `SWITCHES_OFF`. No `mfu.py` change. `h12_no_rope` uses `every_4th` (layers 3, 7, 11), 50_000 steps, drops the `baseline` tag. Configs in `configs/jm/feature/`: `tiny_local_no_rope` (`every_4th`), `h12_no_rope`, and `every_4th` in `tiny_local_line1_all`. h12 result (`cfk0xvh4` vs baseline `kiu7rawb`): `final_ce` 3.1085 vs 3.1063 (+0.002, a tie), bf16 `eval/loss` both 3.1094; ahead ~0.006 at 5k–15k steps, behind ~0.002–0.003 from 30k; downstream mean 41.1 vs 41.8% (noise: the gate's lower loss also scored 40.9%); tokens/s within the baseline grid's spread. Janek, 2026-11-27: kept as a feature, no further testing. |
| 4 | Document masking | done | `common.attention.document_masking`, off (`false`) in `base.yaml`, in `SWITCHES` (planned types raise). `LLM` takes `document_masking` (interpolated) and `eos_token_id` (`0` in `base.yaml`'s model node). When on, `LLM.document_block_mask` builds one `create_block_mask(B=batch, H=None)` per forward: causal AND equal `doc_ids` (exclusive EOS cumsum); RoPE stays global. `block_mask` goes `TransformerEncoder.forward(x, block_mask)` → `TransformerBlock.forward(x, block_mask)` → attention `Residual(x, block_mask=...)` (`Residual.forward(x, **layer_kwargs)`; the FF residual gets none) → `RoPEAttention.forward(x, block_mask)`, which calls `_flex_attention` (borrowed from `origin/ame_improve`, default scale) or, on `None`, the untouched SDPA call. Departures: `block_mask` is a required argument (no default) at every level, including `_PlannedAttention.forward`; `LLM.forward(*args, **kwargs)` became `forward(input_ids)`; token-superposition bags (3-D input) raise with the switch on. Rebased onto `7efc200c` (looped transformer, Muon): the looped encoder passes `block_mask` at all three block calls (prelude, every pass of the core, coda); `qk_clip` with `document_masking` raises at build, because QK-Clip's max-logit path calls the causal flash kernel and would drop the mask. `mfu.py`: one docstring line, count stays dense, so `h12_document_masking` keeps 50_000 steps (drops the `baseline` tag). Configs in `configs/jm/feature/`: `tiny_local_document_masking` (seq 256: 76% of its training sequences hold a boundary, 8.5% at 16), `h12_document_masking` (its run used lem's installed pixi env through an `infrastructure.script` override, since dropped now that this lock is packed), `h12_profile_document_masking` (step profile: masking off/on × input 1023/1024; `LLM.forward` wraps the mask build in a `document_block_mask` profiler range), and the switch in `tiny_local_line1_all`. Compiled path first ran in the h12 run, clean (12 blocks compiled, no recompiles). h12 result (`gv010md5` vs baseline `kiu7rawb`, on lem's installed pixi env): `final_ce` 3.1000 vs 3.1063 (−0.0063); train-loss 5k-step window means lower in every window, −0.013 at 0–5k shrinking to −0.0055 at 45–50k (NoPE's wander ±0.006 around 0); downstream mean (9 tasks, `acc_norm` where present) 40.8 vs 41.8%, plain `acc` 41.1 vs 41.0% (noise band); lambada ppl 465 vs 490. Speed: 563k vs 649k tokens/s (−13%; the baseline LR grid spans 636–654k), step 0.116 vs 0.101 s, MFU 24.3 vs 28.0%; peak memory equal (20.89 GiB, so flex ran fused); downstream eval 130 vs 70 s per eval (1.85×, eager flex unfused). Step profile (`h12_profile_document_masking`, 2026-11-29, masking off/on × input 1023/1024): of the +15 ms/step at input 1023, ~11 ms is flex's kernels (24.6 vs flash's 13.8 ms/step), which run ~1.8× slower when the length isn't a multiple of 128; at input 1024 flex costs only +1.5 ms (forward +2.0, backward −0.5, skipped blocks pay off). The other ~4 ms is building the mask once per forward: 0.7 ms of kernels, the rest GPU idle while the CPU launches its ~75 eager ops. Fixed (2026-11-29; re-profile 2026-11-30: 102.45 vs 100.8 ms/step off, +1.6%, was +15.0 ms; flex kernels 13.6 vs flash 13.8 ms/step; mask build 0.06 ms of kernels, ~0.55 ms span): with masking on, `LLM.forward` pads the input with EOS to a multiple of `FLEX_BLOCK_SIZE` (128) and cuts the padding before the head (causal, so real tokens never see it); `_rope_attention` rounds RoPE's table length up to match; `_create_block_mask` compiles `create_block_mask` on GPU (one graph, no recompile when each forward passes a new `mask_mod`, mask identical to eager). |
| 5 | Indexer sparse attention (tentative) | todo | |
| 6 | Wider residual stream (tentative) | done | `common.residual_streams`, off (`1`) in `base.yaml`. Pick: mHC exactly as DeepSeek-V4's `inference/model.py` (dynamic coefficients, 4 streams in the configs). Per sublayer, `HyperConnection` maps the RMS-normalized flattened streams through `fn` (`[(2+n)·n, n·dmodel]`) to pre = σ(α·…+b)+ε, post = 2σ(α·…+b), comb = Sinkhorn(α·…+b) (softmax, then 20 column/row passes, ε 1e-6); the layer reads Σ pre_j x_j, and stream k becomes post_k·out + Σ_j comb[j,k]·x_j. The streams start as copies of the embedding; `HyperHead` (sigmoid pre only) collapses them before `TransformerHead`. Matches a transcription of DeepSeek's `hc_pre`/`hc_post`/`hc_split_sinkhorn` (read, post, comb exact; write 5e-7). Init (the paper gives only α = 0.01, DeepSeek's code none): α 0.01, `fn` 0, b_pre +3 on stream `block_id mod n` and −3 elsewhere (both sublayers; the head reads `n_blocks mod n`), b_post 0, b_res +3 diagonal / −3 off. That is the pattern in DeepSeek-V4-Flash's released biases (pre peaks at stream `layer mod 4` in every layer checked; res sits at ±3 where training left it). At init the 4-stream model computes the 1-stream function (logits within 2e-5). Code: `HyperResidual(Residual)`, which `TransformerBlock` builds when `residual_streams > 1` (1 builds plain `Residual`); `TransformerBlock` takes `dmodel` and `residual_streams`, `TransformerEncoder` takes `residual_streams`; `LLM` is unchanged, since expanding and collapsing happen inside the encoder, so `block_mask` and the looped encoder's injection pass through per stream. Departure: `fn`'s matmul runs in the stream's dtype (bf16 under FSDP2, which casts `fn` to bf16 anyway; the paper uses tf32); coefficients and Sinkhorn run in fp32. Residual metrics keep their names: `residual_stream` is what the sublayer reads (Σ pre_j x_j, before its norm), `updates` is the sublayer output before the post weights. `mfu.py`: `fn` is a per-token matmul, so 6·P is right (h12 +10,690,560 FLOPs/token, +1.25%); the uncounted elementwise mixing is ~0.4% (one docstring line). `h12_wider_residual`: 4 streams on the feature_compare2 base (batch ramp 64/128/256, seed 2026), 14,850 steps (FLOPs-matched at s=1024), tags + `wider_residual`, `feature_compare2`, 6 h limit. Configs in `configs/jm/feature/`: `tiny_local_wider_residual`, `h12_wider_residual`, `h12_profile_wider_residual` (1 vs 4 streams), and `residual_streams: 4` in `tiny_local_line1_all`. Profile (lem job 6485592, 2 GPUs, one job running both points, compiled, no recompiles): step 174.1 vs 98.7 ms (+76%; forward 48 vs 32, backward 119 vs 61 ms), MFU 16.4 vs 28.7%, 376k vs 663k tokens/s, peak memory 27.7 vs 21.3 GiB (+30%). The extra time is memory-bound Triton kernels over the 4×-wide stream (read, write, the comb/pre gradient reductions, the rms before `fn`), the skinny `fn` GEMMs (N=24) and 4× larger bf16 adds. The paper's +6.7% needs fused TileLang kernels with recomputation, at d ≥ 4096, where matmuls dominate. |
| 7 | nGPT | todo | |

Tasks run in order. Proposal, not decided yet: run 5 and 6 in parallel once 4 has landed (they
touch different classes; see task 6).

### Shared decisions

#### What line 1 edits

- **Yours:**
  - `src/core/model.py`: `RoPEAttention`, `attention_mechanism` / `AttentionMechanism`,
    `Residual`, `TransformerBlock`, `TransformerEncoder`, `TransformerHead`, `LLM`, and for
    nGPT `TransformerEmbedding`
  - `src/core/attention.py`
  - `src/core/mfu.py`
  - the `AttentionSchema` / `CommonSchema` fields in `src/definitions.py`
  - `configs/_model/h_balanced/base.yaml`
  - new `configs/jm/feature/tiny_local_<switch>.yaml`, and `configs/jm/feature/h12_<switch>.yaml`
    for the cluster test
  - existing tests your change breaks
  - this file
- **Not yours:**
  - optimizer construction in `main.py` and `src/core/schedulers.py` (line 2)
  - the FFN slot (`ff_layer_fn`, `GatedFeedForward`, a new `moe.py`; line 3)
  - `src/core/trainer.py`
  - `src/core/datasets.py` and `src/core/eval.py`: document masking needs no change there
    (see task 4)
  - The one planned exception is nGPT's post-step hook (task 7).
- **New parameters are plain `nn.Parameter`s** of the natural shape (a gain is 1-D, a projection
  is a `Linear`). Line 2 sorts parameters into optimizer groups by role (hidden matrix,
  vector/gain, embedding, head), so line 1 never touches the optimizer.

#### Config surface

All switches live under `common`, so a sweep or a run's W&B config shows them in one place,
and the strict `common` schema catches a typo at compose time.

- **Attention switches** go in `common.attention`, next to `type` and `mix`:

  ```yaml
  common:
    attention:
      type: gqa
      qk_norm: true             # task 1
      output_gate: false        # task 2
      no_rope_layers: null      # task 3
      document_masking: false   # task 4
      dsa: null                 # task 5, options block for the `dsa` type
  ```

- **Model-wide switches** (tasks 6 and 7) are keys directly under `common`.
- Each task adds its key in three places:
  - a field in `AttentionSchema` or `CommonSchema` (`src/definitions.py`) with no default
    (`= MISSING`, like `type`);
  - the off value in `base.yaml`;
  - the code that reads it.
- **New constructor arguments have no defaults either.** `base.yaml` is where "off" is written
  down.
- **How an attention switch reaches the layer:**
  - `build_attention` today rejects every `common.attention` key except `type` and `mix`. Task 1
    widens that to a list of switch keys, which each task extends.
  - `build_attention` passes every switch as a keyword to whichever builder `ATTENTION_TYPES`
    picks for the layer. `_rope_attention` forwards them to `RoPEAttention`.
  - The `_planned` builder (mla, mamba2, gated_deltanet) accepts every switch and raises
    `ValueError` at build time when one is on, naming the type and the switch.
  - A builder of a real type that can't honour a switch does the same. A combination that
    can't work fails at build time, never silently.
- **Tests that build attention by hand** (`tests/test_attention_registry.py`, `tests/test_mfu.py`
  pass `attention={"type": ...}`) need the switch keys. Task 1 gives them one shared dict of off
  values; later tasks add their key to it.

#### Off means the old code path

With a switch at its `base.yaml` value, the model is bit-identical to the commit before:

- same parameters, buffers and state-dict keys (old checkpoints load);
- the same RNG draws: a new parameter is created after the existing ones, and only when on;
- the same ops on the forward path.

#### Acceptance check (every task)

Two stages, in order: local checks 1–6, then a cluster config (7) once they all pass.

This machine has no GPU, so local runs are on CPU, which is also where bit-identity can be
checked (identical GPU runs are not bit-reproducible).

Every config for a feature test run, local or cluster, goes in `configs/jm/feature/`.

1. **Setup:** copy `data/` and `data_eval/` from `/home/janek/Documents/IDEAS/nano` into your
   worktree (`cp -r`, not a symlink). Always use `pixi run python`.
2. **Baseline, before your first edit:**
   `pixi run python main.py --config-name tiny_local infrastructure.metric_logger.type=stdout`,
   with the output saved to `$CLAUDE_JOB_DIR/tmp/`.
3. **Switch off:** the same command after your change prints identical loss values at every
   logged step.
4. **Switch on:** add `configs/jm/feature/tiny_local_<switch>.yaml`:
   - `defaults: [../../tiny_local@_global_, _self_]`, with the switch and
     `infrastructure.metric_logger.type: stdout` baked in, and a one-line comment saying how to
     run it. `@_global_` is required: without it the parent lands in a relative package and
     interpolations fail;
   - `pixi run python main.py --config-path configs/jm/feature --config-name tiny_local_<switch>`
     trains all steps with no NaN;
   - show the feature is active (parameter-count delta, or the task's own check).
5. **Combined:** `configs/jm/feature/tiny_local_line1_all.yaml` turns on every line-1 switch that works with
   the others. Task 1 creates it, each later task adds its switch, and it must still train.
   Switches that raise in combination (task 7) instead show the build error.
6. **Tests:** the tests under `tests/` that cover what you touched pass:
   - at least `test_attention_registry.py`, `test_mfu.py`, `test_typed_config.py` and
     `test_h_balanced.py`;
   - `pixi run pytest <files>`.
7. **Cluster config, only after 1–6 pass:** write `configs/jm/feature/h12_<switch>.yaml` for
   Janek to launch. Agents never submit cluster jobs.
   - **What goes in it:** follow `configs/jm/h12_param_groups.yaml`'s pattern, one level down:
     `defaults: [../h12_chinchilla@_global_, _self_]`, then turn the switch on and set
     `infrastructure.metric_logger.name: h12_<switch>` and the tags. Nothing else except
     FLOPs-matching, so the run compares directly with the `h12_chinchilla` baseline.
   - **FLOPs-matched:** total training FLOPs (`model_flops_per_token` in `src/core/mfu.py` ×
     tokens) must equal `h12_chinchilla`'s 3,276,800,000 tokens (since `feature_compare2`: batch
     ramp 2_000 steps at 64, 2_000 at 128, then 11_000 at 256 = 15_000 steps; the loaders read
     1025 tokens per sequence and a step feeds `batch[:, :-1]`). Compute both models at s=1024, as
     live MFU does (dense h12: 854,654,976 FLOPs/token). If the switch changes FLOPs per token,
     set `trainer.n_steps` to 4_000 + (matched tokens − 393,216,000) / 262,144, rounded to a
     multiple of 10 (decay and checkpoint intervals derive from it), with the arithmetic in a
     one-line comment. A switch with no counted FLOPs change (QK-norm) keeps 15_000.
   - **Tags:** the list is replaced, not merged, so restate `h12_chinchilla`'s tags and add the
     switch's name.
   - **One LR:** `h12_chinchilla`'s tuned LR, 2^-10 (`learning_rate: 10`, best of its 5-LR
     8–12 grid), as a single value, not a `^learning_rate` grid. Change it only for a known LR
     effect of the switch, with a one-line reason in a comment.
   - **Size:** one job of 2 GPUs.
   - **Group refs** are relative (`../../` from `configs/jm/feature/`), and any `override`
     entry goes after the group entries.
   - **Check that it composes:**
     `pixi run python scripts/expand_config.py --config-path configs/jm/feature --config-name h12_<switch> --list`
     prints 1 grid point. Then expand point 0 with `-o $CLAUDE_JOB_DIR/tmp/h12_<switch>.yaml`
     and confirm the switch is on in it.
   - **In the report,** give the launch command:
     `pixi run python run_exp.py --config-path configs/jm/feature --config-name h12_<switch>`.

**Throwaway checks** (a script comparing two code paths, a timing) go in `$CLAUDE_JOB_DIR/tmp/`
and into your report, not into the diff. Don't add new test files unless your section asks.

#### The diff

- **No commits.** Janek reads the diff line by line in VS Code and lands it with `/land`.
- **Keep it small:**
  - no refactors beyond what the switch needs;
  - one-line comments;
  - follow the project memory notes (no field defaults, short comments, tiny_local testing,
    pixi).
- **End with a report**, in this order:
  - decisions Janek needs to know about (or "none");
  - what landed in the diff, and which file to read first;
  - the acceptance results (the loss comparison, the on-run, the tests, the h12 config's
    expand check);
  - the launch command;
  - anything a later task must know.

### Tasks

#### 1. QK-norm

- **Key:** `common.attention.qk_norm: false`.
- **Step 1, pick the operator by a short survey, before any code.** Use the QK-norm form most
  common in recent strong open models.
  - **Models:** the latest release of each family as of today, about 10–12 models. At least the
    four Janek named (DeepSeek, Kimi, Qwen, Mistral), plus Gemma, OLMo, GLM, Llama, MiniMax and
    gpt-oss.
  - **Sources:** primary only: the model's `config.json` and modeling code (transformers
    `modeling_*.py` or the official repo), and the tech report where the code is unclear. Fetch raw
    files with WebFetch, or `curl` a codeload tarball into `$CLAUDE_JOB_DIR/tmp`. `git clone`
    outside the worktree is blocked.
  - **Per model, record:**
    - QK-norm or not;
    - the operator (RMSNorm, LayerNorm, ℓ2 + learned scale) and what it normalizes over (per head
      over `dhead`, or the whole q/k projection);
    - the gain shape, where it sits relative to RoPE and the kv-head repeat, and the softmax scale;
    - with no QK-norm, what the model does instead (another attention type, a logit clip or cap)
      and whether that transfers to our GQA `RoPEAttention`.
  - **Pick** the operator most QK-norm models use. Break a tie, or overrule the majority, only on
    MFU grounds (below), and say why.
  - **MFU, without GPU runs.** No GPU timings; reason it out and give an estimate:
    - `mfu.py` counts only 2-D matmul weights and scores, so the norm and its 1-D gains add no
      counted FLOPs. Any step-time cost shows up directly as lower MFU.
    - The norm is memory-bound elementwise work on q and k. Estimate its time against the block's
      matmuls at h12 (sequence length and batch from `configs/jm/h12_chinchilla.yaml`).
    - The cluster runs use `compile_blocks_full`. Say whether the variant fuses with its
      neighbours (projection output, RoPE) or forces a separate kernel or an extra reshape or copy.
    - Under GQA, normalizing k on the kv heads before `repeat_kv` is cheaper than after. A
      whole-projection norm needs the full q or k vector of each token.
    - CPU timings don't reflect GPU cost, so they aren't evidence.
  - **Write-up:** `documents/notes/qk_norm_survey.md` in your diff (under ~60 lines): the table with
    a source link per row, the pick, and the MFU estimate. Put the pick and a one-line reason in
    "what landed".
  - **Ask Janek** only if no operator has a clear majority, or MFU argues against the majority.
- **Step 2, implement the pick.**
  - Place the norm where the surveyed models do. Under GQA, normalize k before `repeat_kv`.
  - Gains are plain 1-D `nn.Parameter`s, created after the existing parameters and only when on.
  - Keep the softmax scale the chosen models use. If it isn't SDPA's default, give
    `attention_mechanism` / `AttentionMechanism` a `scale` argument (`None` means the default), so
    task 4's flex path can reuse it.
  - Throwaway check: on random input, your q/k path matches the chosen model's reference code to
    float tolerance.
  - `origin/ctx_scl` has a `pre_attn_fn` hook on `RoPEAttention` you may borrow from.
- **Plumbing:** this task sets up the switch plumbing every later task reuses:
  - the switch list in `build_attention`;
  - the `_planned` builder raising when a switch is on;
  - the shared off-values dict in the tests;
  - `configs/jm/feature/tiny_local_line1_all.yaml`.
- **As built (2026-11-16):**
  - `SWITCHES` in `src/core/attention.py` lists the keys. `build_attention` passes
    `attention[key]` for each to the builder, and `_planned` raises when any is truthy. A later
    task appends its key there and to `SWITCHES_OFF` in `tests/test_attention_registry.py`, which
    `tests/test_mfu.py` imports.
  - The chosen models keep 1/√dhead, so `attention_mechanism` has no `scale` argument; task 4's
    flex path uses the default scale.

#### 2. Attention output gate

- **Key:** `common.attention.output_gate: false`.
- **When on:**
  - `g_proj = Linear(dmodel → q_heads·dhead)`, built with `_linear_fn` after `o_proj`, so the
    q/k/v/o draws don't move.
  - The attention output, as `[B, S, q_heads·dhead]` just before `o_proj`, is multiplied by
    `sigmoid(g_proj(x))`, where `x` is the attention layer's input.
  - This is Qwen's best variant (elementwise, head-specific, query-dependent, after SDPA): Qiu et
    al. 2025, "Gated Attention for LLMs", arXiv 2505.06708; Qwen3.5 modeling code in transformers.
- **Why a separate `Linear`, not fused into a doubled `q_proj`:**
  - `q_proj`'s shape and state-dict key stay the same;
  - `mfu.py` counts it as a matmul with no change;
  - line 2 sees an ordinary hidden matrix.
  - Fusing is a later speed optimization.
- **Combines with QK-norm:** works together.
- **As built (2026-11-23):**
  - `RoPEAttention` takes `g_proj_fn` (no default; `None` is off) rather than an `output_gate`
    bool, since the builder owns the init (`_linear_fn`). `g_proj` is built after the QK-norm
    gains, which draw no RNG, so q/k/v/o draws match the off model.
  - The gate adds a counted matmul, so its h12 run is FLOPs-matched (47_630 steps).

#### 3. NoPE (RoPE off switch)

- **Key:** `common.attention.no_rope_layers: null`. It says which layers skip RoPE, with the
  same syntax as `mix.layers`:
  - `all` is NoPE everywhere (Kimi K3);
  - `every_4th` is the SmolLM3 / OLMo / GLM pattern;
  - a list of indices;
  - `null` is RoPE everywhere (today).
- **Pattern parsing:** reuse the parser in `resolve_layer_types` by factoring out its
  `layers → indices` part, rather than writing a second one.
- **What a builder gets:** `build_attention` resolves the pattern into a per-layer `rope` bool
  and passes that, so "on" for a planned type means `rope=False`.
- **The layer:** `RoPEAttention` gets `rope: bool` and builds no `RoPE` module when it's false.
  `RoPE` holds no parameters, only non-persistent buffers, so the state dict doesn't change.
- **Out of scope:** partial RoPE (`rope_fraction`). Mention it in the report if it would be a
  few lines.
- **Combines with QK-norm and the gate:** works together.
- **h12 run:** RoPE has no counted FLOPs, so `h12_no_rope` keeps 50_000 steps.
- **As built (2026-11-26):**
  - `no_rope_layers` is not in `SWITCHES`, because the builder gets `rope`, not the config
    value. `build_attention` accepts it beside `type` and `mix`, and `_planned` takes `rope`
    and raises on `rope=False`. A later bool switch still appends to `SWITCHES`.
  - Tests: `SWITCHES_ON` in `tests/test_attention_registry.py` holds an on value per key
    (`no_rope_layers: all`), since `True` isn't a pattern. Later tasks add their key to both
    dicts.
  - The attribute is `use_rope`, because `self.rope` stays the module's name when on.
  - `h12_no_rope` uses `every_4th` (SmolLM3's pattern, layers 3, 7, 11 at h12), not `all`.

#### 4. Document masking

- **Key:** `common.attention.document_masking: false`, plus the EOS id in `base.yaml`'s model
  node: `eos_token_id: 0`. That's GPT-NeoX `<|endoftext|>`, checked on 2026-11-12; note it in a
  one-line comment.
- **Boundaries come from EOS tokens, inside the model.** Every document ends with EOS
  (`gpt_neox_tokenize_fn`), and both packers keep it. So `datasets.py`, the collate, `trainer.py`
  and `eval.py` don't change, and `LLM.forward(input_ids)` keeps its signature.
  - `doc_ids[b, i]` is the number of EOS tokens in `input_ids[b, :i]`. It's exclusive, so an EOS
    belongs to the document it ends.
  - The mask is causal AND same `doc_ids`. Positions are not reset per document; RoPE stays
    global, as in Llama 3 and OLMo.
- **Forward contract**, which tasks 5–7 must keep:
  - `LLM` takes `document_masking` (interpolated from `common.attention.document_masking` in
    `base.yaml`) and `eos_token_id`.
  - When the switch is on, `LLM.forward` builds one FlexAttention `BlockMask` per forward
    (`create_block_mask`, `B=batch`, `H=None`).
  - It passes it as `block_mask` through `TransformerEncoder.forward` → `TransformerBlock.forward`
    → the attention `Residual` → the attention layer's `forward`. The feed-forward `Residual`
    gets nothing.
  - `block_mask=None` means today's SDPA call, untouched.
  - With a mask, `RoPEAttention` calls flex with the same `scale` QK-norm uses.
  - A planned type raises at build when `document_masking` is on.
- **Flex wrapper:** borrow `_flex_attention` from `src/core/ame.py` on `origin/ame_improve`, an
  unrelated project (take the code, not its design). On
  CUDA it compiles flex when the caller isn't already tracing, and on CPU it makes a bare call.
  Its docstring explains why uncompiled flex is a trap. Also read the `_block_mask` docstring
  there: a `BlockMask` crossing a compile boundary once failed to lower when a sequence dimension
  went dynamic.
- **The tiny_local config:** `tiny_local`'s 16-token sequences rarely contain an EOS (C4
  documents are hundreds of tokens), so `tiny_local_document_masking.yaml` needs a longer
  sequence. Set it in `common` and in both dataloaders' `sequence_length`. Report the fraction
  of sequences that contain a boundary.
- **Checks for the report:**
  - (a) On a packed sequence with the switch on, each document's logits equal that document run
    alone. RoPE is relative, so this holds to float tolerance.
  - (b) The same checkpoint scored by `tiny_local_eval`-style downstream eval gives the same
    scores with the switch on and off (see Cross-cutting issues).
- **Not verified locally:** the compiled path (`compile_blocks_full`, FSDP2, a `BlockMask` as a
  block input) only runs on GPU. `h12_document_masking` is its first compiled run, so write
  "compiled path untested until the h12 run" in "what landed".
- **MFU:** see Cross-cutting issues. The count stays dense, so `h12_document_masking` keeps
  50_000 steps.
- **Combines with tasks 1–3:** works together.
- **As built (2026-11-27, rebased 2026-11-29):**
  - Combines with the looped encoder (check (a) holds on a looped h4). Raises with `qk_clip`
    (line 2); flex's `return_lse=True` could feed QK-Clip later.
  - `block_mask` has no default anywhere on the path, so a later rewrite of `Residual` or the block
    that forgets it fails instead of silently dropping the mask. Tests that call a layer directly
    pass `None`.
  - `RoPEAttention` gets no constructor argument: `_rope_attention` accepts `document_masking` and
    drops it, because the layer only needs the mask it's handed at forward.
  - Check (a) holds to 4e-6 in fp32. In fp64 it's 2e-6 with RoPE and 9e-15 with NoPE everywhere:
    RoPE's sin/cos tables are built in fp32, so relative position is exact only to fp32.
  - Check (b): eval batches are right-padded with id 0, which is EOS, so pad positions become their
    own documents. Real tokens are unaffected (log-probs match off to 4e-6), and scores match.
  - To watch in the h12 run: the `BlockMask` is an input to each compiled block. h12's shapes are
    static (micro 32 × 1023; eval runs under `force_eager`), so the dynamic-shape lowering failure
    in `_block_mask`'s docstring shouldn't trigger. A batch-size ramp would change `B` and might.
    s=1023 also leaves a ragged last 128-block in flex, which costs speed on its own.
  - h12 result (2026-11-29): no lowering failure. Equal FLOPs (dense count) buys 0.006 of loss;
    equal wall time likely doesn't, since 15% more baseline steps is worth ~0.02 by the baseline's own
    stable-phase slope (rough). The step profile splits the overhead into the ragged 1023 length
    (~11 ms) and the uncompiled mask build (~4 ms); see the status row. Both fixed: +1.6% per step now,
    so the 0.006 loss gain likely holds at equal wall time too (rough, by the same slope).
  - For task 5 (flex as well): keep flex's lengths a multiple of 128 (padding in `LLM.forward`
    covers the model input) and build masks through `_create_block_mask`, not eagerly.

#### 5. Indexer sparse attention (tentative)

- **Go/no-go before the prompt is written:** our runs use 256–1024-token sequences, where
  DeepSeek's top-2048 keeps every key. It pays only at long context or with a much smaller k.
  Janek confirms the target sequence length and k first.
- **The type:** a new registered type `dsa`, usable as `type` or through `mix`, with an options
  block `common.attention.dsa` (`AttentionSchema.dsa`).
- **Indexer:**
  - `I(t,s) = Σ_j w_j(t) · ReLU(q_j(t) · k(s))` with a few small heads. The design rule is
    `H_I ≤ 2·c·H` (`documents/notes/long-context-attention.md` §6).
  - Top-k keys per query, ANDed with causal and, when on, with task 4's mask. Compose
    `block_mask.mask_mod` with a top-k `mask_mod`.
- **Training:**
  - The indexer learns by KL to the dense attention distribution, with the main path detached.
  - Inject that loss with an autograd function, in the style of DeepSeek-V3's
    `AddAuxiliaryLoss`, so `trainer.py` is untouched.
  - The dense-warmup → sparse switch is a config value. Use a checkpoint branch, as in
    `tiny_local_wsd_branch`, if it needs two stages.
- **MFU:** a `dsa` layer must report its own cost. Add a hook that `mfu.py` asks each attention
  module for (`origin/ame_improve` has an `attention_score_flops_per_token` one to borrow), and
  count k keys plus the indexer's dense scores.
- **h12 run:** FLOPs-match `n_steps` with that count. It can go either way: k keys cost fewer
  score FLOPs than dense, and the indexer adds its own.
- **Combines:** works with QK-norm, the gate and NoPE (the indexer's keys follow the layer's RoPE
  setting), and with document masking via the AND above.

#### 6. Wider residual stream (tentative)

- **Key:** `common.residual_streams: 1`, a count of residual streams. 1 is today's `Residual`
  path, bit-identical.
- **Structure:** expand after the embedding and collapse before the head. Each sublayer reads a
  learned combination of the streams and writes back with learned weights.
- **Variant:** start from mHC (DeepSeek-V4 `inference/model.py`, 4 streams, Sinkhorn-projected
  mixing). Pick one variant and name it in "what landed". Activation memory grows ×n.
- **What it touches:** `Residual`, `TransformerBlock`, `TransformerEncoder`, `LLM`. It must carry
  task 4's `block_mask`.
- **Residual metrics:** keep the metric names. Define what "residual norm" means with n streams
  (for example, the norm of the input the sublayer reads) and record it.
- **MFU:** the mixing parameters are small 2-D tensors that `mfu.py` would count as 6·P matmuls.
  Correct that if it's off by more than ~1%.
- **h12 run:** FLOPs-match `n_steps` with the corrected count.
- **Combines:** works with every attention switch and document masking. Raises with nGPT.
- **Parallel with 5?** It edits the residual and block classes, which the indexer doesn't
  touch, so it could run beside task 5 once task 4 lands.
- **As built (2026-12-02):**
  - Variant: dynamic mHC as DeepSeek-V4 ships it. The init comes from DeepSeek-V4-Flash's
    released `hc_*_base` tensors (read over HTTP range requests), since neither the paper nor the
    code states one. Every block reading one stream at init (`block_id mod n`) is what breaks
    the symmetry between the copied streams.
  - Weight decay: `h12_chinchilla`'s single AdamW group decays the ±3 bias logits toward 0
    (uniform mixing); `adamw_groups` puts them in the undecayed `vector` group. `fn` is 2-D, so
    under Muon it is a `hidden` matrix (DeepSeek-V4 gives only mHC biases to AdamW).
  - Combines with QK-norm, the gate, NoPE, the looped encoder and MoE (tiny_local runs). With
    document masking, per-document logits equal the document alone (3.6e-6 with 4 streams), and
    `tiny_local_line1_all` trains on CPU through the flex CPU fallback (200 steps, no NaN).
  - nGPT doesn't exist yet, so the raise with nGPT is task 7's: build-time error when
    `ngpt` and `residual_streams > 1` are both on.
  - The compiled path (`compile_blocks_full`, FSDP2) first ran in `h12_profile_wider_residual`:
    clean, but steps are 1.76× the baseline's at h12 (see the status row). So
    `h12_wider_residual` answers loss per FLOP; at equal wall time it would need a fused mHC
    kernel to compete. On the feature_compare2 base (helios) expect ~3.6 h against the
    baseline's 2.46 h (`tleodh72`), so the config sets a 6 h limit instead of the inherited 4 h.
  - Rebased 2026-12-07 onto the 1024-input / feature_compare2 base: with the switch off, the
    tiny_local loss is bit-identical to the base's; n_steps redone as 14,850.
  - h12 result on the old base (`01x3v53e`, duplicate `rpul0fhu` agrees to 1e-4, vs baseline
    `kiu7rawb`, all batch 64, seed 123; their `feature_compare2` tag is wrong, they don't
    compare with that set): `final_ce` 3.0835 vs 3.1063 (−0.023); 5k-step train-loss window means
    −0.053 at 0–5k, −0.027 to −0.029 at 25–45k. By the baseline's stable-phase slope (~0.12 per
    e-fold of steps, rough) that equals 1.2–1.3× the baseline's steps, short of the 1.72× step
    cost: at equal wall time the baseline would be ~0.04 ahead. Run time 3.14 h, step 173.7 ms,
    MFU 16.5%, as profiled.

#### 7. nGPT

- **Key:** `common.ngpt: false`.
- **What nGPT changes** (Loshchilov et al. 2024, arXiv 2410.01131):
  - Embeddings and every matrix are unit-norm along dmodel and renormalized after each
    optimizer step.
  - The hidden state stays on the sphere:
    `h ← norm(h + α_A ⊙ (norm(attn(h)) − h))`, and the same with α_M for the MLP. The α are
    learned per-dimension.
  - No RMSNorm layers.
  - q and k are ℓ2-normalized with a learned `s_qk`, and the softmax scale is `sqrt(dhead)`.
  - `s_u` and `s_v` scale the SwiGLU branches.
  - A learned logit scale `s_z` sits in the head.
  - No weight decay and no warmup; that goes in the configs, not the code. So
    `h12_ngpt.yaml` sets those beside the switch (departures beyond stage 2's switch, `n_steps`
    and tags), and its comment says why. nGPT adds only 1-D scales and drops 1-D norms, so its
    counted FLOPs don't change and it keeps 50_000 steps.
- **The post-step renorm** needs a hook where the optimizer is built, which is line 2's code in
  `main.py` (`optimizer.register_step_post_hook`). Agree with Janek on where it goes. By then
  line 2 has likely landed.
- **FSDP2:** for `o_proj` and `ff_post_act`, dmodel is dim 0, which FSDP2 shards. Their norms
  cross shards; check this.
- **FFN slot:** `s_u` and `s_v` touch line 3's slot. Put them in an nGPT feed-forward class, not
  in `GatedFeedForward`, and raise when `ff_layer_fn` is anything else (for example, MoE).
- **Combines:**
  - Raises with QK-norm (nGPT normalizes q and k itself), the indexer and wider residual.
  - Works with the gate, NoPE and document masking.
- **Size:** this is the largest diff of the line and may be split into two prompts.

### Cross-cutting issues

#### MFU (`src/core/mfu.py`)

It counts 6·P per token over 2-D weights plus dense score FLOPs per `RoPEAttention`, with no
discount for the causal mask.

- **QK-norm** (1-D gains; the norm isn't counted, like RMSNorm today) and **the gate** (a real
  matmul): counted correctly with no change. Task 1 estimates QK-norm's time cost.
- **Document masking:** keep the dense count. The convention already ignores masking, so MFU
  with document masking is dense-equivalent and overstates useful work by up to the score share
  (~10% of FLOPs at h16, seq 1024). Compare throughput with masking on and off in tokens/s. Task
  4 adds one line saying so to the `mfu.py` docstring.
- **Indexer:** reports its own cost (task 5).
- **Wider residual:** check its mixing parameters (task 6).
- **nGPT:** its scales are 1-D, and normalization isn't counted, like RMSNorm today.

#### In-loop downstream eval (`NanoLM` in `src/core/eval.py`)

It calls `model(input_ids)` on right-padded batches whose contexts contain no document
boundaries.

- **Correctness:** with EOS-derived masks, every real token sees the same keys as under plain
  causal attention. The pad id is 0, which is EOS under GPT-NeoX, but pads only change pad
  positions, which are never scored. So no change to `eval.py`.
- **Cost:** eval runs under `force_eager`, so with document masking on it takes flex's unfused
  path, which materializes `[B, H, S, S]` scores. That's ~2 GB fp32 at batch 32, h16, seq 1024.
  It fits, but measure eval time on the first GPU run.
- **Indexer:** same as document masking.
- **Wider residual and nGPT:** no eval-side change.

#### Residual metrics

`Residual` logs residual-stream and update norms per block. Tasks 6 and 7 change what those mean:

- With n streams, there's more than one stream.
- Under nGPT, the stream is unit-norm by construction, so the residual norm is a constant 1 and
  only the update norm says anything.

Keep the metric names and record what each one now measures in "what landed".

#### Compile and GPU

- The CPU acceptance check runs eager. Tasks 4 and 5 add flex paths that only compile on GPU.
  Their `h12_<switch>` run (`compile_blocks_full`, FSDP2 on 2 GPUs) is the first compiled run,
  and they say so in "what landed".
- Because "off" keeps the SDPA call, runs with the switch off need no GPU recheck.

#### Weight decay on new parameters

Line 2's param groups have landed: with `optimizer: adamw_groups`, every 1-D parameter (QK-norm
gains, nGPT's α) goes to the undecayed `vector` group with no change on line 1's side. The default
optimizer, which `h12_chinchilla` uses, still decays everything in one group. nGPT configs set
`trainer.weight_decay: 0`.

#### Other lines and branches

- **Line 3 (MoE)** may touch `TransformerBlock` for aux-loss collection. Keep task 4's change to
  `TransformerBlock.forward` to the extra argument.
