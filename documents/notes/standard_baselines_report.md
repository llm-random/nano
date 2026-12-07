# Standard baselines: AME v4 and dense v3 at h12, h16 and h20

**Status (2026-12-01 09:00 CET): done.** All eleven runs completed and passed their end
checks: the ten baselines and the 4-GPU rerun of dense h20 (Log, 12-01 08:50). LEM's Lustre
was slow to read from about 11-29 evening to about 11-30 13:20 (Log, 11-30 03:20 and 13:35).
- AME trails dense at every size ([below](#ame-against-dense)): +0.070 at h12, +0.032 at
  h16 (+0.033 on 4 GPUs), and at h20 +0.047 against the dense run that did not spike,
  +0.034 and +0.031 against the two that did (4 GPUs, 1 GPU). At h16 and h20 the gap
  narrows through training.
- 1 GPU against 4 GPUs ([below](#1-gpu-against-4-gpus)): a tie in all four pairs, −0.002
  (dense h16), −0.001 (AME h16), +0.000 (AME h20) and −0.003 (dense h20, between the two
  runs that spiked). The GPU count changes no result.
- **Dense h20 at 2⁻⁹ spiked early in two of its three runs:** `dense_h20` (1 GPU) at step
  153, one step after the LR reached its peak, and the 4-GPU rerun (Maciej, 2026-11-30; job
  6469038, `8b4qlmnr`) at steps 145–158. The twin `dense_h20_4gpu` did not. At the end the
  spike still costs 0.017 (`dense_h20`) and 0.013 (rerun): `final_ce` 2.6553 and 2.6533,
  against the twin's 2.6406.
- 4-GPU runs are not deterministic: the rerun is the twin's job submitted again, and its
  losses first differ from the twin's at step 17 (Log, 11-30 13:35).

**The standard AME changed after these runs:** the read gate `Aelem_sig` joined it (Maciej,
2026-12-01; [ame_attention_gate.md](ame_attention_gate.md#outcome-maciej-2026-12-01)), as
recipe v5 on `ame_main` since 2026-12-07 (PR #207). These AME v4 runs are the ungated
reference, and no v5 baseline has run yet. The dense runs stay the standard.

Maciej asked for this on 2026-11-27: run AME and dense at h12, h16 and h20 on LEM, one GPU
each, with the tuned learning rates, the established token budgets and everything else as
in [`configs/standard/`](../../configs/standard/). These are the first runs of recipe v3
(dense) and v4 (AME). They pair with no earlier run, so there is no target value: a run passes
on health checks alone ([comparing-runs.md](../concepts/comparing-runs.md#which-runs-pair)).
The AME and dense runs at one H pair with each other in data order, steps and schedule, so
the gap at each H is a paired gap.

Maciej then asked for a 4-GPU twin of each h16 and h20 run as well: those should finish
sooner, and comparing each pair shows what the GPU count changes
([below](#1-gpu-against-4-gpus)).

## Runs

| Config | Recipe | LR | Tokens (steps) | Micro-batch × steps | Limit | Expected | Job | W&B | State | `final_ce` |
|---|---|---|---|---|---|---|---|---|---|---:|
| `ame_h12` | v4 | 2⁻⁸, banks 4× | 4B (3815) | 32 × 16 | 7 h | ~4.5 h, 3.9 s/step | 6449445 | `b4jgmwco` | COMPLETED 11-27 18:26, 4.34 h | 3.1445 |
| `dense_h12` | v3 | 2⁻⁸ | 4B (3815) | 32 × 16 | 7 h | ~4 h, 3.45 s/step | 6449446 | `m8iemgcw` | COMPLETED 11-27 17:55, 3.77 h | 3.0664 |
| `ame_h16` | v4 | 2⁻⁸, banks 4× | 8B (7630) | 16 × 32 | 24 h | ~15.5 h, 7.1 s/step | 6449447 | `epfihxym` | COMPLETED 11-28 15:21, 15.36 h | 2.8857 |
| `dense_h16` | v3 | 2⁻⁹ | 8B (7630) | 16 × 32 | 24 h | ~14 h, 6.27 s/step | 6449448 | `l8anei0x` | COMPLETED 11-28 13:39, 13.66 h | 2.8467 |
| `ame_h20` | v4 | 2⁻⁸, banks 4× | 16B (15259) | 4 × 128 | 72 h | ~50 h, ~12 s/step | 6449449 | `na8p88rh` | COMPLETED 11-30 17:47, 65.77 h (Lustre stalls) | 2.6914 |
| `dense_h20` | v3 | 2⁻⁹ | 16B (15259) | 4 × 128 | 72 h | ~47 h, ~11 s/step | 6449450 | `98hxvvhv` | COMPLETED 11-30 14:11, 62.11 h (Lustre stalls); blew up at step 153 (Log) | 2.6553 |
| `ame_h16_4gpu` | v4 | 2⁻⁸, banks 4× | 8B (7630) | 4 GPUs × 16 × 8 | 8 h | ~4 h, ~1.85 s/step | 6449479 | `8etlkkts` | COMPLETED 11-27 21:23, 4.20 h | 2.8848 |
| `dense_h16_4gpu` | v3 | 2⁻⁹ | 8B (7630) | 4 GPUs × 16 × 8 | 8 h | ~3.3 h, ~1.5 s/step | 6449480 | `euohd18e` | COMPLETED 11-28 03:32, 3.43 h | 2.8428 |
| `ame_h20_4gpu` | v4 | 2⁻⁸, banks 4× | 16B (15259) | 4 GPUs × 16 × 8 | 24 h | ~14 h, 3.1 s/step | 6449481 | `vmoh0pel` | COMPLETED 11-28 13:48, 13.71 h | 2.6934 |
| `dense_h20_4gpu` | v3 | 2⁻⁹ | 16B (15259) | 4 GPUs × 16 × 8 | 24 h | ~11 h, 2.52 s/step | 6449482 | `epkgui9l` | COMPLETED 11-28 11:22, 11.28 h | 2.6406 |
| `dense_h20_4gpu`, rerun | v3 | 2⁻⁹ | 16B (15259) | 4 GPUs × 16 × 8 | 24 h | ~11.3 h, 2.56 s/step | 6469038 | `8b4qlmnr` | COMPLETED 12-01 00:56, 22.01 h, 11.5 h of it training (Lustre); blew up at steps 145–158 (Log) | 2.6533 |

The first six use one H100 each. The `_4gpu` twins use one whole node each (4 H100), with
FSDP2 and bf16 from its mixed precision; AME's banks are column-sharded over the four GPUs.
The twins come from `66faba7c`; each inherits its 1-GPU config and changes only the parallel
settings. The h20 twins are exactly the 4-GPU recipe h20 had until `ed4dbaef` (smokes: 2.96
and 2.52 s/step, v1). The h16 twins take the settings of the best 4-GPU h16 cell measured
(`configs/ame/h16_4gpu.yaml`).

**Common to the first six:**
- one H100 on LEM, r16-11 excluded;
- seed 123, train `num_workers` 2, batch 512 × 2049 tokens;
- autocast bf16 without FSDP2, `compile_blocks_full`;
- the final checkpoint only.

**Where the code is:** `ed4dbaef` on `ame_main`, which moved h20 onto one GPU. Each cemetery
branch is that commit plus its `generated_configs/` and `exp.job`. W&B project: `nano-ame`.

**Where the expected times come from:**
- h12 and h16: the 60-step smokes of 2026-11-21
  ([standard_models_report.md](archive/standard_models_report.md)). The AME times include v4's
  +4.0% and +4.9% FLOPs.
- h20: estimated from the 1-GPU measurements in
  [ame_optimization_report.md](ame_optimization_report.md), §1.16 and §1.22. The h20 config
  headers show the arithmetic.

Cemetery clones, under `/lustre/pd03/plgrid/plgllmefficont3/nano/plgmstefaniak/llmrandom_cemetery/`:

| Config | Branch and clone |
|---|---|
| `ame_h12` | `std_ame_h12_lr8_v4_2026-11-27_01-40-24` |
| `dense_h12` | `std_dense_h12_lr8_v3_2026-11-27_01-40-43` |
| `ame_h16` | `std_ame_h16_lr8_v4_2026-11-27_01-41-00` |
| `dense_h16` | `std_dense_h16_lr9_v3_2026-11-27_01-41-18` |
| `ame_h20` | `std_ame_h20_lr8_v4_2026-11-27_01-41-36` |
| `dense_h20` | `std_dense_h20_lr9_v3_2026-11-27_01-41-52` |
| `ame_h16_4gpu` | `std_ame_h16_lr8_v4_4gpu_2026-11-27_01-57-38` |
| `dense_h16_4gpu` | `std_dense_h16_lr9_v3_4gpu_2026-11-27_01-58-00` |
| `ame_h20_4gpu` | `std_ame_h20_lr8_v4_4gpu_2026-11-27_01-58-20` |
| `dense_h20_4gpu` | `std_dense_h20_lr9_v3_4gpu_2026-11-27_01-58-37` |

## AME against dense

At each H the two runs share data order, steps and schedule, so the gap is paired: the mean
of (AME − dense) `steps/train/loss` over the last 500 steps (`scripts/paired_gap.py`, on
branch `bank_sigma_grid`). The 4-GPU twins pair with each other the same way.

| Pair | AME `final_ce` | dense `final_ce` | Δ `final_ce` | Paired gap, last 500 | v2's paired gap |
|---|---:|---:|---:|---:|---:|
| h12, 1 GPU | 3.1445 | 3.0664 | +0.078 | +0.070 | +0.047 |
| h16, 1 GPU | 2.8857 | 2.8467 | +0.039 | +0.032 | |
| h16, 4 GPUs | 2.8848 | 2.8428 | +0.042 | +0.033 | |
| h20, 1 GPU | 2.6914 | 2.6553 | +0.036 | +0.031 (dense spiked) | |
| h20, 4 GPUs | 2.6934 | 2.6406 | +0.053 | +0.047 | |
| h20, 4 GPUs, dense rerun | 2.6934 | 2.6533 | +0.040 | +0.034 (dense spiked) | |

- **h16 and h20, 4 GPUs** (2026-11-28 13:48): AME trails dense at both, beyond the 0.022
  band. Unlike h12, the gap narrows through the second half: at h16 +0.064, +0.049, +0.036
  in quarters 2–4, at h20 +0.087, +0.070, +0.052. Each `final_ce` gap agrees with its
  train-loss gap within precision. At h20 this is the clean pair, since dense's 1-GPU run
  blew up at step 153 ([below](#1-gpu-against-4-gpus)).
- **h16, 1 GPU** (2026-11-28 15:21): +0.032, the 4-GPU pair's gap to within 0.001, and
  quarter by quarter too: +0.040, +0.066, +0.051, +0.036 against +0.046, +0.064, +0.049,
  +0.036.
- **h20, 1 GPU** (2026-11-30 17:47): +0.031, 0.016 below the 4-GPU pair's +0.047. AME's
  1-GPU run ties its twin, so the difference is what dense's 1-GPU spike still costs: in
  quarters 2–4 this pair reads +0.062, +0.051, +0.036, the 4-GPU pair +0.087, +0.070,
  +0.052, and dense's spike cost +0.025, +0.019, +0.017 ([below](#1-gpu-against-4-gpus)).
- **h20, 4 GPUs, against the rerun** (2026-12-01 00:56): +0.034, against a dense run that
  blew up as well (steps 145–158). Quarters 2–4 read +0.068, +0.055, +0.039; the rerun's
  spike costs +0.019, +0.015, +0.013 against the twin.
- **Which h20 gap to quote:** +0.047 compares the two models where dense did not spike;
  +0.031 and +0.034 include the spike, which hit two of the three dense h20 runs (three of
  four with S1c-D's 2⁻⁹ run, Log 11-30 13:35). AME trails beyond the band either way.

- **h12:** AME trails dense, as it did in v2 (`4fknyjba` against `p15ixjnf`), and the gap is
  0.023 wider. That is about one AME noise band (0.022), so one run per model cannot tell
  whether v4 widened it.
  - The gap reaches its level by about step 1000 and stays there: +0.068 to +0.070 in each of
    the last three quarters. In v2 it was still growing at the end: +0.031 at steps
    1500–2000, +0.048 at 3500–3815.
  - AME's loss spiked by about 0.1 at steps 484–486. The gap was back on its trend within
    100 steps, so the spike does not explain it.
  - Across versions the data order differs (the v3 holdout), so these levels are unpaired.
    Over the last 500 steps AME moved from 3.1152 (v2) to 3.1086 (v4), and dense from
    3.0681 to 3.0388.
- **`final_ce` compares within a version only** (Maciej, 2026-11-27). The logged config keys
  are the same in v2 and v3 (`holdout: eval`, 262,144 rows, 8,192 samples), but PR #200
  (`c8338622`) changed what they select: v2 held out the corpus tail, one crawl and an easy
  one; v3 holds out the end of each of 64 equal segments.
  - That is why both models' `final_ce` is about 0.1 higher than in v2, and why the v2
    column above is the train-loss gap only.
  - On the new holdout the `final_ce` gap (+0.078) agrees with the train-loss gap (+0.070)
    within `final_ce`'s precision (±0.008 per run). On v2's tail they disagreed: +0.071
    against +0.047.

## 1 GPU against 4 GPUs

A twin and its 1-GPU run start from the same weights: every rank builds the whole model from
the seed before FSDP2 shards it (`main.py`), and the banks' column shards slice the full draw.
They read the same batches in the same order (`world_size_independent`). What differs is
numerics:

| | 1 GPU | 4 GPUs |
|---|---|---|
| bf16 from | autocast (fp32 weights, bf16 casts per op) | FSDP2's MixedPrecisionPolicy |
| AME banks | whole, hand-managed path | column-sharded over the 4 GPUs |
| micro-batch | 16 at h16, 4 at h20 | 16 |
| gradient sum | over micro-batches | over micro-batches, then over 4 ranks |

- **The measure:** the paired gap, the mean of (4 GPU − 1 GPU) `steps/train/loss` over the
  last 500 steps (`scripts/paired_gap.py`, on branch `bank_sigma_grid`), with the `final_ce`
  difference (±0.016) beside it.
- **The step-0 loss** may differ in its last digits, because the precision path differs.
- **The band:** a difference under 0.022 is a tie for AME (the h12 band; none is measured at
  h16 or h20). Dense has no band; a dense gap is read with its loss curves
  ([comparing-runs.md](../concepts/comparing-runs.md#when-a-difference-is-a-tie)).

| Pair | 1 GPU `final_ce` | 4 GPUs `final_ce` | Δ `final_ce`, 4 − 1 | Paired gap, last 500 | s/step, 1 GPU → 4 GPUs | Peak memory per GPU, 1 → 4 GPUs |
|---|---:|---:|---:|---:|---|---|
| dense h16 | 2.8467 | 2.8428 | −0.004 | −0.002 | 6.15 → 1.53 (4.0×) | 41.8 → 35.7 GiB |
| AME h16 | 2.8857 | 2.8848 | −0.001 | −0.001 | 6.95 → 1.87 (3.7×) | 72.6 → 45.9 GiB |
| dense h20 | 2.6553 | 2.6406 | −0.015 | −0.017 (1-GPU run spiked) | 11.37 → 2.56 (4.4×) | 23.4 → 50.9 GiB |
| dense h20, rerun (both spiked) | 2.6553 | 2.6533 | −0.002 | −0.003 | 11.37 → 2.59 (4.4×) | 23.4 → 50.9 GiB |
| AME h20 | 2.6914 | 2.6934 | +0.002 | +0.000 | 12.46 → 3.08 (4.0×) | 67.8 → 66.6 GiB |

- **dense h16: a tie** (2026-11-28 13:39). The paired gap is −0.001 to −0.002 in each of the
  last three quarters, and the `final_ce` difference is well inside its precision. The twin
  ran lower mainly in the first 100 steps (−0.068). On 4 GPUs the run took 3.43 h instead of
  13.66 h, the same GPU-hours, with 6 GiB less memory per GPU.
- **AME h16: a tie** (2026-11-28 15:21). The paired gap shrinks toward zero: −0.013, −0.004,
  −0.003, −0.002 by quarter. On 4 GPUs the run took 4.20 h instead of 15.36 h, 9% more
  GPU-hours (16.8 against 15.4), with 26.7 GiB less memory per GPU.
- **AME h20: a tie** (2026-11-30 17:47). The paired gap closes from −0.050 in the first 100
  steps and −0.010 in quarter 1 to within ±0.0005 per 1000 steps from step 5000 on, and is
  +0.0001 over the last 500. At their median pace both need about the same GPU-hours (52.8
  on 1 GPU, 52.2 on 4), with about the same memory per GPU.
- **So the GPU count changes neither model's result**, at h16 or at h20 (dense h20 compared
  between its two runs that spiked, below), and at h16 the AME − dense gap is the same from
  either pair ([above](#ame-against-dense)).
- **dense h20: −0.017, mostly what the 1-GPU run's spike still costs** (2026-11-30 14:11).
  The 1-GPU run blew up at step 153 (Log, 2026-11-28 11:22). Its gap to the twin (1 − 4)
  shrank from +0.84 at steps 100–499 to +0.085 at 1000–1999, +0.036 at 3000–3999 and
  +0.022 at 6000–6999, then levelled off: +0.018 at 10000–10999, +0.016 at the end.
  - **The rerun settles it** (2026-12-01 00:56). It blew up as well, at steps 145–158 (Log,
    2026-11-30 13:35), and ended 0.013 behind the twin. That cost decayed as the 1-GPU
    run's did: +0.97 at steps 100–499, +0.071 at 1000–1999, +0.022 at 4000–4999, +0.014
    at 10000–10999, +0.013 at the end.
  - Against `dense_h20`, the other run that blew up, the rerun ends at −0.003 (4 − 1):
    −0.014 at steps 1000–1999, then closing. A tie, as at h16. So of the −0.017, 0.013 is
    the spike; the other 0.003 is the GPU count or the two spikes' difference, which these
    runs cannot separate.
  - AME − dense at h20 carries the same cost wherever dense spiked: +0.031 (1 GPU) and
    +0.034 (against the rerun), against +0.047 with the twin ([above](#ame-against-dense)).
  - Speed: at their median pace the 1-GPU run needs 48.2 GPU-hours and the twin 43.4, 10%
    fewer; the 1-GPU run's 62.11 h of wall time include the Lustre stalls. The twin's
    micro-batch of 16 (against 4) costs more memory per GPU.

## How each run is checked

- **Start, about 20 minutes after the job starts** (one check):
  - the step-0 loss is about 11.2 (smokes: AME 11.25, dense 11.19–11.25);
  - s/step is within 10% of the expected value;
  - no NaN;
  - AME logs its readouts;
  - peak memory: AME h16 is the tightest. Its v1 smoke peaked at 72.2 GiB, and v4's wider
    feed-forward adds about 1.4 GiB, an estimate, of 79.2.
- **End:** `final_ce` is logged. A job that fails at the end-of-run checkpoint save after
  `final_ce` is "done, then quota": its result stands
  ([settle_runs_report.md](archive/settle_runs_report.md#runs)).
- **If AME h16 runs out of memory:** resubmit at micro-batch 8 (`gradient_accumulation_steps:
  64`). The data order does not change with the micro-batch.

## Risks

- **LEM file quota.** On 2026-11-27 the project held 950,076 files, over the 900,096 soft
  limit, with 5d19h of grace left, so the grace ends about 2026-12-02 20:40.
  - After that, new files fail: a run that ends later loses its final checkpoint, but not
    its `final_ce`.
  - The h20 runs take about 2 days, so they must start by about 2026-11-30 to finish before
    then.
  - The admins have announced a 200,000-file quota
    ([lem_file_quota_request.md](lem_file_quota_request.md)). Once it applies, a job dies as
    soon as it creates a file.
  - On 2026-12-01 every run of this report had ended and saved its checkpoint, so the quota
    now matters only for new runs (939,702 files at 08:50).
- **GitHub from LEM.** `github.com:22` refused mid-submission, so `ame_h16` and `dense_h20` were
  cloned over `ssh.github.com:443`. LEM's own `github.com` host keys were written under that
  name to `…/nano/plgmstefaniak/known_hosts_github443`; `$HOME` is full.

## Log

- **2026-11-27, 01:15–01:46.**
  - h20 moved to one GPU (`ed4dbaef`): micro-batch 4 for both models, no FSDP2, a 3-day
    limit.
  - The six configs composed and passed run_exp's checks;
    [tests/test_data_order.py](../../tests/test_data_order.py) passed, 21 tests.
  - The local halves ran from a clean worktree with the secrets unset and pushed 01:40–01:42.
    Each branch is `ed4dbaef` plus its generated files.
  - The six clones were checked: the head, a sparse checkout, no Slurm log, no live secret
    line, the `#SBATCH` lines and the config values.
  - All six went to `sbatch` from one shell that read the W&B key from stdin.
  - 101 jobs were pending in the partition.
- **2026-11-27, 01:50–02:10.**
  - The 4-GPU twins were written (`66faba7c`). Resolved, the h20 twins equal the 4-GPU files
    at `19d4d83e` except in name, tags and job name. Each twin differs from its 1-GPU config
    only in the parallel settings. [tests/test_data_order.py](../../tests/test_data_order.py):
    25 passed.
  - The local halves pushed 01:57–01:58. The four clones were made over `ssh.github.com:443`
    and checked.
  - At about 02:00 all four `sbatch` calls failed with "Unable to contact slurm controller". At
    02:03 `scontrol ping` reported both controllers DOWN (`slurm-1`, `slurm-2`), and
    `slurm-db` timed out.
  - A retry loop then submitted the four once `squeue` answered again. It skipped any job
    name already in the queue, so a lost reply could not make a duplicate.
- **2026-11-27, 02:15.** The controller answered, and the loop queued the twins as jobs
  6449479–6449482. The six 1-GPU jobs were still queued after the outage, and each of the
  ten job names appears in the queue exactly once.
- **2026-11-27, 14:06–14:35.** Both h12 jobs started on node r14-3, at 14:06 and 14:08: two
  days before Slurm's estimate of 11-29 03:20. Both passed the start check:

  | | `ame_h12` (`b4jgmwco`) | `dense_h12` (`m8iemgcw`) |
  |---|---|---|
  | step-0 loss | 11.1875 | 11.25 |
  | s/step, median from step 20 (expected) | 3.876 (3.9) | 3.388 (3.45) |
  | non-finite loss | none, to step 283 | none, to step 319 |
  | clipping | none (`clip_factor` 1) | none |
  | eval loss at step 200 | 4.53 | 5.09 |
  | AME readouts | logged: α, β, τ, entropy, top-8 mass, horizon | |

  - Setup took 5.7 and 3.4 minutes, most of it building the eval and train holdouts.
  - The bank LR is 4× the LR, as configured.
  - MFU is not logged: LEM's GPUs report as `NVIDIA H100`, a name
    [src/core/mfu.py](../../src/core/mfu.py) does not know. tokens/s is logged: AME 270k,
    dense 309k.
  - At the mean s/step with evals (4.03 and 3.60), AME ends about 18:30 and dense about
    18:00.
- **2026-11-27, 17:11–17:40.** `ame_h16_4gpu` (`8etlkkts`) started on node r14-1 at 17:11
  and passed the start check:
  - step-0 loss 11.25;
  - 1.873 s/step, the median from step 20 (expected ~1.85);
  - no non-finite loss, to step 473;
  - clipping only in the first 98 steps (35 of them), as the h12 runs clip only in their
    first 28; eval loss 3.92 at step 400;
  - the banks hold 0.412B parameters per GPU.
  - Of the AME readouts, α, β, τ and horizon are logged. Attention entropy and top-8 mass are
    not, a known gap of sharded runs, so the 1-GPU against 4-GPU comparison cannot use them.
  - At the mean s/step with evals (2.00), it ends about 21:30.
- **2026-11-27, 17:55.** `dense_h12` completed in 3.77 h and passed the end check:
  - `final_ce` 3.0664 over 8,192 samples;
  - the mean train loss over the last 500 steps is 3.0388;
  - all 3815 steps logged, with no non-finite loss;
  - peak memory 51.6 GiB;
  - the final checkpoint is saved (`checkpoint/6449446/0/step_3814/`), and the log shows no
    error.
- **2026-11-27, 18:26.** `ame_h12` completed in 4.34 h and passed the end check:
  - `final_ce` 3.1445 over 8,192 samples;
  - all 3815 steps logged, with no non-finite loss; two loss spikes of about 0.1, at steps
    484–486 ([AME against dense](#ame-against-dense));
  - peak memory 70.5 GiB;
  - the final checkpoint and the bank state (11.1 GB) are saved, and the log shows no error.
- **2026-11-27, 21:23.** `ame_h16_4gpu` completed in 4.20 h and passed the end check:
  - `final_ce` 2.8848 over 8,192 samples;
  - the mean train loss over the last 500 steps is 2.8356;
  - all 7630 steps logged, with no non-finite loss and no spike after step 100;
  - 1.872 s/step, the median;
  - peak memory 45.9 GiB per GPU;
  - the sharded checkpoint and the four bank shards (23 GB in all) are saved, and the log
    shows no error.
  - Its 1-GPU pair, `ame_h16`, is still queued; the comparison waits for it.
- **2026-11-28, 00:00–00:45.** The other seven jobs started between 00:00 and 00:06. The
  three 1-GPU runs `ame_h16`, `dense_h16` and `dense_h20` share node r18-10. All seven passed
  the start check:

  | Config | W&B | Step-0 loss | s/step, median from step 20 (expected) | Last clipped step | Ends about |
  |---|---|---:|---|---:|---|
  | `ame_h16` | `epfihxym` | 11.25 | 6.948 (7.1) | 110 | 11-28 15:20 |
  | `dense_h16` | `l8anei0x` | 11.1875 | 6.151 (6.27) | 99 | 11-28 13:40 |
  | `ame_h20` | `na8p88rh` | 11.125 | 12.45 (~12) | 115 | 11-30 07:00 |
  | `dense_h20` | `98hxvvhv` | 11.25 | 11.37 (~11) | 115 | 11-30 02:15 |
  | `dense_h16_4gpu` | `euohd18e` | 11.1875 | 1.530 (~1.5) | 121 | 11-28 03:35 |
  | `ame_h20_4gpu` | `vmoh0pel` | 11.125 | 3.080 (3.1) | 108 | 11-28 13:45 |
  | `dense_h20_4gpu` | `epkgui9l` | 11.25 | 2.560 (2.52) | 135 | 11-28 11:25 |

  - No run has a non-finite loss, and each clips only in warmup.
  - Each twin's step-0 loss equals its 1-GPU run's, as the shared initialization predicts.
  - The 1-GPU AME runs log every readout. `ame_h20_4gpu` logs α, β, τ and horizon, but not
    entropy or top-8 mass.
  - `ame_h16`, the tightest run in memory, has passed 221 steps and two evals. Peak memory
    is logged only at the end.
  - The end times assume a mean s/step 4% over the median, as in `ame_h16_4gpu`. The 1-GPU
    h20 runs take about 55 h and 50 h, inside their 72 h limit.
  - The LEM file quota at 00:32: 920,963 files, 48k fewer than on 11-27 at 12:19, and still
    over the soft limit. Its grace ends 12-02 20:43, after the last run's expected end.
- **2026-11-28, 03:32.** `dense_h16_4gpu` completed in 3.43 h and passed the end check:
  - `final_ce` 2.8428 over 8,192 samples;
  - the mean train loss over the last 500 steps is 2.8028;
  - all 7630 steps logged, with no non-finite loss and no spike after step 100;
  - 1.529 s/step, the median;
  - peak memory 35.7 GiB per GPU;
  - the sharded checkpoint is saved (`checkpoint/6449480/0/step_7629/`, 5 files, 4.0 GB), and
    the log shows no error.
  - Both h16 twins are now done. Their 1-GPU runs are a quarter of the way through, and so far
    each twin sits a little below its 1-GPU run: over the latest 500 steps both have logged,
    the gap is −0.003 for dense (steps 1480–1979) and −0.007 for AME (steps 1258–1757). Both
    are well inside 0.022. The comparison itself uses the last 500 steps of training.
  - The LEM file quota at 03:35: 923,099 files; the grace still ends 12-02 20:43.
- **2026-11-28, 11:22.** `dense_h20_4gpu` completed in 11.28 h and passed the end check:
  - `final_ce` 2.6406 over 8,192 samples;
  - the mean train loss over the last 500 steps is 2.5962;
  - all 15259 steps ran, with no non-finite loss and no spike after step 100. W&B has no row
    for step 1668, and neither does `ame_h20_4gpu`'s history; the h16 twins miss none;
  - 2.560 s/step, the median;
  - peak memory 50.9 GiB per GPU;
  - the sharded checkpoint is saved (`checkpoint/6449482/0/step_15258/`, 5 files, 7.0 GB), and
    the log shows no error.
- **2026-11-28, 11:22–11:50. Its 1-GPU pair, `dense_h20` (`98hxvvhv`), blew up at step 153**,
  one step after the LR reached its peak (1.95e-3 from step 152; warmup is 152 steps). Found
  by comparing the pair.
  - The loss rose from 5.41 (steps 140–152) to 8.50 at step 157, while the twin's kept
    falling, to 5.25 at step 158. The gradient norm was 3.0–7.7 at steps 153–160 (clip
    factor down to 0.21). The run clipped 22 steps after step 140 (148–219); no other run of
    the ten has clipped any.
  - Its gradient norm was already about twice the twin's just before: 0.84–1.34 against
    0.41–0.79 at steps 148–152.
  - It has been recovering since. The mean gap (1 GPU − 4 GPU) per 250 steps: +0.71 at
    250–499, +0.074 at 1500–1749, +0.046 at 2500–2749, +0.036 at 3250–3499, narrowing by
    about 0.004 per 250 steps lately. No gradient norm above 1 since step 400.
  - The start check, at about step 140, came just before it.
  - The other three pairs track closely. Over the latest 500 steps both runs logged,
    4 GPU − 1 GPU is −0.001 for dense h16 (steps 6035–6534), −0.002 for AME h16
    (5300–5799) and −0.002 for AME h20 (2748–3247).
  - The LEM file quota at 11:36: 923,820 files; the grace still ends 12-02 20:43. LEM's GPU
    budget is 31% used (31,206 of 100,000 h).
- **2026-11-28, 13:39.** `dense_h16` completed in 13.66 h and passed the end check:
  - `final_ce` 2.8467 over 8,192 samples;
  - the mean train loss over the last 500 steps is 2.8045;
  - all 7630 steps logged, with no non-finite loss and no spike after step 100;
  - 6.151 s/step, the median;
  - peak memory 41.8 GiB;
  - the final checkpoint is saved (`checkpoint/6449448/0/step_7629/`, 2 files, 4.0 GB), and
    the log shows no error.
  - With it, dense h16's 1-GPU against 4-GPU comparison is complete: a tie
    ([above](#1-gpu-against-4-gpus)).
  - The LEM file quota at 13:42: 924,173 files.
- **2026-11-28, 13:48.** `ame_h20_4gpu` completed in 13.71 h and passed the end check:
  - `final_ce` 2.6934 over 8,192 samples;
  - the mean train loss over the last 500 steps is 2.6435;
  - all 15259 steps ran, with no non-finite loss; W&B lacks step 1668, as for
    `dense_h20_4gpu`;
  - the one flagged spike, at step 6240 (+0.10 over the median), is a hard batch: the dense
    twin's loss rises at the same step, and the AME − dense gap is 0.083–0.085 before and
    after it;
  - 3.080 s/step, the median;
  - peak memory 66.6 GiB per GPU;
  - the sharded checkpoint and the four bank shards (36 GB in all) are saved, and the log
    shows no error.
  - With it, both 4-GPU pairs are complete: AME trails dense by +0.033 at h16 and +0.047 at
    h20 ([above](#ame-against-dense)).
  - Its 1-GPU pair, `ame_h20`, is at step 3900 of 15259 and tracks it: −0.001 over steps
    3398–3897.
  - The LEM file quota at 13:58: 924,199 files.
- **2026-11-28, 15:21.** `ame_h16` completed in 15.36 h and passed the end check:
  - `final_ce` 2.8857 over 8,192 samples;
  - the mean train loss over the last 500 steps is 2.8369;
  - all 7630 steps logged, with no non-finite loss and no spike after step 100;
  - 6.951 s/step, the median;
  - peak memory 72.6 GiB, 0.4 GiB over the v1 smoke's 72.2 (the estimate was +1.4);
  - the final checkpoint (4.3 GB) and the bank state (19.8 GB) are saved, and the log shows
    no error.
  - With it, h16 is complete: 1 GPU ties 4 GPUs for both models, and AME trails dense by
    +0.032 on 1 GPU and +0.033 on 4 ([above](#1-gpu-against-4-gpus)).
  - The LEM file quota at 15:31: 924,235 files.
- **2026-11-30, 00:59. Rerun of dense h20, on 4 GPUs.** Maciej chose this over a 1-GPU rerun
  of `dense_h20`. Job 6469038 is the same `exp.job` submitted again from the twin's clone
  (`std_dense_h20_lr9_v3_4gpu_2026-11-27_01-58-37`, head `4f464f5`, unchanged), so code,
  config, seed and data order equal `epkgui9l`'s.
  - The new job ID gives it its own checkpoint directory. `checkpoint.load.path` is null and
    `new_wandb_job` is true, so it starts at step 0 in a new W&B run, under the same name.
  - The W&B key went over stdin.
  - **What it can show:** whether dense h20 at 2⁻⁹ also blows up on 4 GPUs, which would put
    the episode on the recipe rather than on the 1-GPU path. If it stays clean, it gives the
    spread between two same-config 4-GPU runs (paired against `epkgui9l`) and a second
    AME − dense gap at h20 (paired against `vmoh0pel`).
  - **The start check adds one test:** whether its losses equal `epkgui9l`'s step for step.
    If they do, 4-GPU runs are deterministic, and the rerun can only repeat `epkgui9l`.
- **2026-11-30, 03:20–03:50. LEM's Lustre reads slowly; the rerun is stuck loading
  PyTorch.**
  - The rerun started at 02:56 on r16-16 and has not reached training. `torchrun` waits in
    `cl_sync_io_wait`, a Lustre read: 74 MB read in 34 min, 128 KB in the last 30 s, no GPU
    memory used, nothing in the log after the pixi line.
  - File lookups are fast, but reads are not. On the login node, `import torch` from the same
    pixi env did not finish in 60 s, and whole-file reads of `libtorch_cuda.so`, NCCL,
    cuBLAS-Lt and cuDNN did not finish in 90 s. Reading 1 MB from each of the eight OST
    objects of `libnccl.so.2` took 2.5 s on OST0000 and 2.2 s on OST0002, and 5–40 ms on
    the other six. The OSTs are 59–65% full, the MDT 95%. The env is unchanged since
    2026-04-25.
  - The two 1-GPU h20 runs stall in data loading. Their median step is unchanged (11.4 and
    12.5 s), but some steps now wait up to 525 s. Their mean over 1000 steps rose from about
    11.7 and 12.8 s to 45 and 35 s from about step 13000 (11-29 evening), and to 68 and 64 s
    over the last hour.
  - At the last hour's rate `dense_h20` (902 steps left) ends about 20:35, inside its limit
    (12-01 00:04). `ame_h20` (1823 steps left) would end about 12-01 12:00, 12 h past its
    limit (12-01 00:01). It makes it only if reads recover to normal by about 21:00 tonight.
    A run killed at the limit logs no `final_ce` and keeps nothing, since only the final
    checkpoint is saved, and the code saves nothing on Slurm's signal.
  - The limit is the partition's maximum (`MaxTime=3-00:00:00`); only the admins can extend
    it.
  - The rerun keeps its node. Once reads recover it starts by itself, and it needs about
    11 h of its 24 h limit (until 12-01 02:56).
- **2026-11-30, 06:40. The rerun is past PyTorch but not yet training.**
  - Its ranks finished importing at about 06:07, 3 h 11 min after the job started (the twin
    took under a minute), then created W&B run `8b4qlmnr` and the model. Since 06:12 they
    build the data index (the `holdout` lines): the twin took 4 min from that point to step
    0, and the rerun had been at it 29 min. Its ranks read 80–150 KB/s each, so it is slow,
    not hung.
  - Once it trains it will probably stall as well: the stalls come from reading data, and it
    reads as much per step as the 1-GPU runs, in a quarter of the compute time. It finishes
    inside its limit (12-01 02:56) only if reads recover by about 15:00 today.
  - `dense_h20` at step 14555 (704 left): 31 s/step over its last 20 steps, 40 over 100 and
    57 over 400, so it ends between about 13:00 and 18:00, inside its limit.
  - `ame_h20` at step 13585 (1674 left): 28, 70 and 54 s/step over its last 20, 100 and 400
    steps. With 17.3 h left it needs 37 s/step or less on average; at 54 s/step it would end
    about 12-01 07:50, 8 h past its limit.
  - The grant has used 31,413 of its 100,000 GPU-h (31.4%); the stuck rerun bills 4 GPU-h an
    hour. Files: 938,135 (soft limit 900,096, grace until 12-02 20:43).
- **2026-11-30, 13:35. The rerun trains, and it blew up at steps 145–158, as `dense_h20`
  did.**
  - Reads recovered by about 13:20. The rerun's data index took from 06:12 to 13:19 (the
    twin's: 3 min), and its first step ran at 13:26. It runs at 2.59 s/step, the twin's pace,
    so it ends about 00:25, inside its limit (12-01 02:56). The 1-GPU runs are back to 11.4
    and 12.5 s/step: `dense_h20` (175 steps left) ends about 14:10, `ame_h20` (1167 left)
    about 17:40, inside its limit (12-01 00:01). No limit needs extending.
  - **Not deterministic.** The step-0 losses are equal (11.25); the losses first differ at
    step 17 (7.59 against 7.63). 45 of the first 166 steps have equal loss, and none has an
    equal gradient norm. Two 4-GPU runs of one job do not repeat each other, so the rerun is a
    second sample of the recipe.
  - **The episode**, train loss (gradient norm):

    | Step | `dense_h20`, 1 GPU | `dense_h20_4gpu`, twin | Rerun |
    |---:|---:|---:|---:|
    | 140 | 5.50 (0.64) | 5.47 (0.53) | 5.59 (0.51) |
    | 145 | 5.44 (0.65) | 5.50 (0.57) | 5.59 (1.41) |
    | 149 | 5.41 (0.61) | 5.47 (0.60) | 7.00 (2.78) |
    | 152 | 5.59 (1.17) | 5.44 (0.48) | 7.94 (4.32) |
    | 154 | 6.22 (4.67) | 5.38 (0.29) | 8.38 (8.92) |
    | 157 | 8.50 (3.79) | 5.31 (0.49) | 7.69 (2.08) |
    | 160 | 7.84 (4.62) | 5.19 (0.26) | 7.25 (0.89) |
    | 165 | 7.19 (0.85) | 5.16 (0.54) | 7.09 (0.77) |

    The rerun clipped from step 145 (clip factor 0.71) and hardest at step 154 (0.11), two
    steps after the LR reached its peak (1.95e-3 at step 152).
  - **Early spikes are not new at h20.** In the sweep that chose 2⁻⁹ (S1c-D, 4 GPUs,
    [stage_1c_report.md](archive/stage_1c_report.md)), the 2⁻⁹ run spiked at steps 264–290
    and the 2⁻¹⁰ run at steps 140–165 and 452–458; 2⁻⁹ still ended 0.0039 ahead. Of the
    four full dense h20 runs at 2⁻⁹, S1c-D's and the three here, three have spiked early.
  - **What the rerun measures now:** against its twin, what an early spike still costs at the
    end, on the same GPU count; against `dense_h20`, the GPU count between two runs that both
    spiked, at different steps and heights.
- **2026-11-30, 14:11. `dense_h20` completed in 62.11 h and passed the end check:**
  - `final_ce` 2.6553, the same in the Slurm log and in W&B;
  - 15258 of 15259 steps logged, step 1668 missing, as in the twin's history; no non-finite
    loss; step-0 loss 11.25;
  - all 28 spike steps fall in the one episode, steps 153–180; the gradient norm peaked at
    7.68 at step 155 and stayed under 1 after step 400;
  - 11.37 s/step, the median; peak memory 23.4 GiB;
  - the checkpoint is saved (`checkpoint/6449450/0/step_15258/`, 2 files, 7.0 GB), and the
    log shows no error, only a rendezvous heartbeat warning at 11-29 21:46, during the
    Lustre stalls.
  - Against its twin (4 − 1): `final_ce` −0.015, paired gap −0.017 over the last 500 steps;
    by quarter −0.159, −0.025, −0.019, −0.017 ([above](#1-gpu-against-4-gpus)).
- **2026-11-30, 17:47. `ame_h20` finished after 65.75 h, and passed the W&B half of its end
  check:**
  - `final_ce` 2.6914;
  - 15258 of 15259 steps logged, step 1668 missing, as in the other h20 runs; no non-finite
    loss; step-0 loss 11.125, its twin's;
  - two loss spikes, at steps 776 and 780, each about 0.1 over the median of the 50 steps
    before; the gradient norm at most 1.45 after step 100 (step 115);
  - 12.46 s/step, the median; peak memory 67.8 GiB.
  - The other half, the checkpoint and the log, waits: LEM's login node has refused ssh
    since 17:46 (`Connection refused`). W&B still receives the rerun's steps, so the jobs
    run.
  - Against its twin (4 − 1): `final_ce` +0.002, paired gap +0.0001 over the last 500 steps;
    by quarter −0.010, −0.0003, −0.0001, −0.0003: a tie.
  - Against `dense_h20` (AME − dense, 1 GPU): `final_ce` +0.036, paired gap +0.031; by
    quarter −0.062, +0.062, +0.051, +0.036 ([above](#ame-against-dense)).
- **2026-12-01, 08:50. Both remaining jobs completed. The rerun passed its end check, and
  `ame_h20` the Slurm half of its own.** By 08:48 LEM's login node took ssh again.
  - `ame_h20` (6449449): COMPLETED 11-30 17:47:22 after 65.77 h, exit 0. The log has
    `final_ce` 2.69140625, W&B's value, and peak memory 67.81 GiB. The checkpoint (7.4 GB)
    and the bank state (30.9 GB) are saved, 36 GB in all, and the log shows no error.
  - The rerun (6469038, `8b4qlmnr`): COMPLETED 12-01 00:56 after 22.01 h, exit 0. It
    trained from 11-30 13:26, for 11.5 h, after 10.5 h waiting on Lustre.
    - `final_ce` 2.6533, the same in the Slurm log (all four ranks) and in W&B;
    - 15258 of 15259 steps logged, step 1668 missing, as in the other h20 runs; no
      non-finite loss; step-0 loss 11.25;
    - all 29 spike steps fall in the one episode, steps 146–177; the loss peaked at 8.38 and
      the gradient norm at 8.92, both at step 154; the gradient norm stayed under 1 after
      step 191;
    - 2.588 s/step, the median (the twin: 2.560); peak memory 50.9 GiB per GPU, as the
      twin;
    - the sharded checkpoint is saved (`checkpoint/6469038/0/step_15258/`, 4 shards,
      7.0 GB), and the log shows no error.
  - Against its twin (rerun − twin, both 4 GPUs): `final_ce` +0.013, paired gap +0.013 over
    the last 500 steps; by quarter +0.164, +0.019, +0.015, +0.013. This is what the spike
    still costs at the end, on the same GPU count.
  - Against `dense_h20` (4 − 1, both blew up): `final_ce` −0.002, paired gap −0.003; by
    quarter +0.006, −0.006, −0.004, −0.004: a tie ([above](#1-gpu-against-4-gpus)).
  - Against `ame_h20_4gpu` (AME − dense, 4 GPUs): `final_ce` +0.040, paired gap +0.034; by
    quarter −0.078, +0.068, +0.055, +0.039 ([above](#ame-against-dense)).
  - The LEM file quota at 08:50: 939,702 files, over the 900,096 soft limit; the grace ends
    12-02 about 20:43. No job of this report is left to hit it.
