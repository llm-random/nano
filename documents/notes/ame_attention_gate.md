# AME attention gates: a read gate and an output gate

**Everything built and tested, in one section:
[Summary](#summary-implementation-and-testing-2026-12-07) (2026-12-07).**

**Status: finished. The gate tests ran from 2026-11-27 to 2026-11-30. On 2026-12-01 Maciej
chose `Aelem_sig`, the read gate A elementwise under sigmoid, as the winner: it is the standard
AME model since 2026-12-07 (recipe v5), merged into `ame_main` with the gate code by PR #207.
Stage 2 was not run.**
The decision and every run with its result: [Outcome](#outcome-maciej-2026-12-01). The LR
checks (12-02 to 12-05): AME keeps 2⁻⁸ with the gate
([outcome table](#the-lr-check-at-h12-maciej-2026-12-02)). The same gate on the dense model,
with a matched `dff`, ran at h12 and h16 from 12-02: at 2⁻⁷, the best LR of both the gated
and the ungated dense model, it leads by only −0.018 (h12) and −0.0145 (h16), inside the tie
band, so it adds nothing. Every LR grid is closed (12-06)
([the ungated runs](#the-ungated-dense-model-at-the-gated-models-lrs-maciej-2026-12-05)).

Implemented on `ame_gate` at `7d9af3f3` (2026-11-27), CPU- and GPU-tested. CPU gate: 672
passed, 0 skipped, 0 failed (baseline: 580 passed, 0 skipped, 0 failed). Slow CPU tests: 9
passed, 0 failed (baseline: 7 passed). `black --check` clean. GPU tests: 39 passed on h100a
([Stage 0](#stage-0-before-any-run)). What was built, and where it departs from the plan:
[As built](#as-built-on-ame_gate). Branch `ame_gate` (cut from `ame_main`), merged into
`ame_main` on 2026-12-07 by PR #207. Designed 2026-11-27 (Maciej).
[Experiments at h12](#experiments-at-h12): Stage 0 passed; Stage 1 finished on 2026-11-28
with one win, `Aelem_sig` at −0.029, five ties and three losses, each loss a blow-up. The
same nine arms at h16, on 4 GPUs each, finished on 2026-11-29: `Aelem_sig` wins again
(−0.035), `AelemB_sig` wins too (−0.027), and SiLU on B blew up again. The five runs that
blew up reran at LR 2⁻⁹ on 2026-11-30: none blew up, and none beats its control. The four
SiLU runs end where their blown-up runs ended.

Two gates in the style of the feed-forward's SwiGLU gate, `φ(W_g h) ⊙ (…)`, put on AME's
attention. Each works alone, and both together are a valid config:

- **A, the read gate:** multiplies the heads' aggregated values (their read `r_i`) just before
  the output projection `W_O`.
- **B, the output gate:** multiplies the attention module's output just before the residual add.

What AME is: [ame_implementation.md](ame_implementation.md). The standard models these gates
would extend: [standard_model_improvements.md](standard_model_improvements.md). The earlier
*bank* gates acted on Q and K and are a different mechanism
([archive/ame_bank_gates_plan.md](archive/ame_bank_gates_plan.md)).

## Summary: implementation and testing (2026-12-07)

**The read gate `Aelem_sig` helps AME and adds nothing to dense. AME trails dense at both
sizes, with the gate and without it.**
- **AME:** at 2⁻⁸ the gate lowers the loss by 0.029 (h12) and 0.035 (h16), for 1.7% / 1.0%
  more time per step. It is the only one of the eight gate arms that won at both sizes, and
  2⁻⁸ stays its best LR. Maciej made it the AME standard on 12-01
  ([Outcome](#outcome-maciej-2026-12-01)).
- **Dense:** at 2⁻⁷, the best LR of both the gated and the ungated model at both sizes, the
  gate ties: −0.018 (h12) and −0.0145 (h16), for 2.1% / 2.7% more time per step. Its
  earlier lead, gated at 2⁻⁷ against ungated at the standard LRs (−0.037, −0.058), was the
  LR step.

**AME against dense, each model at its best LR.** AME − dense is the train loss paired over
the last 500 steps (same seed and data order); positive means AME trails, and within ±0.022
is a tie. One seed per run.

With the gate (`Aelem_sig`):

| Size | Model | Version | LR | Neighbouring LRs (vs this run) | `final_ce` | AME − dense |
|---|---|---|---|---|---:|---:|
| h12 | **AME + gate** | v4 + gate, `dff` 3072 | **2⁻⁸** (banks 2⁻⁶) | 2⁻⁷ +0.020, 2⁻⁹ +0.044 | 3.1211 | +0.080 |
| h12 | Dense + gate | v3 + gate, `dff` 2816 | **2⁻⁷** | 2⁻⁶ +0.080 (blew up), 2⁻⁸ +0.031 | 3.0283 | — |
| h16 | **AME + gate** | v4 + gate, `dff` 4096 | **2⁻⁸** (banks 2⁻⁶) | 2⁻⁷ +0.035, 2⁻⁹ +0.076 (blew up) | 2.8516 | +0.058 |
| h16 | Dense + gate | v3 + gate, `dff` 3744 | **2⁻⁷** | 2⁻⁶ +0.140 (blew up), 2⁻⁸ +0.018 | 2.7891 | — |

Without the gate:

| Size | Model | Version | LR | Neighbouring LRs (vs this run) | `final_ce` | AME − dense |
|---|---|---|---|---|---:|---:|
| h12 | **AME** | v4, `dff` 3328 | **2⁻⁸** (banks 2⁻⁶) | not gridded on v4¹ | 3.1465 | +0.091 |
| h12 | Dense | v3, `dff` 3072 | **2⁻⁷** | 2⁻⁶ +0.030, 2⁻⁸ +0.020 | 3.0430 | — |
| h16 | **AME** | v4, `dff` 4448 | **2⁻⁸** (banks 2⁻⁶) | not gridded on v4¹ | 2.8857 | +0.078 |
| h16 | Dense | v3, `dff` 4096 | **2⁻⁷** | 2⁻⁶ +0.086 (blew up), 2⁻⁸ +0.032 | 2.7959 | — |

- **¹** Ungated AME's 2⁻⁸ comes from the November LR grids, which used older AME recipes.
  Ungated AME has never run at 2⁻⁷ at h16.
- **Versions:**
  - dense v3: GQA with RoPE, QK-norm and the KV shift;
  - AME v4: id-indexed Q/K banks with an ALiBi ladder, the KV shift and a sink; the banks
    train at 4× the LR, and the FF is widened by `dmodel/3` so AME matches dense in active
    parameters;
  - + gate: `Aelem_sig`, paid for with `dmodel/3` of FF width, so every row matches dense in
    active parameters ([Matching](#matching)).
- **Runs:** with the gate, AME `f61hxi18` and `apwaw6a9`, dense `mn4us9qy` and `doma3i9b`;
  without it, AME `pl7uweqs` and `yp9nytah` (the screens' controls), dense `pc13v40d` and
  `ykvdysy0`. All four h16 runs are on entropy, 4 GPUs each. At h12, AME ran on entropy and
  dense on LEM, 1 GPU each; ungated AME's LEM run (`b4jgmwco`) gives the same gaps to within
  0.002.

**What was built** on `ame_gate` (cut from `ame_main`), merged into `ame_main` on 2026-12-07
by PR #207, with the standard AME configs switched to the gate (recipe v5, `8d247d2a`):
- **AME** (`9299e5aa`, `b97c79d2`, `7d9af3f3`, 11-27): the options `read_gate` (`none`,
  `elementwise`, `headwise`), `output_gate` (`none`, `elementwise`) and `gate_activation`
  (`sigmoid`, `silu`), all off by default.
  - A multiplies the heads' reads by `φ(W_A x)` before `W_O`; B multiplies the attention
    output before the residual add.
  - The gates take SwiGLU's init from private generators, so no other weight's init moves.
  - Eval forwards log each gate's mean and its share of values below 0.05.
  - Details: [As built](#as-built-on-ame_gate).
- **Dense** (`d5551aec`, 12-01): the gate code moved into a mixin,
  `src/core/attention_gates.py`, shared by AME and the dense `gqa` attention. AME is
  unchanged bit for bit, and dense with the gates off is the pre-gate model bit for bit.
  Details: [the same gate on the dense model](#the-same-gate-on-the-dense-model-maciej-2026-12-01).
- **Tests:**
  - AME: CPU gate 672 passed (baseline 580), slow CPU 9, GPU 39 on h100a; new
    `tests/test_ame_gates.py` (83 tests).
  - Dense: CPU gate 796 passed (baseline 675), slow CPU 10; new `tests/test_dense_gates.py`
    (112 tests at `d5551aec`, plus a pin for each later run config against its base).
  - No test failed; `black --check` clean.

**What was tested:** 42 training runs and 9 smokes, 11-27 to 12-06.

| Step | Dates | Runs | Result |
|---|---|---:|---|
| [Stage 0](#stage-0-before-any-run): GPU tests, a 60-step smoke per h12 arm | 11-27 | 9 smokes | 39 GPU tests passed |
| [h12 screen](#stage-1-the-screen-9-runs): 8 gate arms and the control at 2⁻⁸, 1 GPU | 11-27 – 11-28 | 9 | `Aelem_sig` the only win (−0.029); 5 ties; 3 losses, each a blow-up |
| [h16 screen](#the-h16-screen-9-runs-on-4-gpus-maciej-2026-11-28): the same 9 arms, 4 GPUs | 11-28 – 11-29 | 9 | `Aelem_sig` (−0.035) and `AelemB_sig` (−0.027) win; 4 ties; both SiLU-on-B arms blew up |
| [The blown-up arms at 2⁻⁹](#the-blow-ups-rerun-one-lr-step-lower-5-runs-maciej-2026-11-30) | 11-30 | 5 | none blew up; against the control 1 tie, 4 losses |
| Decision (Maciej) | 12-01 | — | `Aelem_sig` becomes the AME standard; Stage 2 not run |
| [LR check, gated AME](#the-lr-check-at-h12-maciej-2026-12-02), 2⁻⁷ and 2⁻⁹ | 12-02 – 12-04 | 4 | 2⁻⁸ stays best at both sizes |
| [The gate on dense](#runs-h12-and-h16-on-4-gpus-lem-maciej-2026-12-02) at the standard LRs | 12-02 – 12-03 | 3 | ties the ungated model: −0.006 (h12, 2⁻⁸), −0.003 (h16, 2⁻⁹); the 4-GPU h12 run blew up and was rerun on 1 GPU |
| [LR grid, gated dense](#the-lr-check-at-h16-on-helios-maciej-2026-12-02), with the edge rule | 12-02 – 12-04 | 7 | best 2⁻⁷ at both sizes; 2⁻⁶ blew up at both |
| [Ungated dense at the gated LRs](#the-ungated-dense-model-at-the-gated-models-lrs-maciej-2026-12-05), with the edge rule | 12-05 – 12-06 | 5 | best 2⁻⁷ too, where the gate ties (−0.018, −0.0145) |

**Open:**
- **The AME v5 baselines have not run.** The gate code and the v5 standard configs
  (`Aelem_sig`, `dff` 3072, 4096 and 5120) are on `ame_main` since 2026-12-07 (PR #207); the
  standard AME runs need rerunning on them.
- **Ungated AME's LR is not gridded on v4.** The gate's −0.029 / −0.035 holds at both AME
  models' best LRs only if 2⁻⁸ is ungated AME's best too. Closing that takes 2⁻⁷ and 2⁻⁹ at
  both sizes: 4 runs.
- **The standard dense LRs are below the measured best.** `configs/standard/` runs dense at
  2⁻⁸ (h12) and 2⁻⁹ (h16); 2⁻⁷ beats them by 0.020 (h12, inside the tie band) and 0.044
  (h16, across clusters).
- **Not tested:** a second seed, and h20.

## Outcome (Maciej, 2026-12-01)

**Decision: the gate tests are finished, and `Aelem_sig` wins.** It is the read gate A,
elementwise, under sigmoid, on the heads' reads before `W_O`: Qwen's G1 gate. It becomes the
new standard AME baseline in place of the ungated AME v4 of `configs/standard/`, to be
implemented on `ame_main`. No other gate was chosen. Stage 2 was not run.

- **Why `Aelem_sig`:** it is the only arm that wins at both sizes: −0.029 at h12 and −0.035 at
  h16, for 1.7% / 1.0% more time per step and 3.5% / 2.1% more peak memory. Its matched `dff`
  (k = 1) is dense's own: 3072, 4096 and 5120 at h12, h16 and h20 ([Matching](#matching)).
- **The other gates:**
  - `AelemB_sig` wins only at h16, trails `Aelem_sig` at both sizes, and is slower: B adds
    nothing.
  - Every SiLU arm is behind its sigmoid twin, and SiLU on B loses at both sizes.
  - Headwise A blew up under both activations at h12 and only ties at h16.
  - At LR 2⁻⁹ no run blows up, and none wins.
- **Not tested by 12-01:** a second seed, a higher LR (2⁻⁷: Qwen trained gated models where
  the ungated one diverged), h20, and the gates on the dense model. Run since: the LR checks
  at h12 and h16, 12-02 to 12-05 (AME keeps 2⁻⁸ with the gate,
  [outcome table](#the-lr-check-at-h12-maciej-2026-12-02)), and the dense gate, 12-02 to
  12-06 ([below](#the-same-gate-on-the-dense-model-maciej-2026-12-01)).
- **Cost:** about 225 GPU-h on entropy's H100s: 36 for the h12 screen, 145 for the h16 screen
  and 44 for the 2⁻⁹ reruns.
- **Next, on `ame_main`:**
  1. Bring the gate code over from `ame_gate`: the `read_gate`, `output_gate` and
     `gate_activation` options, off by default, with their tests and readout. **Done
     2026-12-07:** `ame_gate` merged by PR #207.
  2. Set the standard AME configs to `read_gate: elementwise`, `gate_activation: sigmoid` and
     the matched `dff`. **Done 2026-12-07:** recipe v5 (`8d247d2a`), `dff` 3072, 4096 and 5120.
  3. The recipe changes, so its runs pair with no earlier run: the AME standard baselines need
     new runs. **Not run yet.** v5 runs pair with v4 in data order, steps and schedule, not
     in init.

**Every run.** All ran on entropy, paired: the same seed and data order within each size.
- h12: 1 GPU, 3815 steps (4B tokens). h16: 4 GPUs, 7630 steps (8B tokens).
- The gap is the last-500-step paired train-loss gap against the size's 2⁻⁸ control.
  Negative is better, and within ±0.022 is a tie.
- Every gated arm is 0.9–3.1% slower per step, so by the time rule every tie is a loss too.

| Size | Arm | LR | Job | W&B | `final_ce` | Gap | Verdict | Note |
|---|---|---|---|---|---:|---:|---|---|
| h12 | `control` | 2⁻⁸ | 47294 | `pl7uweqs` | 3.1465 | | | the ungated AME v4 |
| h12 | `Ahead_sig` | 2⁻⁸ | 47295 | `to1rtqyu` | 3.2197 | +0.0776 | loss | blew up, steps 442–650 |
| h12 | `Ahead_silu` | 2⁻⁸ | 47296 | `v1p7ci03` | 3.1924 | +0.0488 | loss | blew up, steps 72–92 |
| h12 | **`Aelem_sig`** | 2⁻⁸ | 47297 | `f61hxi18` | 3.1211 | **−0.0287** | **win** | |
| h12 | `Aelem_silu` | 2⁻⁸ | 47298 | `n3lhpvy5` | 3.1289 | −0.0177 | tie | |
| h12 | `B_sig` | 2⁻⁸ | 47299 | `r6f5azgc` | 3.1543 | +0.0062 | tie | |
| h12 | `B_silu` | 2⁻⁸ | 47300 | `1dtc1vj0` | 3.2168 | +0.0737 | loss | blew up, steps 68–85 |
| h12 | `AelemB_sig` | 2⁻⁸ | 47301 | `5kjz5zlw` | 3.1299 | −0.0166 | tie | |
| h12 | `AelemB_silu` | 2⁻⁸ | 47302 | `368693is` | 3.1602 | +0.0152 | tie | |
| h16 | `control` | 2⁻⁸ | 47392 | `yp9nytah` | 2.8857 | | | the ungated AME v4 |
| h16 | `Ahead_sig` | 2⁻⁸ | 47393 | `hrbsn8bo` | 2.8662 | −0.0206 | tie | |
| h16 | `Ahead_silu` | 2⁻⁸ | 47394 | `3t9s3g85` | 2.8789 | −0.0064 | tie | |
| h16 | **`Aelem_sig`** | 2⁻⁸ | 47395 | `apwaw6a9` | 2.8516 | **−0.0347** | **win** | |
| h16 | `Aelem_silu` | 2⁻⁸ | 47396 | `fsdq700c` | 2.8721 | −0.0179 | tie | |
| h16 | `B_sig` | 2⁻⁸ | 47397 | `qjclu1mx` | 2.8887 | +0.0034 | tie | |
| h16 | `B_silu` | 2⁻⁸ | 47398 | `btcsw2np` | 2.9453 | +0.0578 | loss | blew up, steps 62–79 |
| h16 | `AelemB_sig` | 2⁻⁸ | 47399 | `utx33tp9` | 2.8604 | −0.0273 | win | |
| h16 | `AelemB_silu` | 2⁻⁸ | 47400 | `pnmu6ro2` | 2.9395 | +0.0544 | loss | blew up, steps 72–87 |
| h12 | `Ahead_sig` | 2⁻⁹ | 48574 | `4tapp9cq` | 3.1680 | +0.0184 | tie | no blow-up; −0.059 against its 2⁻⁸ run |
| h12 | `Ahead_silu` | 2⁻⁹ | 48576 | `wocvbgad` | 3.1846 | +0.0386 | loss | no blow-up; −0.010 against its 2⁻⁸ run |
| h12 | `B_silu` | 2⁻⁹ | 48577 | `fer8n66g` | 3.2197 | +0.0734 | loss | no blow-up; −0.000 against its 2⁻⁸ run |
| h16 | `B_silu` | 2⁻⁹ | 48573 | `9bwy5oaa` | 2.9453 | +0.0571 | loss | no blow-up; −0.001 against its 2⁻⁸ run |
| h16 | `AelemB_silu` | 2⁻⁹ | 48575 | `fxrmm486` | 2.9404 | +0.0535 | loss | no blow-up; −0.001 against its 2⁻⁸ run |

Before these, Stage 0 ran the GPU tests (job 47279, 39 passed) and a 60-step smoke of each
h12 config (jobs 47280–47288). Each run's s/step, peak memory, gap by window of steps, gate
readouts and sink mass are in [Stage 1](#stage-1-the-screen-9-runs),
[the h16 screen](#the-h16-screen-9-runs-on-4-gpus-maciej-2026-11-28) and
[the 2⁻⁹ reruns](#the-blow-ups-rerun-one-lr-step-lower-5-runs-maciej-2026-11-30).

## Decisions (Maciej, 2026-11-27)

| Knob | Decision |
|---|---|
| Gates | A and B, each switched on or off on its own |
| Gate input | `h_i = RMSNorm(x_i)`: the normalized residual stream the layer already reads (`W_V`'s input), at the query position `i` |
| Activation `φ` | a switch: `sigmoid` (Qwen's gated attention) or `silu` (exactly SwiGLU's gate). Default proposed: `sigmoid`, the better of the two at A's position ([Evidence](#evidence-qwens-gated-attention)) |
| Granularity | A: `elementwise` (default; one value per head channel) or `headwise` (one per head). B: `elementwise` (one per residual channel) |
| Parameters | matched to dense, as AME v4 is: every elementwise gate gives `dmodel/3` of FF width back ([Matching](#matching)) |
| Score table | untouched: neither gate enters `q·k` ([The score table survives](#the-score-table-survives)) |

Config keys, in `common.attention.ame` (`_AME_OPTIONS` in `src/core/attention.py`; built on
`ame_gate`):

```yaml
common:
  attention:
    type: ame
    ame:
      read_gate: none           # A: none | elementwise | headwise
      output_gate: none         # B: none | elementwise
      gate_activation: null     # sigmoid | silu; null = sigmoid when a gate is on
  dff: ...  # matched: 32 * round((26 - 2k) * H / 3), k = number of elementwise gates
```

## The AME layer today

Per layer: position `i` with token `t_i`; heads `h = 1…H`; `d = 64` (`d_head`); `d_att = H·d`,
which equals `dmodel` in the H family; `n(·)` is the ℓ2 norm; `∅` is the learned sink.

```
h_i    = RMSNorm(x_i)
q_i^h  = τ_h · n(E_Q^h[t_i])                                  a gather by token id
k_j^h  = α_h1 · n(E_K^h[t_j]) + α_h2 · n(E_K^h[t_{j−1}])       KV shift on keys
v_j^h  = β_h1 · W_V^h h_j     + β_h2 · W_V^h h_{j−1}           ... and on values
s_ij^h = q_i^h · k_j^h − m_h · (i − j)   for j ≤ i             ALiBi distance bias
s_i∅^h = q_i^h · k_∅^h                                         the sink, always visible
a_i·^h = softmax of s_i·^h over the sink and every j ≤ i
r_i^h  = a_i∅^h v_∅^h + Σ_{j≤i} a_ij^h v_j^h    ∈ ℝ^d          head h's read
r_i    = [r_i^1; …; r_i^H]                      ∈ ℝ^d_att
o_i    = W_O r_i = Σ_h W_O^h r_i^h              ∈ ℝ^dmodel     W_O^h: head h's d columns of W_O
x_i′   = x_i + o_i
```

Every weight `a_ij^h` is a function of `(t_i, t_j, t_{j−1}, i − j)`: where a head reads, and
how much, is decided by ids and distance alone. Context reaches the output only through the
values, i.e. through *what* is read at those positions. Nothing that depends on the context
decides whether a head's read is used.

## The two gates

```
φ ∈ {σ, SiLU},  SiLU(z) = z·σ(z);  no bias;  W_A and W_B are separate matrices

A, elementwise:  g_i^A = φ(W_A h_i) ∈ ℝ^d_att      W_A ∈ ℝ^(d_att × dmodel)
                 o_i   = W_O (g_i^A ⊙ r_i)  =  Σ_h W_O^h (g_i^A,h ⊙ r_i^h)
A, headwise:     g_i^A = φ(W_A h_i) ∈ ℝ^H          W_A ∈ ℝ^(H × dmodel)
                 o_i   = Σ_h g_i,h^A · W_O^h r_i^h
B:               g_i^B = φ(W_B h_i) ∈ ℝ^dmodel     W_B ∈ ℝ^(dmodel × dmodel)
                 x_i′  = x_i + g_i^B ⊙ o_i
A and B:         x_i′  = x_i + g_i^B ⊙ W_O (g_i^A ⊙ r_i)
```

In the H family `d_att = dmodel`, so the elementwise A and B are matrices of the same shape and
cost. They differ only in where they multiply:

- **A acts inside each head, before `W_O` mixes the heads.** Head h's value-to-output map, the
  fixed linear `W_O^h W_V^h`, becomes `W_O^h · diag(g_i^A,h) · W_V^h`, a map that depends on
  the query's context. Headwise, it is one context-dependent scalar per head: a head can turn
  its read off for this query.
- **B acts after the heads are summed.** Residual channel `c` receives `Σ_h (W_O^h r_i^h)_c`
  from every head, and `g_i,c^B` scales all of them alike. B can attenuate (sigmoid) or reshape
  (SiLU) the attention's write per channel, but it cannot silence one head without silencing
  every head's share of the same channels.
- **Neither changes `a_ij^h`.** Where AME reads stays a matter of ids and distance; the gates
  decide, from the context, how much of the read is used.

## Schemas

`(Σ)` is the attention-weighted sum over `j` (sink included), `(×)` an elementwise product and
`(+)` the residual add. `x` feeds both RMSNorm and the residual path.

Today:
```
  ids ──► scores (ids + distance only) ──► softmax ───┐
                                                      │ a_ij
  x ─┬─► RMSNorm ─► h ──► W_V, β shift ─► v_j ──────►(Σ)  r_i = Σ_j a_ij v_j
     │                                                │ r_i
     │                                               W_O
     │                                                │ o_i
     └──────────────────────────────────────────────►(+) ─► x_i′
```

A, the read gate:
```
  ids ──► scores (ids + distance only) ──► softmax ───┐
                                                      │ a_ij
  x ─┬─► RMSNorm ─► h ─┬─► W_V, β shift ─► v_j ─────►(Σ)  r_i = Σ_j a_ij v_j
     │                 │                              │ r_i
     │                 └─► W_A ─► φ ─► g_i^A ───────►(×)  A: read gate
     │                                                │
     │                                               W_O
     │                                                │ o_i
     └──────────────────────────────────────────────►(+) ─► x_i′
```

B, the output gate:
```
  ids ──► scores (ids + distance only) ──► softmax ───┐
                                                      │ a_ij
  x ─┬─► RMSNorm ─► h ─┬─► W_V, β shift ─► v_j ─────►(Σ)  r_i = Σ_j a_ij v_j
     │                 │                              │ r_i
     │                 │                             W_O
     │                 │                              │ o_i
     │                 └─► W_B ─► φ ─► g_i^B ───────►(×)  B: output gate
     │                                                │
     └──────────────────────────────────────────────►(+) ─► x_i′
```

A and B:
```
  ids ──► scores (ids + distance only) ──► softmax ───┐
                                                      │ a_ij
  x ─┬─► RMSNorm ─► h ─┬─► W_V, β shift ─► v_j ─────►(Σ)  r_i = Σ_j a_ij v_j
     │                 │                              │ r_i
     │                 ├─► W_A ─► φ ─► g_i^A ───────►(×)  A: read gate
     │                 │                              │
     │                 │                             W_O
     │                 │                              │ o_i
     │                 └─► W_B ─► φ ─► g_i^B ───────►(×)  B: output gate
     │                                                │
     └──────────────────────────────────────────────►(+) ─► x_i′
```

## The score table survives

AME's rule: a change must keep the scores a function of token ids and distance, so that the
`vocab × vocab` score table can be precomputed for decode. The rejected ST bank gate broke it by
reading `h` inside `q·k`.

- Neither gate touches `s_ij^h`, so the table and the decode step of
  [ame-model.md](../concepts/ame-model.md) (the score row read from the table, the top-k value
  sum, the bigram selection) are unchanged.
- At decode a gate reads only the current token's `h_i`: one extra matvec per gate and layer,
  nothing cached, the value cache unchanged.
- The kernels are untouched: A multiplies the kernel's output, B the output projection's.
- `scores_read_hidden_state` stays false, so `score_matrix` and `attention_diagnostics` still
  describe the scores exactly. They no longer describe what reaches the residual (a sharp head
  can be gated off), hence the gate readouts below.

## Pros and cons

### A, elementwise (A's default)

Pros
- The best-measured placement. Qwen's G1, the same position, took PPL 6.026 → 5.761 and MMLU
  58.79 → 60.82 on a 15B MoE, cut the attention on the first token from 46.7% to 4.8%, and let a
  dense 1.7B train at a learning rate where the ungated model diverged
  ([Evidence](#evidence-qwens-gated-attention)).
- The first place in AME where context controls a head's read. Dense attention's scores already
  read the content; AME's never do. Hypothesis, untested: the gate matters more for AME than for
  dense.
- A per-head off switch: a head can return ≈ 0 for a query without parking its mass on a sink.
  In Qwen's analysis the head-specific, query-dependent gate is what removed the attention sink;
  a gate shared across heads did not.
- Breaks nothing AME relies on: the score table, the kernels, FSDP2 and memory parallelism (an
  ordinary `Linear`), the FLOP accounting (a matmul weight, charged 6·P like `W_V`).

Cons
- `dmodel²` weights and `2·dmodel²` FLOPs per token and layer, +6.7% of an AME layer's matmul
  weights. Matched, the FF gives up `dmodel/3` of width for it: the gate shows as a gain only if
  it beats that much FF.
- The evidence is from dense attention; nothing measures a gate on id-addressed scores.
- It overlaps AME's learned sink (`k_∅`, `v_∅`), which exists so a head has somewhere to put its
  mass; one of the two may end up dead weight. Needs a sink-off ablation.
- AME's attention-side matvecs per decoded token go from `2·dmodel²` (`W_V`, `W_O`) to
  `3·dmodel²`. Matched, the narrower FF pays it back, so the total per token is unchanged.
- The attention diagnostics (entropy, top-k mass) stop telling the whole story: they need the
  gate readout next to them.

### A, headwise

Pros
- Most of A's gain for 1/64 of its weights: Qwen's headwise G1 reached PPL 5.792 against 5.761
  elementwise (6.026 ungated), with +1.6M parameters against +201M.
- `H·dmodel = dmodel²/64` per layer: v4's `dff` stays (the difference is inside v4's own
  rounding), and the decode cost is an `H × dmodel` matvec, negligible.
- One number per head and token: the per-head off switch in its plainest, directly readable
  form.

Cons
- It scales a head's read as a whole and cannot reshape it per channel (the elementwise gate's
  further 0.031 of PPL in Qwen's table).
- The same overlap with the sink as elementwise A.

### B, elementwise

Pros
- It does not touch the attention's internals (heads, sink, kernel), so it carries over to any
  attention type unchanged.
- A context-dependent scale per residual channel on the attention's write: an input-dependent
  LayerScale.
- With SiLU, `x + SiLU(W_B h) ⊙ W_O r` is a GLU whose up branch is the attention read:
  unbounded, it can amplify as well as attenuate. Qwen tested SiLU only at A's position, so this
  form is unmeasured.

Cons
- The weakest evidence: Qwen's G5, the same position, gave PPL 6.017 against 6.026 for +100M
  parameters, i.e. nothing. Their reading: it adds no nonlinearity between `W_V` and `W_O`.
- No per-head off switch (every head writes into every channel), so there is no reason to expect
  A's effect on the sink.
- The same cost as elementwise A (`dmodel²` per layer; matched, `dmodel/3` of FF width) for the
  weaker expected effect.

### A and B together

Pros
- Measures what B adds once A has its per-head control, on the same parameter budget.

Cons
- Two gates in series: with sigmoid, the attention branch starts at about 0.535² ≈ 0.29 of its
  RMS. Matched with elementwise A, the FF gives up `2·dmodel/3`.
- Likely redundant, if Qwen's G5 result carries over to AME.

### The activation switch: sigmoid or SiLU

| | `sigmoid` (proposed default) | `silu` |
|---|---|---|
| Range | (0, 1): attenuates only | ≥ −0.278 and unbounded above: can amplify a channel and flip its sign |
| At A's position (Qwen, Table 1) | PPL 5.761 | 5.822 (6.026 ungated) |
| At init (SwiGLU's rule, no bias: pre-activation std 0.88) | mean 0.500, std 0.189; the branch at 0.535 of its RMS | mean 0.166, std 0.486, half the values negative; the branch at 0.513 of its RMS, mostly as a random per-channel factor |
| Off | only as the pre-activation goes to −∞ (below 0.05 needs z < −2.94) | exactly 0 at z = 0, the centre of its init |
| Same form as | Qwen's gated attention; the B2 bank gate | SwiGLU's gate (our FF); the rejected ST bank gate |

The init figures were computed for the SwiGLU rule on unit-RMS inputs at `dmodel` 768, 1024 and
1280; they do not depend on `dmodel`.

## Evidence: Qwen's gated attention

Qiu et al., *Gated Attention for Large Language Models: Non-linearity, Sparsity, and
Attention-Sink-Free*, NeurIPS 2025, [arXiv 2505.06708](https://arxiv.org/abs/2505.06708). A 15B
MoE with 2.54B active parameters, 400B tokens; Table 1 unless noted. Their gate reads the
pre-normalized hidden state and has no bias (Eq. 5); its init is not stated.

| Gate | PPL | Added params | Here |
|---|---|---|---|
| none | 6.026 | — | AME today |
| G1, after the attention output, elementwise, sigmoid | **5.761** | +201M | A elementwise, sigmoid |
| G1, headwise, sigmoid | 5.792 | +1.6M | A headwise, sigmoid |
| G1, elementwise, SiLU | 5.822 | +201M | A elementwise, SiLU |
| G5, after the output projection, sigmoid | 6.017 | +100M | B, sigmoid |
| G1, input-independent (a learned vector; Table 4) | 5.917 | — | — |
| G2, on the value projection, elementwise / headwise | 5.820 / 5.808 | +25M / +0.2M | — |

With the G1 gate the share of attention on the first token fell from 46.7% to 4.8% (Fig. 2) and
the mean per-layer largest activation from 1053 to 94 (Table 4); a dense 1.7B at 1T tokens
trained at learning rate 8e-3, where the ungated model diverged (Table 2). The paper reports no
seeds or error bars.

## Matching

Decided: matched to dense in active parameters, as AME v4 is. An elementwise gate costs
`dmodel²` per layer, which is `3·dmodel·(dmodel/3)`: exactly `dmodel/3` of SwiGLU width. So the
matched FF is

```
dff = 32 · round((26 − 2k) · H / 3)      k = number of elementwise gates (A elementwise, B)
k = 0:  AME v4, dense's dff + dmodel/3
k = 1:  dense's dff, 256·H, exactly
k = 2:  dense's dff − dmodel/3
```

A headwise gate adds `H·dmodel = dmodel²/64` per layer, less than v4's own rounding of `dff` to
a multiple of 32, so it leaves `dff` alone.

| Config | k | `dff` h12 / h16 / h20 | Active params vs dense, h12 / h16 / h20 |
|---|---|---|---|
| AME v4, no gate | 0 | 3328 / 4448 / 5536 | +0.02% / +0.17% / −0.12% |
| A headwise | 0 | 3328 / 4448 / 5536 | +0.08% / +0.24% / −0.03% |
| A elementwise | 1 | 3072 / 4096 / 5120 | +0.02% / +0.02% / +0.02% |
| B | 1 | 3072 / 4096 / 5120 | +0.02% / +0.02% / +0.02% |
| A headwise + B | 1 | 3072 / 4096 / 5120 | +0.08% / +0.09% / +0.10% |
| A elementwise + B | 2 | 2816 / 3744 / 4704 | +0.02% / −0.13% / +0.15% |

The accounting is v4's (its comment in `configs/standard/ame_h16.yaml`, which this reproduces:
+590,336 at h16): per block the matmul weights, one row of each bank, τ, α, β, the sinks and the
norms, plus the embedding and the head, against dense GQA with its own τ, α, β. Per layer it
reduces to `(2 + k)·dmodel² + 3·dmodel·dff` (plus `H·dmodel` for a headwise A) against dense's
`3·dmodel² + 3·dmodel·256H`.

- With one elementwise gate, AME at dense's `dff` has AME v4's parameters, so the comparison
  against v4 asks: are `dmodel²` weights worth more as a gate than as `dmodel/3` of FF width?
- Matched configs change the FF's shape, so the FF initializes differently from v4 at the same
  seed (as v4's did from v3); every other part keeps its init (per-component seeds,
  `src/core/init_rng.py`).

## Open points (proposed defaults)

1. **Default activation:** `sigmoid`, on Qwen's G1 result; `silu` is the literal SwiGLU form.
2. **One activation switch** for both gates; split it per gate only if an ablation needs that.
3. **Init:** SwiGLU's rule, no bias, so a sigmoid gate starts at 0.5 and the branch at about
   half its RMS. Alternative, sigmoid only: B2's open init (`W = 0`, bias 3, gate 0.953), so
   step 0 is the ungated model.
4. **Sink:** on in the first runs, as in the standard AME; A with the sink off as the follow-up.
5. **Dense control:** Qwen measured these gains on dense attention, so an AME-against-dense
   comparison needs the same gates on the dense layer, as the KV shift and QK-norm already are.
   AME against AME with a gate does not.
6. **Learning rate:** start at the standard `n`; Qwen's larger-LR result suggests also trying
   `n − 1` if a gate helps (the convention tunes `n ± 1`).
7. **Activation memory** is unmeasured: each elementwise gate keeps about one more
   `B × n × dmodel` tensor per layer for backward, and the matched FF a little less. h16 is the
   tight case, as for v4.

## As built on `ame_gate`

Built 2026-11-27 from the [implementation plan](#implementation-plan) below. Three commits on
`ame_gate`, merged into `ame_main` on 2026-12-07 by PR #207.

| Commit | What |
|---|---|
| `9299e5aa` | `src/core/ame.py`, `src/core/attention.py`: the options, the parameters, the forward, the readout on the layer |
| `b97c79d2` | `src/core/trainer.py`: `Trainer.eval` resets the readout and logs it |
| `7d9af3f3` | the tests, listed below |

**The layer** (`AMEAttention`):
- Options `read_gate` (`none` | `elementwise` | `headwise`), `output_gate` (`none` |
  `elementwise`) and `gate_activation` (unset | `sigmoid` | `silu`), registered in
  `_AME_OPTIONS`. Unset means `sigmoid` once a gate is on. Each of these is a `ValueError`:
  `gate_activation` set while both gates are `none`, any unknown value (the message names the
  valid set), and `output_gate: headwise` (B has no heads to gate).
- `read_gate_proj` (`dmodel → H·d` elementwise, `dmodel → H` headwise) and `output_gate_proj`
  (`dmodel → dmodel`) are bias-free `nn.Linear`s. They are built last in `__init__`, after the
  bank gates, so every existing entry keeps its place in the state dict. They take SwiGLU's
  init from `private_generator("read_gate")` and `private_generator("output_gate")`, through
  one helper, `_private_linear`. ST's gate now uses that helper too, and its weights are as
  before, bit for bit (checked at seeds 0 and 11).
- The forward:
  1. The kernel's output, reshaped to `[B, n, H·d]`, is multiplied by
     `φ(read_gate_proj(x))`. Headwise, each head's `d` channels are multiplied by its one
     value.
  2. Then `o_proj`.
  3. Then the product with `φ(output_gate_proj(x))`.

  `φ` runs in the linear's output dtype and is cast to the dtype of the tensor it multiplies.
  Unchanged: the kernels, `_mixed_qkv`, `score_matrix`, `attention_diagnostics` and
  `scores_read_hidden_state`.
- The gate weights decay and count as matmul weights in the MFU accounting. `extra_repr`
  shows the three options.

**The readout** (plan step 7's design; it hit no blocker):
- An eval forward (`self.training` false) passes each gate's values to `_record_gate`, a
  `@torch.compiler.disable` method. It adds them to running sums, kept on the module as
  tensors, so a batch costs no host sync.
- In train mode the branch is a Python constant, so the training graph has neither the branch
  nor a graph break (the CPU `fullgraph=True` test below). In an eval forward under compile it
  is a graph break by design, as Residual's logging is.
- `Trainer.eval` calls `reset_gate_statistics()` on every module before its batches. After
  `eval/loss` it logs `gate_statistics()` as `eval/<layer>/<gate>/<statistic>`:

  | Statistic | When | Meaning |
  |---|---|---|
  | `mean` | always | the mean gate value |
  | `below_0.05` | always | the share of values below 0.05 |
  | `below_0` | `silu` | the share of values below zero |
  | `head_mean_min` | headwise A | the lowest per-head mean |

- The hook is duck-typed, so a stack without gates logs nothing. A readout that raises is
  warned about and skipped.
- Rank-local: on several GPUs each rank's statistics cover its own eval batches, and W&B shows
  rank 0's.
- `final_eval`'s forwards are eval forwards, so they add to the sums, but `final_eval` logs
  nothing from them.

**Baseline** (plan step 2), on the tree at `06ddbbc0` with `data/` and `data_eval/` linked in:
- CPU gate: 580 passed, 0 skipped, 0 failed (22 deselected, 697 s).
- Slow CPU tests: 7 passed (268 s).
- The h4 AME fingerprint at seed 1234: state dict `ab0e1527…` (63 entries), forward
  `bbd75920…`.

**Tests** at `7d9af3f3`, in the worktree with `data/` and `data_eval/` linked in:
- CPU gate: 672 passed, 0 skipped, 0 failed (24 deselected, 396 s).
- Slow CPU tests: 9 passed, 0 failed (184 s).
- `black --check`: clean.

The new tests:
- `tests/test_ame_gates.py` (83):
  - no regression: the fingerprint, and the default equal to an explicit `none`;
  - validation;
  - shapes and init per mode, including the init figures of the activation table;
  - the math against a literal transcription of [the two gates](#the-two-gates), for every
    combination under both activations;
  - headwise A as elementwise A with tied rows; B as its gate times the ungated output; a head
    closed under SiLU;
  - the score table; gradients; the CPU compile; the state-dict round trip;
  - the optimizer groups and the MFU count;
  - [Matching](#matching) from `configs/standard`: the test reproduces the table to 0.01% and
    v4's +590,336;
  - the readout, on the layer and through `Trainer.eval`.
- `tests/test_attention_registry.py` (+3): the options through `build_attention`, and into
  every AME layer of a uniform and of a mixed stack.
- `tests/test_init_rng.py` (+6 `SWITCHES`): each of A elementwise, A headwise, B, A+B, B beside
  A, and `silu` against `sigmoid` moves no shared parameter and leaves the global stream as it
  was.
- `tests/test_training_smoke.py` (+2, slow): A elementwise + B, and A headwise + `silu`,
  through `main.py` with evals at steps 5 and 10. Each run has finite losses, writes its
  checkpoint and logs the readout (4 layers × 2 evals per statistic).

**Departures from the plan, and where it was wrong:**
- The CPU compile test uses `backend="aot_eager"`. That is dynamo with `fullgraph=True`, which
  fails on any graph break, plus AOTAutograd's backward, with eager kernels. Inductor cannot be
  used on the CPU: on torch 2.7.1 its compiled backward of the AME reference path corrupts the
  heap (`malloc(): invalid size`, then an abort or a segfault).
  - This happens with no gate at all, at `d_head` 8 and 64. The compiled forward alone runs
    fine.
  - It is a failure of the baseline that no baseline test exercised. Per the plan's rule it is
    recorded here, not fixed. Inductor is left to the GPU pass.
- The plan says "as `tests/test_ame.py` does", but that file's one `fullgraph=True` compile is
  a GPU test, so the CPU compile test is new.
- The `build_attention` and mix tests are in `tests/test_attention_registry.py`, which the plan
  names, not in `tests/test_ame_gates.py`.
- The forward half of the fingerprint test compares the digest bit for bit only on a CPU with
  the recording's capability (AVX2), because the last bits of a CPU matmul depend on the
  kernels torch dispatches to. Elsewhere it checks the logits' sums to 1e-6. The state-dict
  digest is checked exactly everywhere.
- A `configs/standard/` config has to be composed from its own directory, as
  `--config-path configs/standard` does. Composed as `standard/<name>` from `configs/`, Hydra
  nests the whole config under a `standard` key.

## The same gate on the dense model (Maciej, 2026-12-01)

**Status: built on `ame_gate` at `d5551aec`, CPU-tested, off by default; on `ame_main` since
2026-12-07 (PR #207). Run from 2026-12-02 to 12-06: at 2⁻⁷, the best LR with and without it,
the gate ties ([Summary](#summary-implementation-and-testing-2026-12-07)).**
Maciej asked for `Aelem_sig` on the dense baseline, built as for AME, with a smaller `dff` so
that the active parameters stay the same.

- **One implementation for both models.** The gate code moved out of `src/core/ame.py` into
  `src/core/attention_gates.py`, a mixin that AME's layer and the dense attention
  (`RoPEAttention`, the `gqa` type) both use. The move changed nothing in AME. Four gated AME
  h4 models have the same state dict, forward, gradients and eval readout, bit for bit,
  before and after.
- **The options:** `attention.gqa` takes AME's three.
  - `read_gate`: `none`, `elementwise` or `headwise`;
  - `output_gate`: `none` or `elementwise`;
  - `gate_activation`: `sigmoid` or `silu`, unset meaning sigmoid.
  - `Aelem_sig` is `{read_gate: elementwise, gate_activation: sigmoid}`. `mha` and `mqa`
    take no options and build without gates.
- **What A gates:** the query heads' output, `[B, n, H·d]`, before `W_O`, so `W_A` is
  `dmodel → H·d`, `dmodel × dmodel` in the H family. Under GQA, A's head h is query head h,
  whichever kv head it read. Everything else is as in AME:
  - the gate's input is the layer's normalized input, and it has no bias;
  - it is initialized by the SwiGLU gate's rule;
  - it is drawn from a private generator, so it moves no other init.
- **With the gates off, the dense model is the pre-gate model bit for bit.** The h4 model's
  state dict and forward match digests recorded on the untouched tree, both plain and with
  the QK-norm and the shift.

**Matching.** The gate adds `dmodel²` weights per layer, exactly `dmodel/3` of SwiGLU width
(`3 · dmodel · dmodel/3`), so the FF gives up that width: `dff = 256H − dmodel/3`. It is
rounded to a multiple of 32, as AME v4's `dff` is, so `dff = 32 · round(22H/3)`.

| | h12 | h16 | h20 |
|---|---:|---:|---:|
| `dff`: standard dense → gated | 3072 → 2816 | 4096 → 3744 | 5120 → 4704 |
| `256H − dmodel/3`, exactly | 2816 | 3754.67 | 4693.33 |
| Gate weights added | +7,077,888 | +16,777,216 | +32,768,000 |
| FF weights removed | −7,077,888 | −17,301,504 | −31,948,800 |
| Active parameters of the standard dense model | 183,454,896 | 354,715,392 | 620,351,920 |
| Gated − standard | **0** | −524,288 (−0.148%) | +819,200 (+0.132%) |

- **Exact only at h12.** `dmodel/3` is not an integer at h16 and h20, so no integer `dff`
  matches there.
  - The residuals are the size of AME v4's own against dense: +0.02%, +0.17% and −0.12%.
  - Rounding to a multiple of 8 instead would leave −0.037% and +0.033% (`dff` 3752 and 4696).
- **Training FLOPs per token** differ by the same count: 6 per weight.
- **Checked at full size, h12.** Built from the two configs with the same seed, the 111
  parameters the gated model shares with the standard one are bit-identical. Only the FF's
  three matrices (a new shape) and the gates (new) differ.

**Configs**, in `configs/ame_gate/`:
- `dense_h12_Aelem_sig.yaml`, `dense_h16_Aelem_sig.yaml` and `dense_h20_Aelem_sig.yaml`:
  copies of `configs/standard/dense_h*.yaml`, dense recipe v3 on LEM.
- `dense_h16_Aelem_sig_4gpu.yaml` and `dense_h20_Aelem_sig_4gpu.yaml`: the 4-GPU twins,
  inheriting the 1-GPU files as the standard twins do.
- Composed, each differs from its standard twin only in `common.dff`, `common.attention.gqa`,
  the job name, the run name and the tags. A test checks it.
- Run names are `gate_dense_h<H>_Aelem_sig_lr<n>_v3`. They pair with the standard dense v3
  runs: the same seed, data order, steps and schedule.

**Tests**, on the CPU, in the worktree:
- **Baseline,** on the untouched tree (`82743606`): CPU gate 675 passed, 0 failed, 0 skipped
  (924 s); slow CPU tests 9 passed (291 s).
- **After:** CPU gate 796 passed, 0 failed, 0 skipped (51 deselected, 712 s); slow CPU tests 10 passed (385 s); `black --check` clean.
- **New, `tests/test_dense_gates.py` (112):**
  - no regression: the digests above, and the default equal to an explicit `none`;
  - the options and their messages;
  - shapes and init: A gates the H·d query channels, not the kv heads';
  - a build on the meta device;
  - init isolation for every gate combination;
  - the math, against the gates transcribed around an ungated twin's heads' output, read by
    a hook on `W_O`. Headwise A is elementwise A with tied rows, B is its gate times the
    ungated output, and headwise A closes query heads, not kv heads;
  - gradients, one train-mode graph under compile (`aot_eager`), a state dict round trip,
    weight decay and the FLOP count;
  - the readout: eval forwards only, equal to a hand computation, still recorded in a
    compiled eval, and logged by the trainer;
  - matching: each config differs from its standard twin only where intended, and the
    parameter differences in the table are exact.
- **Added to other files:**
  - `tests/test_attention_registry.py` (3): the options pass `build_attention` and reach
    every gqa layer, and no AME layer;
  - `tests/test_init_rng.py` (6 switches);
  - `tests/test_training_smoke.py` (1, slow): a dense stack with `Aelem_sig`, the QK-norm and
    the shift through `main.py`, with the readout logged by every layer at both evals.
- No GPU test and no run: CPU only, as asked.

### Runs: h12 and h16 on 4 GPUs, LEM (Maciej, 2026-12-02)

Maciej asked for both runs with the active parameters matched, on one LEM node each (4 H100).

| | h12 | h16 |
|---|---|---|
| Config, `configs/ame_gate/` | `dense_h12_Aelem_sig_4gpu` (new, `f622a745`) | `dense_h16_Aelem_sig_4gpu` |
| LR, tokens (steps) | 2⁻⁸, 4B (3815) | 2⁻⁹, 8B (7630) |
| Micro-batch × accumulation × GPUs | 32 × 4 × 4 | 16 × 8 × 4 |
| `dff` (active parameters against dense) | 2816 (exact) | 3744 (−0.148%) |
| Job | 6486668 | 6486669 |
| Cemetery branch | `gate_dense_h12_Aelem_sig_lr8_v3_4gpu_2026-12-02_14-42-14` | `gate_dense_h16_Aelem_sig_lr9_v3_4gpu_2026-12-02_14-42-31` |
| W&B name (`nano-ame`) | `gate_dense_h12_Aelem_sig_lr8_v3_4gpu` | `gate_dense_h16_Aelem_sig_lr9_v3_4gpu` |
| Pairs with | `m8iemgcw`, dense h12 v3 on 1 GPU, `final_ce` 3.0664 | `euohd18e`, dense h16 v3 on 4 GPUs, `final_ce` 2.8428 |
| Expected | ~0.85 s/step, ~1 h | ~1.55 s/step, ~3.5 h |
| Time limit | 4 h | 8 h |

- **h12 has no 4-GPU dense twin:** no standard dense h12 run has used 4 GPUs.
  - The new config is the 1-GPU one with the standard twins' parallel settings: FSDP2 in bf16
    mixed precision, `reshard_after_forward: false`, at the 1-GPU micro-batch, 32. A test pins
    what differs.
  - It pairs with the 1-GPU run: the same batches (`world_size_independent`), and the same
    weights but for the FF and the gate.
  - 1 GPU tied 4 GPUs in all four pairs measured, within 0.003
    ([standard_baselines_report.md](standard_baselines_report.md#1-gpu-against-4-gpus)).
- **Judged as the AME screens were:** the paired gap in the mean train loss over the last
  500 steps, and `final_ce`.
  - On AME this gate gave −0.029 (h12) and −0.035 (h16).
  - Qwen's parameter-matched dense gains run from −0.008 to −0.036.
- **Submitted 2026-12-02, 14:43,** as the earlier gate runs were:
  - the local half ran with the secrets unset;
  - both clones were checked: 242 files each, no live secret line, no Slurm log, and the
    expected `#SBATCH` lines and config values;
  - `sbatch` ran from one shell that read the W&B key from stdin.
- **Queue at 14:50:** both jobs pending on `QOSGrpGRES`.
  - The cap that is full is the PLGrid partition's QoS, `gpu-plgrid`: 128 of 128 GPUs in use.
    The grant's QoS stood at 6 of 32.
  - Slurm planned h16 for 12-03 07:39. Its forecasts on LEM have run days pessimistic, but the
    h16 4-GPU twins of 11-27 waited 15 and 22 h.
- **LEM file quota:** 1,045,920 files at 14:43, over the 900,096 soft limit and 2,656 under
  the hard limit. The grace ends about 20:43 today.
  - If the project is still over the soft limit then, a job that starts later dies at once.
  - One that ends later loses its final checkpoint, but not its `final_ce`.
- **21:24: still pending,** on the same cap (128 of 128). Slurm now plans both for 12-03 03:10.
  - The grace has run out: 1,044,034 files, grace `none`.
  - A file still could be made: a test file in the h16 clone (project 649) was created and
    removed without error. The expired grace does not block new files, for now, so the
    paragraph above did not come true at 20:43.
- **21:46: wrong; the expired grace does block new files.** A clone failed twice with "Disk
  quota exceeded" ([the LR check](#the-lr-check-at-h12-maciej-2026-12-02)).
  - The second try got exactly the 51 files that deleting the first try's partial clone had
    freed, then failed.
  - Over the soft limit with the grace expired, a new file in the project needs a file freed
    somewhere in it. The 21:24 test file took such a freed slot.
  - Until the project is under 900,096 files (144,730 fewer) or its quota is raised, a team
    job that starts cannot create its Slurm log, and dies at once. That includes 6486668
    and 6486669.
- **22:37: both started; h16 failed on the quota, h12 runs.** Correction to the line above:
  a job gets new files only while others free some, so it is a lottery, not a sure death.
  - Both created their Slurm logs at 22:37 (6486668 on r12-2, 6486669 on r12-3), then spent
    18 min in setup: torchrun's first line came at 22:55.
  - **h16 (6486669) failed at 22:55:23:** `[Errno 122] Disk quota exceeded: 'outputs'`,
    Hydra's run directory, the first folder the job makes. About 1.2 GPU-h lost.
    Resubmitted from the same clone as job 6490680 at 22:58; pending.
  - **h12 (6486668)** made its `outputs` and `wandb` folders at 22:54–22:55 and is loading
    data. It may still lose its final checkpoint, which needs new files. Its `final_ce` is
    logged before the save.
- **23:08: h12 start check passed** (`2nzbq4bj`, step 152):
  - step-0 loss 11.1875, no non-finite loss;
  - 0.855 s/step, as estimated, so it ends about 00:05;
  - read gate mean 0.441 over the 12 layers at the step-100 eval.
  - It leads the ungated dense h12 at the same LR (`m8iemgcw`, 1 GPU): −0.31 at step 100
    and −0.56 at step 152, as the gate led on AME early.
- **h12 result (6486668, `2nzbq4bj`): it blew up at step 833, and ends behind.**
  - The gradient norm doubled about every 3 steps from step 815 (0.08 to 0.83 at step
    830), then reached 25 at step 833: loss 17.5, clip factor 0.04. LR 0.0035, the 2⁻⁸
    peak on its cosine decay. The read gates show no jump around it (layer 0: 0.490 at
    step 800, 0.476 at 900).
  - It recovered only in part: 6.69 at step 1000, 4.06 at 1500.
  - Before the blow-up it led the ungated run by up to 0.44 (step 200).
  - `final_ce` 3.1729 against 3.0664; last-500 paired gap +0.120. One run.
  - It trained to the end and logged `final_ce`, then failed saving its checkpoint on the file
    quota (`[Errno 122] Disk quota exceeded: 'checkpoint'`, 00:02). No checkpoint.
- **12-03 overnight:** the project fell to 757,259 files, under the soft limit; new files
  work again. The h16 resubmission 6490680 had died at its start at 02:40 (no Slurm log), so
  it went in again at 10:58 as job 6493099.

- **12-03 12:13: h16 started again (6493099, `41hy3cnn`, r14-3); start check passed at step
  299 (12:45):** step-0 loss 11.1875, no non-finite loss, 1.576 s/step (the ungated twin
  1.529), read gate mean 0.489 at step 100. It leads the ungated dense h16 at the same LR
  (`euohd18e`): −0.34 at step 100, −0.13 at step 299. It ends about 16:10.
- **h16 result (6493099, `41hy3cnn`): a tie with the ungated run at the same LR.**
  - `final_ce` 2.8408 against 2.8428 (−0.0020); last-500 paired gap −0.0034.
  - No spike (no rise of 0.1 over the previous 50 steps' median after step 100), no
    non-finite loss; gradient norm at most 0.92 after step 100 (step 114).
  - Slurm COMPLETED 17:43 after 5 h 29 min, 1.5 h late: LEM stalled from 15:55 to 17:40 (see
    [the LR check at h12](#the-lr-check-at-h12-maciej-2026-12-02)). 1.577 s/step of compute.
  - The gated run at 2⁻⁸ (`pwqbzk5k`, Helios) beats it: last-500 paired gap +0.037,
    `final_ce` +0.040 ([the LR check at h16](#the-lr-check-at-h16-on-helios-maciej-2026-12-02)).

### The LR check at h12 (Maciej, 2026-12-02)

Maciej asked for the gated dense and the gated AME model at h12 one LR step either side of
2⁻⁸: is 2⁻⁸ still the best LR after all the changes since it was tuned? Four runs on LEM,
one GPU each.

**Outcome of both LR checks, h12 and h16 (12-05): every grid is closed.** By the edge rule
(below), each best LR has a worse neighbour on both sides. Gaps are paired, over the last
500 steps.

| Model + gate | Size | Best LR | `final_ce` | Its neighbours | Gated − ungated at the same LR | Gated at its best − ungated at its tuned LR |
|---|---|---|---:|---|---:|---:|
| dense | h12 | **2⁻⁷** | 3.0283 (LEM) | 2⁻⁶ +0.080 (blew up); 2⁻⁸ +0.031 | −0.006 at 2⁻⁸ (tie) | −0.037 (vs 2⁻⁸) |
| AME | h12 | 2⁻⁸ | 3.1211 (entropy) | 2⁻⁷ +0.020, 2⁻⁹ +0.044 (both TIMEOUT, at steps 3559/3578) | −0.029 at 2⁻⁸ | −0.029 |
| dense | h16 | **2⁻⁷** | 2.7891 (entropy) | 2⁻⁶ +0.140 (blew up); 2⁻⁸ +0.018 | −0.003 at 2⁻⁹ (tie) | −0.058 (vs 2⁻⁹) |
| AME | h16 | 2⁻⁸ | 2.8516 (entropy) | 2⁻⁷ +0.035; 2⁻⁹ +0.076 (blew up) | −0.035 at 2⁻⁸ | −0.035 |

- **AME keeps 2⁻⁸ with the gate,** at both sizes, and its gate wins at that LR.
- **The gated dense model's best LR is one step up, 2⁻⁷, at both sizes.** At the same LR
  its gate ties the ungated model; its lead comes with the LR step. The ungated model,
  gridded up to 2⁻⁶ on 12-06, does best at 2⁻⁷ too, which splits that lead: the LR gives
  −0.020 at h12 and −0.044 at h16 (two steps), the gate at 2⁻⁷ −0.018 and −0.0145, inside
  the tie band
  ([the ungated runs](#the-ungated-dense-model-at-the-gated-models-lrs-maciej-2026-12-05)).

| Config, `configs/ame_gate/` | LR | Cemetery branch | State (12-03 11:00) |
|---|---|---|---|
| `dense_h12_Aelem_sig_lr7` | 2⁻⁷ | `gate_dense_h12_Aelem_sig_lr7_v3_2026-12-02_21-41-16` | 6490292 failed at start (quota); resubmitted 12-03 as 6493100, pending |
| `dense_h12_Aelem_sig_lr9` | 2⁻⁹ | `gate_dense_h12_Aelem_sig_lr9_v3_2026-12-02_21-41-36` | 6490293 failed at start (quota); resubmitted 12-03 as 6493101, pending |
| `ame_h12_Aelem_sig_lr7` | 2⁻⁷, banks 4 × 2⁻⁷ | `gate_ame_h12_Aelem_sig_lr7_v4_2026-12-02_21-41-49` | 6490294 failed at start (quota); resubmitted 12-03 as 6493102, pending |
| `ame_h12_Aelem_sig_lr9` | 2⁻⁹, banks 4 × 2⁻⁹ | `gate_ame_h12_Aelem_sig_lr9_v4_2026-12-02_21-42-05` | cloned 12-03 once the quota freed; job 6493108, pending |

- **Configs** (`6b8314d2` on `ame_gate`):
  - `ame_h12_Aelem_sig.yaml` is `configs/standard/ame_h12.yaml` (AME v4, LEM) with the gate
    and `dff` 3072. That is the entropy screen arm's model and training recipe, on LEM. At
    2⁻⁸ it is only the base of the AME variants; it has not been submitted.
  - Each variant differs from its base only in the LR and the run's names. AME's banks stay
    at 4× the LR, so they move with it.
  - Tests in `tests/test_dense_gates.py` pin both, and the base against the screen arm.
- **Submitted 22:04:** LEM's login node stopped answering at 21:45, even at the TCP level,
  just before the `sbatch`, and answered again at 22:03. All three pend on the PLGrid GPU
  cap (128 of 128). The project still held 1,044,775 files, so a job that starts before it
  is under the soft limit dies at once; the AME 2⁻⁹ clone waits for that too.
- **23:14–23:16: all three started and failed at once, on the file quota.** Each died at
  0 s with no Slurm log (exit code 0:53): the project, still at 1,044,827 files, had no
  freed file for the log. No GPU time was spent. They stay unsubmitted until the quota
  frees or Maciej moves them (Helios starts jobs at once and has no file quota).
- **12-03 12:09-12:14: all four started on LEM** (W&B: dense 2⁻⁷ `mn4us9qy`, dense 2⁻⁹
  `wob2kyj6`, AME 2⁻⁷ `w2rs12pi`, AME 2⁻⁹ `cdjiw2xs`).
  - **Dense start checks passed at step ~133 (12:44):** step-0 loss 11.1875, no non-finite
    loss, 3.47 and 3.45 s/step (expected ~3.46), read gate mean 0.496 and 0.481 at step 100.
    They end about 16:30.
  - Against the gated 2⁻⁸ run (`2nzbq4bj`) at the same step: 2⁻⁷ trails, +0.91 at step 100
    and +1.03 at 132, a slower start, not a spike; 2⁻⁹ leads a little, −0.03 and −0.09.
  - **AME start checks passed at step ~127 (12:45):** step-0 loss 11.1875, no non-finite
    loss, 3.98 and 3.99 s/step (expected ~3.95), read gate mean 0.575 (2⁻⁷) and 0.507
    (2⁻⁹) at step 100. They end about 17:00.
  - Against the screen's gated 2⁻⁸ run (`f61hxi18`, entropy) at the same step: 2⁻⁷ trails,
    +1.00 at step 100 and +0.88 at 125; 2⁻⁹ leads, −0.09 and −0.13.
- **The 2⁻⁸ points:**
  - Dense: the 4-GPU gated run, job 6486668 (`2nzbq4bj`, done; blew up at step 833). 1 GPU tied 4 GPUs within 0.003.
  - AME: the screen's `Aelem_sig`, `f61hxi18` (`final_ce` 3.1211), on entropy. Entropy runs
    sit level with LEM or up to 0.016 behind, about what one LR step may change. A clean
    LEM triplet needs the base at 2⁻⁸ on LEM too, a fifth run (Maciej's call).
- **Dense 2⁻⁸ again, on 1 GPU (Maciej, 12-03):** the 4-GPU run blew up at step 833, so the
  dense check had no usable 2⁻⁸ point, while 2⁻⁷ trained without a spike (gradient norm at
  most 0.51 after step 100, by step 2763). The rerun is the base `dense_h12_Aelem_sig` as it
  stands: the 4-GPU run's data, init and recipe, another reduction order.
  - Submitted 15:44 as LEM job 6494620 (branch
    `gate_dense_h12_Aelem_sig_lr8_v3_2026-12-03_15-42-24`, key from stdin). Clone checked:
    255 files, no live secret line, the expected `#SBATCH` lines.
  - It pairs with the 2⁻⁷ and 2⁻⁹ runs: LEM, 1 GPU, same seed.
  - 17:46: pending on priority; Slurm plans its start for 12-04 01:03.
  - **Started 12-03 18:54** on r14-7, two hours before Slurm's forecast; in setup at 19:16.
  - Setup took an hour, the data index 49 min of it (19:06-19:55, on the stalled Lustre);
    training from 19:57 (W&B `j2f7vqhz`).
  - **Start check passed at step 158 (20:07):** step-0 loss 11.1875, no non-finite loss,
    3.455 s/step (3.76 s wall with the evals), read gate mean 0.452 at step 100 (the 4-GPU
    run 0.441). Level with the 4-GPU 2⁻⁸ run at the same steps: 5.594 both at step 100,
    4.844 against 4.906 at 158. Training ends about 23:56, inside its 01:54 limit.
- **12-03 15:55-17:40: LEM stalled all five running jobs at once,** on five nodes (the four
  h12 runs and the h16 run above).
  - Wall time per step rose from 3.5 s to 13-46 s (means over 100 steps), from single steps
    that hung 2-4 min. The logged `step_time` stayed flat (3.47 s dense, 3.98 s AME), so the
    GPUs were not slower: the time went outside the step, to something the nodes share
    (storage or network).
  - W&B's internal log shows upload retries in that window (`file_stream`: EOF, broken pipe,
    16:08-16:28).
  - From about 17:40 the runs are back at their normal pace. At 17:50 the dense runs were at
    step ~3590 of 3815 (training ends ~18:05) and the AME runs at ~3120 (~18:40). Their 7 h
    limits end at 19:09-19:12.
- **17:50 onwards: the stall came back, and the AME runs hit their limit.**
  - 13-25 s/step again from about 17:50. The dense runs logged their last step at 18:34 and
    `final_ce`, and ended COMPLETED at 18:43.
  - Both AME runs ended TIMEOUT at 19:12:36 (7 h), at steps 3559 (2⁻⁷) and 3578 (2⁻⁹) of
    3815. They have no `final_ce` and no checkpoint: the configs save only at the end
    (`interval: -1`), and the trainer does not catch Slurm's time-limit signal. A user
    cannot raise a time limit on LEM (`scontrol update`: "Access/permission denied").
  - **The cause is LEM's Lustre, read by the data loader** (FineWeb is on `/lustre/pd01`),
    seen at 18:46 on r10-2 (AME 2⁻⁷):
    - each of the two data-loader workers had a thread waiting in `cl_sync_io_wait` (the
      Lustre client's I/O wait), in state `I`;
    - they read 10-50 KB/s through memory maps (`rchar` flat, `read_bytes` rising);
    - the GPU sat at 0% (121 W) and ran one 4 s step every ~25 s.
- **Results (12-03 19:15; dense rows updated 12-04 02:55):**

  | Model + gate | LR | W&B | Cluster | State | Steps | `final_ce` | Last-500 paired gap |
  |---|---|---|---|---|---:|---:|---|
  | dense | 2⁻⁶ | `3zlmp3vn` | LEM | edge-rule run (6495762), finished 02:52; blew up at step 1104 | 3815 | 3.1006 | +0.080 vs 2⁻⁷; +0.049 vs 2⁻⁸ |
  | dense | 2⁻⁷ | `mn4us9qy` | LEM | finished | 3815 | **3.0283** | −0.037 vs ungated 2⁻⁸ (`m8iemgcw`, 3.0664); −0.092 vs 2⁻⁹ |
  | dense | 2⁻⁸ | `2nzbq4bj` | LEM | blew up at step 833 (4 GPUs) | 3815 | 3.1729 | +0.120 vs ungated 2⁻⁸ |
  | dense | 2⁻⁸ | `j2f7vqhz` | LEM | rerun (6494620), finished 23:46 | 3815 | 3.0605 | +0.031 vs 2⁻⁷; −0.006 vs ungated 2⁻⁸; −0.060 vs 2⁻⁹ |
  | dense | 2⁻⁹ | `wob2kyj6` | LEM | finished | 3815 | 3.1211 | +0.054 vs ungated 2⁻⁸ |
  | AME | 2⁻⁷ | `w2rs12pi` | LEM | TIMEOUT | 3559 | | +0.020 vs gated 2⁻⁸ (`f61hxi18`), steps 3060-3559 |
  | AME | 2⁻⁸ | `f61hxi18` | entropy | finished | 3815 | 3.1211 | −0.029 vs the screen's ungated control (`pl7uweqs`, entropy) |
  | AME | 2⁻⁹ | `cdjiw2xs` | LEM | TIMEOUT | 3578 | | +0.044 vs gated 2⁻⁸, steps 3079-3578 |

  - **AME: 2⁻⁸ stays the best LR.** Both neighbours trail it over the last 500 common steps,
    at 80-94% of training. The 2⁻⁷ gap shrank as the LR decayed (+0.028 over steps
    2628-3127, +0.020 over 3060-3559). The 2⁻⁸ run is on entropy, where runs sit level with
    LEM or up to 0.016 behind; on LEM it would likely lead by as much or more.
  - **Dense: 2⁻⁷ is the best LR, now inside the grid (23:55).** It is stable (gradient norm
    at most 0.51 after step 100, no spike) and leads its neighbours on both sides:
    - 2⁻⁸ (the rerun `j2f7vqhz`, stable: gradient norm at most 0.71, no spike) trails it by
      0.031. 2⁻⁸ leads early (−0.44 over the first quarter) and falls behind from the
      third (+0.006, then +0.028 in the last quarter).
    - 2⁻⁶ blew up at step 1104 (below).
  - **At the same LR the gate ties the ungated model:** 2⁻⁸ gated against ungated is −0.006
    over the last 500 steps, inside the ±0.022 band. The −0.037 of 2⁻⁷ comes with the LR
    step, as at h16 (2⁻⁹ tied there, −0.003). The ungated dense h12 ran at 2⁻⁷ only in the
    11-06 sweep (`6ldjhbyd`), on the recipe of that time, where 2⁻⁸ was best
    ([stage_1_report.md](archive/stage_1_report.md)). Whether the gate is what makes 2⁻⁷
    pay off is open until the ungated model runs at 2⁻⁷ on today's recipe.
- **The edge rule (Maciej, 12-03): a grid whose best LR is on its edge gets one more run, one
  step past that edge,** until the best LR has a worse neighbour on both sides. Dense h12's
  best, 2⁻⁷, is the top of its grid, so 2⁻⁶ follows; AME h12's 2⁻⁸ is already inside.
  - Config `dense_h12_Aelem_sig_lr6` (`53207b9c`): the base at 2⁻⁶, with a 10 h limit instead
    of 7 h, for the stall above. A test pins it to the base but for the LR, the names and
    the limit.
  - Submitted 19:59 as LEM job 6495762 (branch
    `gate_dense_h12_Aelem_sig_lr6_v3_2026-12-03_19-58-11`, key from stdin). Clone checked:
    256 files, no live secret line, the expected `#SBATCH` lines.
  - It pairs with 2⁻⁷ (`mn4us9qy`): LEM, 1 GPU, same seed. If 2⁻⁶ wins, 2⁻⁵ follows.
  - **Started 22:05** on r18-7 (W&B `3zlmp3vn`). **Start check passed at step 153 (22:20):**
    step-0 loss 11.1875, no non-finite loss, 3.451 s/step, read gate mean 0.536. Level with
    2⁻⁷ at the same steps: 6.406 both at step 100, 5.938 against 6.000 at 153. Both trail
    2⁻⁸ this early (5.594 at step 100), as 2⁻⁷ did before it finished best. Training ends
    about 02:08, inside its 08:05 limit.
  - **It blew up at step 1104 (seen 23:50):**
    - it already trailed 2⁻⁷ by 0.11-0.20 from step ~300 (50-step means);
    - from step 1104 the loss jumped from about 3.56 to 6.1 (50-step mean 6.13 over steps
      1100-1149), with a gradient norm of 7.81 at step 1113;
    - it is recovering, still +0.33 behind 2⁻⁷ over steps 1600-1649.
  - **So the dense h12 grid is closed at 2⁻⁷:** worse neighbours on both sides, and no 2⁻⁵.
    The 4-GPU 2⁻⁸ run, after its step-833 blow-up, still ended 0.126 behind its rerun.
  - **Finished 12-04 02:52** (Slurm COMPLETED, W&B finished), 44 min after the estimate:
    `final_ce` 3.1006. Over the last 500 steps it trails 2⁻⁷ by 0.080 and 2⁻⁸ by 0.049.
    Every point of the grid has ended, so the close stands.

### The LR check at h16, on Helios (Maciej, 2026-12-02)

Maciej asked for the same check at h16, one LR step either side of each model's LR, on
Helios: four jobs, each one node of 4 GH200.

| Config, `configs/ame_gate/` | LR | Job | Cemetery branch |
|---|---|---|---|
| `dense_h16_Aelem_sig_4gpu_helios_lr8` | 2⁻⁸ | 27273439 | `gate_dense_h16_Aelem_sig_lr8_v3_4gpu_helios_2026-12-02_21-59-34` |
| `dense_h16_Aelem_sig_4gpu_helios_lr10` | 2⁻¹⁰ | 27273440 | `gate_dense_h16_Aelem_sig_lr10_v3_4gpu_helios_2026-12-02_21-59-50` |
| `ame_h16_Aelem_sig_4gpu_helios_lr7` | 2⁻⁷, banks 4 × 2⁻⁷ | 27273441 | `gate_ame_h16_Aelem_sig_lr7_v4_4gpu_helios_2026-12-02_22-00-05` |
| `ame_h16_Aelem_sig_4gpu_helios_lr9` | 2⁻⁹, banks 4 × 2⁻⁹ | 27273442 | `gate_ame_h16_Aelem_sig_lr9_v4_4gpu_helios_2026-12-02_22-00-24` |

- **Configs** (`9be912eb` on `ame_gate`):
  - Two Helios bases. Each is a flattened copy that composes to the same model, data and
    training as its twin: the gated dense 4-GPU config on LEM, and the entropy screen arm
    `h16_Aelem_sig`.
  - At dense's 2⁻⁹ and AME's 2⁻⁸ they are only bases; neither has been submitted.
  - Each variant differs from its base only in the LR and the run's names. AME's banks stay
    at 4× the LR. Tests in `tests/test_dense_gates.py` pin both.
- **Submitted 22:01,** as the other runs: the local half with the secrets unset, the clones
  checked (254 files each, no live secret line, the expected `#SBATCH` lines), and `sbatch`
  with the W&B key from stdin.
- **Queue:** pending on priority. A 4-GPU test job at 21:55 was forecast for 12-16.
  - Slurm's forecasts have run days pessimistic.
  - No maintenance is announced. The GPU partition was offline from 11-09 to 11-27 only.
- **Data:** FineWeb from the `$SCRATCH` copy, refreshed 11-27 and trusted to about 12-25.
- **Expected:** dense about 3.4 h, AME about 4 h, from their 4-GPU H100 runs.
- **Dense 2⁻⁸ started at 22:03,** two minutes after the submit (27273439, `pwqbzk5k`, node
  x1002c5s3b1n0). Start check at step 142, passed:
  - FineWeb from `$SCRATCH`; 354,191,104 parameters, the matched count;
  - step-0 loss 11.1875, no non-finite loss;
  - read gate mean 0.530 over the 16 layers at the step-100 eval.
  - **2.183 s/step** (median from step 10), 45% slower than the 4-GPU H100 runs on LEM
    (~1.5). The run should take about 4.8 h, inside its 8 h limit.
  - **It trails the ungated dense h16 at 2⁻⁹** (`euohd18e`, LEM) by +0.56 at step 142. The
    gap opened between steps 20 and 40 (+0.03 to +0.44), during warmup, and has held at
    +0.45 to +0.6 since. No spike: the largest rise above the running minimum is 0.19 (step
    35), against 0.22 in `euohd18e` (step 97). A new measurement, with an LR and a model
    unlike the reference's: no verdict before the end.
  - **By step 1533 (23:08) the gap had closed:** +0.016 at step 1000, level at step 1533
    (3.156 both). 2.127 s/step, so it ends about 02:45. The read gate mean fell from
    0.530 (step 100) to 0.362.
- **Results, 12-03 11:00 (three of four):**

  | Run | W&B | State | `final_ce` | Last 500 | s/step | Last-500 paired gap |
  |---|---|---|---:|---:|---:|---|
  | dense 2⁻⁸ | `pwqbzk5k` | finished 02:55 | 2.8008 | 2.7620 | 2.130 | −0.041 vs ungated 2⁻⁹ (`euohd18e`, LEM); −0.094 vs gated 2⁻¹⁰ |
  | dense 2⁻¹⁰ | `0zduqfn2` | Slurm FAILED 08:01, after its last step and `final_ce` | 2.8984 | 2.8563 | 2.008 | +0.054 vs ungated 2⁻⁹ |
  | AME 2⁻⁹ | `763tfgy7` | Slurm FAILED 09:13, after its last step and `final_ce` | 2.9268 | 2.8791 | 2.458 | +0.076 vs gated 2⁻⁸ (`apwaw6a9`, entropy) |
  | AME 2⁻⁷ | none | FAILED at its start twice: 27273441 (02:17, I/O error on pr3) and the rerun 27295552 (12:29-12:41, log unreadable: pr3 down again) | | | | |

  - **AME 2⁻⁹ blew up early:** +4.31 above its running minimum at step 148, near the LR
    peak, as two SiLU arms did at h16. Its gap mixes the LR with that episode's cost.
  - Neither dense run spiked (largest rises 0.25 at step 161 and 0.16).
  - **"Crashed" came after `final_ce`:** both runs logged all 7630 steps and `final_ce`,
    then ended without W&B's clean finish, within their 8 h limit. Slurm (12:15): 27273440
    ran 01:40-08:01 and 27273442 ran 01:56-09:13, both FAILED with exit code 1.
  - **Helios's group storage (pr3) is failing:** at 12:16 reading their Slurm logs gave
    `Input/output error` and `Cannot send after transport endpoint shutdown`. That is why
    commands there hung from about 10:50. The clones, the logs and the pixi env all live
    on pr3. Both runs took about an hour to reach W&B (02:39, 02:57), so pr3 was slow
    from about 01:40; the end-of-run checkpoint write is the likely failure. Their
    `final_ce` stands.
  - **12:20: pr3 reads and writes again,** and the logs give the reasons:
    - AME 2⁻⁷ (27273441) died at its start, 02:17: `[Errno 5] Input/output error:
      'outputs'`, Hydra's run folder. The storage, not the experiment. Resubmitted from
      the same clone at 12:21 as job 27295552.
    - **The rerun failed too:** 27295552 ran 12:29-12:41 (12 min 52 s, exit code 1), before
      W&B. At 12:43 its log could not be read: `Cannot send after transport endpoint
      shutdown`, pr3 down again. Not resubmitted: Maciej chooses between Helios, once its
      storage holds, and entropy, where its 2⁻⁸ point `apwaw6a9` ran.
    - dense 2⁻¹⁰ logged `final_ce` at 07:48, then exited with code 1 and saved no
      checkpoint; heartbeat warnings 06:08-06:14 mark the stalls.
    - AME 2⁻⁹ logged `final_ce`, saved its model checkpoint at 08:58, then exited with
      code 1.
  - The gated dense 2⁻⁹ point is LEM job 6493099 (`41hy3cnn`): finished 12-03 17:43,
    `final_ce` 2.8408.
- **Dense h16 with the gate, by LR (12-03 17:50):** 2⁻⁸ is the best of three. On 12-04 2⁻⁷
  beat it (2.7891, below).

  | LR | Run | Cluster | `final_ce` | Last-500 paired gap vs 2⁻⁸ |
  |---|---|---|---:|---:|
  | 2⁻⁸ | `pwqbzk5k` | Helios | 2.8008 | 0 |
  | 2⁻⁹ | `41hy3cnn` | LEM | 2.8408 | +0.037 |
  | 2⁻¹⁰ | `0zduqfn2` | Helios | 2.8984 | +0.094 |

  - Against the ungated dense h16 at its tuned 2⁻⁹ (`euohd18e`, 2.8428), the gate at 2⁻⁸
    gains 0.041 (paired) and at 2⁻⁹ ties (−0.003). 2⁻⁷ on entropy (below) tells whether the
    gated optimum lies higher still.
  - That −0.041 mixes the gate with the LR step. The ungated model at 2⁻⁸ ran only before
    QK-norm and the shift, and was unstable (`ezzyvpn8`: 102 spike steps, `final_ce` 3.4346,
    [standard_model_improvements.md](standard_model_improvements.md)). The current ungated
    recipe at 2⁻⁸ has not run, so whether the gate or the recipe made 2⁻⁸ trainable is open.
  - The pairs cross clusters (Helios GH200, LEM H100) at the same seed and GPU count: the
    batches match, the hardware does not.
- **One step further up: dense 2⁻⁷ on entropy (Maciej, 12-03):** 2⁻⁸ beat 2⁻¹⁰, so 2⁻⁷ tells
  whether the best LR lies above 2⁻⁸.
  - Config `dense_h16_Aelem_sig_4gpu_entropy_lr7` (`0598f605`): the gated dense 4-GPU LEM
    config at 2⁻⁷ on 4 of h100a's H100s, checkpoint on `/storage_nvme_3`; a test pins it.
  - Submitted 12:55 as job 51237, pending (branch
    `gate_dense_h16_Aelem_sig_lr7_v3_4gpu_entropy_2026-12-03_12-54-49`, key from stdin).
    Entropy budget: 44,940 of 100,000 GPU-min used; this run needs about 850.
  - The triplet spans three clusters: 2⁻⁸ and 2⁻¹⁰ on Helios, 2⁻⁹ on LEM, 2⁻⁷ on entropy.
  - **Queue (15:23):** h100a had one GPU free. Slurm puts the start at 12-04 06:47, when
    another user's 4-GPU job reaches its 4-day limit. `sbatch --test-only` gave the same
    start for 456 GB or 300 GB and a 6 h or 4.5 h limit, so the GPUs bind, not memory
    (the h16 screen's 4-GPU runs peaked at 245–318 GB of RAM).
  - **Started 12-04 04:34** on h100a, two hours before Slurm's forecast (W&B `doma3i9b`).
    **Start check passed at step 188 (04:44):**
    - step-0 loss 11.1875, no non-finite loss, no spike after step 100;
    - gradient norm at most 0.49 after step 100; the largest rise above the running minimum
      is 0.34 at step 30, in warmup (`pwqbzk5k` 0.19 at step 35);
    - 1.472 s/step (1.65 s wall with the evals), read gate mean 0.544 at step 100 (`pwqbzk5k`
      0.530).
    - Like 2⁻⁷ at h12, it trails the lower LR this early: 6.344 against 2⁻⁸'s 6.250 at step
      100, 5.656 against 5.438 at 188.
    - Training ends about 08:08, inside its 10:34 limit.
  - **Finished 12-04 07:59** (Slurm COMPLETED, W&B finished): `final_ce` **2.7891**, the best
    of the four LRs. No spike; gradient norm at most 0.49 after step 100; 1.477 s/step;
    peak 36.8 GiB, as the others.

    | LR | Run | Cluster | `final_ce` | Last-500 paired gap vs 2⁻⁷ |
    |---|---|---|---:|---:|
    | 2⁻⁶ | `rtag0aeg` | entropy | 2.9180, blew up (below) | +0.140 |
    | 2⁻⁷ | `doma3i9b` | entropy | **2.7891** | 0 |
    | 2⁻⁸ | `pwqbzk5k` | Helios | 2.8008 | +0.018 |
    | 2⁻⁹ | `41hy3cnn` | LEM | 2.8408 | +0.055 |
    | 2⁻¹⁰ | `0zduqfn2` | Helios | 2.8984 | +0.112 |

    - Its lead over 2⁻⁸ grew through training: 2⁻⁷ − 2⁻⁸ was +0.082, +0.025, +0.012 and
      −0.010 by quarter, −0.018 over the last 500 steps. That is inside the ±0.022 band,
      and the pair crosses clusters (H100 against GH200). Still, the lowest loss of the
      grid sits at its top edge.
    - Against the ungated dense h16 at 2⁻⁹ (`euohd18e`): −0.058. The same caveat as at 2⁻⁸:
      it mixes the gate with two LR steps, and the ungated model has not run at 2⁻⁸ or 2⁻⁷
      on today's recipe.
  - **The edge rule: 2⁻⁶ follows (12-04 08:05).**
    - Config `dense_h16_Aelem_sig_4gpu_entropy_lr6` (`0ec96e29`): the 2⁻⁷ config at 2⁻⁶ with
      a checkpoint folder of its own; a test pins it to the 2⁻⁷ config but for the LR, the
      names and that folder.
    - Submitted 08:05 as entropy job 51426 (branch
      `gate_dense_h16_Aelem_sig_lr6_v3_4gpu_entropy_2026-12-04_08-04-53`, key from stdin).
      Clone checked: 258 files, no live secret line, the expected `#SBATCH` lines.
    - Entropy budget: 46,051 of 100,000 GPU-min used; this run needs about 850. With the AME
      2⁻⁷ run it fills my 8-GPU cap there.
    - It pairs with 2⁻⁷ (`doma3i9b`): entropy, 4 GPUs, same seed. If 2⁻⁶ wins, 2⁻⁵ follows.
    - **Started 08:46** on h100a next to the AME 2⁻⁷ run (W&B `rtag0aeg`). **Start check
      passed at step 153 (08:55):** step-0 loss 11.1875, no non-finite loss, no spike,
      gradient norm at most 0.31 after step 100, 1.473 s/step, read gate mean 0.520. It
      trails 2⁻⁷ this early (6.062 against 5.969 at step 153), as each higher LR has.
      Training ends about 12:18, inside its 14:46 limit.
  - **2⁻⁶ finished 12-04 12:07 (Slurm COMPLETED, W&B finished) and blew up:** `final_ce`
    2.9180.
    - It trailed 2⁻⁷ from the start (+0.29 over steps 500-599) and spiked from step 638
      (+0.46 over steps 650-699).
    - From step ~1880 it diverged: the loss reached 31.0 near step 1910, with a gradient
      norm of 13.4.
    - It recovered slowly (+1.97 over steps 2000-2499, +0.39 over 3000-3999) and ended
      0.140 behind 2⁻⁷ over the last 500 steps (0.122 behind 2⁻⁸).
  - **So the dense h16 grid is closed at 2⁻⁷:** 2⁻⁶ above it blew up and 2⁻⁸ below it
    trails by 0.018. No 2⁻⁵.
- **AME 2⁻⁷ moved to entropy (Maciej, 12-03):** next to its 2⁻⁸ point `apwaw6a9`, on the
  same hardware.
  - Config `h16_Aelem_sig_lr7` (`f8add26a`): the screen arm `h16_Aelem_sig` at 2⁻⁷, banks
    at 4 × 2⁻⁷, its final checkpoint in a folder of its own on `/storage_nvme_3`. A test
    pins it to the screen arm but for the LR, and to its Helios twin's training.
  - Submitted 15:44 as job 51297 (branch `gate_h16_Aelem_sig_lr7_2026-12-03_15-42-43`, key
    from stdin). Clone checked: 256 files, no live secret line, the expected `#SBATCH`
    lines.
  - It queues behind the dense 2⁻⁷ job 51237: h100a frees one 4-GPU slot at a time. The
    two runs need about 850 + 1,000 GPU-min of the entropy budget.
  - **Started 12-04 06:48** on h100a next to the dense 2⁻⁷ run (W&B `gyfu6879`). **Start
    check passed at step 180 (06:58):**
    - step-0 loss 11.1875, no non-finite loss, no spike;
    - gradient norm at most 0.51 after step 100; the largest rise above the running minimum
      is 0.13 at step 21. It is past step 148, where 2⁻⁹ blew up near the LR peak.
    - 1.769 s/step (`apwaw6a9` 1.779; 1.91 s wall with the evals), read gate mean 0.537 at
      step 100.
    - Like the other 2⁻⁷ runs, it trails the lower LR this early: 5.000 against 2⁻⁸'s 4.719
      at step 180.
    - Training ends about 10:55, inside its 12:48 limit. Sharing the node left the dense run
      at its pace (1.478 s/step).
  - **Finished 12-04 10:48** (Slurm COMPLETED, W&B finished): `final_ce` 2.8848, 0.035
    behind 2⁻⁸ over the last 500 steps (+0.033 in `final_ce`).
    - It trailed 2⁻⁸ throughout: +0.184, +0.089, +0.065, +0.042 by quarter.
    - One brief spike episode, at steps 1234-1259: the loss rose 0.31, gradient norm at
      most 0.35.

    | LR | Run | Cluster | `final_ce` | Last-500 paired gap vs 2⁻⁸ |
    |---|---|---|---:|---:|
    | 2⁻⁷ | `gyfu6879` | entropy | 2.8848 | +0.035 |
    | 2⁻⁸ | `apwaw6a9` | entropy | **2.8516** | 0 |
    | 2⁻⁹ | `763tfgy7` | Helios | 2.9268, blew up at step 148 | +0.076 |

  - **So the AME h16 grid is closed at 2⁻⁸,** the screen's LR, worse on both sides. 2⁻⁷ and
    2⁻⁸ are a same-cluster pair: entropy, same seed and GPU count.
- **The 2⁻⁹ (dense) and 2⁻⁸ (AME) points are on other clusters:**
  - dense: job 6493099 (`41hy3cnn`, `final_ce` 2.8408), on LEM;
  - AME: `apwaw6a9` (`final_ce` 2.8516), on entropy, where its 2⁻⁷ point now runs too.
  - Helios's GH200s are also other hardware. Same-cluster pairs: dense 2⁻⁸ and 2⁻¹⁰ on
    Helios; AME 2⁻⁷ and 2⁻⁸ on entropy, once 51297 has run.
- **The edge rule (Maciej, 12-03; [the h12 check](#the-lr-check-at-h12-maciej-2026-12-02)):**
  both h16 grids have their best LR at the top, 2⁻⁸, so the 2⁻⁷ runs (dense 51237, AME
  51297) are the step past the edge. If 2⁻⁷ wins either, 2⁻⁶ follows on entropy.
  - Dense: 2⁻⁷ won (2.7891), so 2⁻⁶ ran (job 51426) and blew up (2.9180): closed at 2⁻⁷.
  - AME: 2⁻⁷ lost (+0.035): closed at 2⁻⁸.
  - Both grids are closed (12-05), as are the two at h12.

### The ungated dense model at the gated model's LRs (Maciej, 2026-12-05)

**Outcome (12-06, final): both dense models do best at 2⁻⁷, at both sizes, and there the
gate leads by only −0.018 (h12) and −0.0145 (h16), inside the ±0.022 tie band. By the rule
set before the runs, the dense gate adds nothing: its lead over the ungated model at its old
tuned LR was the LR.** Its edge has the same sign in every quarter of training at both
sizes; one seed cannot tell that from noise. Every grid is closed: 2⁻⁶ is worse than 2⁻⁷
for both models at both sizes (the edge rule, at the end of this section) and blew up in
three of the four runs. The gate did not make 2⁻⁶ safe: at h12 the gated run blew up and
the ungated one did not.

Paired gaps over the last 500 steps, same seed:

| Size | LR | Gated: W&B, cluster, `final_ce` | Ungated: W&B, cluster, `final_ce` | Gated − ungated |
|---|---|---|---|---:|
| h12 | 2⁻⁶ | `3zlmp3vn`, LEM, 3.1006 (blew up at step 1104) | `1wz6e9kc`, LEM, 3.0713 | +0.032 (gated blew up) |
| h12 | **2⁻⁷** | `mn4us9qy`, LEM, **3.0283** | `pc13v40d`, LEM, **3.0430** | −0.018 (tie) |
| h12 | 2⁻⁸ | `j2f7vqhz`, LEM, 3.0605 | `m8iemgcw`, LEM, 3.0664 | −0.006 (tie) |
| h12 | 2⁻⁹ | `wob2kyj6`, LEM, 3.1211 | not run on v3 | |
| h16 | 2⁻⁶ | `rtag0aeg`, entropy, 2.9180 (blew up, loss 31 near step 1910) | `u2ps18mb`, entropy, 2.8809 (blew up, loss 9.5 at step 1399) | +0.040 (both blew up) |
| h16 | **2⁻⁷** | `doma3i9b`, entropy, **2.7891** | `ykvdysy0`, entropy, **2.7959** | −0.0145 (tie) |
| h16 | 2⁻⁸ | `pwqbzk5k`, Helios, 2.8008 | `aomp869g`, entropy, 2.8350 | −0.029 (across clusters) |
| h16 | 2⁻⁹ | `41hy3cnn`, LEM, 2.8408 | `euohd18e`, LEM, 2.8428 | −0.003 (tie) |
| h16 | 2⁻¹⁰ | `0zduqfn2`, Helios, 2.8984 | not run on v3 | |

- **The ungated model's LR steps, paired:**
  - h12: 2⁻⁶ − 2⁻⁷ = +0.030; 2⁻⁷ − 2⁻⁸ = −0.020. Closed at 2⁻⁷.
  - h16: 2⁻⁶ − 2⁻⁷ = +0.086 (blew up); 2⁻⁷ − 2⁻⁸ = −0.032 on the same hardware;
    2⁻⁸ − 2⁻⁹ = −0.012 across clusters (entropy against LEM; entropy runs sit level with
    LEM or up to 0.016 behind); 2⁻⁷ − 2⁻⁹ = −0.044. Closed at 2⁻⁷.
- **How the gated model's lead splits** (gated at 2⁻⁷ − ungated at its tuned LR):
  - h12: −0.037 = −0.020 from the LR step + −0.018 from the gate.
  - h16: −0.058 = −0.044 from two LR steps + −0.0145 from the gate.
- **Over training,** ungated − gated at 2⁻⁷, by quarter:
  - h12: +0.003, +0.024, +0.021, +0.018;
  - h16: +0.034, +0.026, +0.018, +0.015.
- **Health of the three ungated runs:**
  - no non-finite loss;
  - gradient norm after step 100 at most 0.55 (h12 2⁻⁷), 0.62 (h16 2⁻⁸) and 0.60 (h16 2⁻⁷);
  - 3.402, 1.442 and 1.438 s/step;
  - one short burst in h16 2⁻⁸, +0.15 over steps 650-658, back by step 666; none at 2⁻⁷;
  - Slurm COMPLETED: 51660 and 51661 by 03:25, 6516042 at 05:05.

At the same LR the dense gate ties the ungated model, and the gated model did best one step
(h12) or two (h16) above the ungated model's tuned LR (the outcome table in
[the h12 check](#the-lr-check-at-h12-maciej-2026-12-02)). On recipe v3 the ungated model
ran only at its tuned LR: h12 at 2⁻⁸ (`m8iemgcw`), h16 at 2⁻⁹ (`euohd18e`, 4 GPUs;
`l8anei0x`, 1 GPU). Maciej approved three runs that give it the gated model's LRs.

| Config, `configs/ame_gate/` | LR | Cluster | Job | Cemetery branch | Pairs with |
|---|---|---|---|---|---|
| `std_dense_h12_lr7` | 2⁻⁷ | LEM, 1 GPU, 10 h | 6516042 | `std_dense_h12_lr7_v3_2026-12-06_00-00-51` | `m8iemgcw` (ungated 2⁻⁸), `mn4us9qy` (gated 2⁻⁷) |
| `std_dense_h16_4gpu_entropy_lr8` | 2⁻⁸ | entropy, 4 GPUs, 6 h | 51660 | `std_dense_h16_lr8_v3_4gpu_entropy_2026-12-06_00-01-16` | its 2⁻⁷ twin; across clusters `pwqbzk5k` (gated 2⁻⁸), `euohd18e` (ungated 2⁻⁹) |
| `std_dense_h16_4gpu_entropy_lr7` | 2⁻⁷ | entropy, 4 GPUs, 6 h | 51661 | `std_dense_h16_lr7_v3_4gpu_entropy_2026-12-06_00-01-41` | `doma3i9b` (gated 2⁻⁷) |

- **Configs** (`677d8e71` on `ame_gate`): copies of `configs/standard/dense_h12.yaml` and
  `dense_h16_4gpu.yaml`, flattened. A test pins each to its standard config but for the
  LR, and on entropy the cluster and the final checkpoint's folder. The h12 run gets 10 h
  instead of 7 h, for LEM's Lustre stalls.
- **Where:** h12 on LEM, next to its two references. h16 on entropy, so that the deciding
  pair, gated against ungated at 2⁻⁷, runs on the same hardware (`doma3i9b`); the two
  4-GPU jobs fill my 8-GPU cap there.
- **Submitted 12-06 00:07,** as the other runs: the local half with the secrets unset, the
  clones checked (260, 261 and 261 files, no live secret line, the expected `#SBATCH`
  lines), and `sbatch` with the W&B key from stdin.
  - Entropy budget: 47,507 of 100,000 GPU-min used; the two runs need about 1,650.
  - LEM project 649: 677,689 inodes used (soft limit 900,096).
- **The h16 runs started 12-06 00:08** on h100a, both at once (W&B `aomp869g` at 2⁻⁸,
  `ykvdysy0` at 2⁻⁷). **Start checks passed at steps 187 and 200 (00:19):**
  - dff 4096 and no gate in the logged config; step-0 loss 11.1875; no non-finite loss;
    no spike after step 100; gradient norm at most 0.62 after step 100;
  - 1.442 and 1.432 s/step; training ends about 03:35-03:40, inside the 06:08 limit;
  - 2⁻⁸ rose 0.94 above its running minimum at step 85, just past the LR peak (warmup ends
    at step 76), and recovered; 2⁻⁷'s largest rise is 0.25 (step 61);
  - the ungated 2⁻⁷ trails the gated one this early: 5.688 against 5.562 at step 200.
- **The h12 run started 12-06 01:03** on r10-16 (W&B `pc13v40d`). **Start check passed at
  step 161 (01:31):**
  - dff 3072 and no gate in the logged config; step-0 loss 11.25, as `m8iemgcw`; no
    non-finite loss, no spike, gradient norm at most 0.51 after step 100; 3.402 s/step
    (`m8iemgcw` 3.387);
  - level with the gated 2⁻⁷ run (5.938 against 5.969 at step 161) and, like it, behind
    2⁻⁸ this early (5.406 at 161);
  - training ends about 05:17, inside its 11:03 limit.
- **How to read them:** if the ungated model at 2⁻⁷ comes within ±0.022 of the gated one
  at 2⁻⁷, the dense gate adds nothing and the gain was the LR.
**The edge rule: 2⁻⁶ for the ungated model (12-06).** 2⁻⁷ won both ungated grids, h12
{2⁻⁸, 2⁻⁷} and h16 {2⁻⁹, 2⁻⁸, 2⁻⁷}, so one more step up encloses the optimum. Each 2⁻⁶ run
has the cluster, GPU count and seed of its 2⁻⁷ point.

| Config, `configs/ame_gate/` | LR | Cluster | Job | Cemetery branch | Pairs with |
|---|---|---|---|---|---|
| `std_dense_h12_lr6` | 2⁻⁶ | LEM, 1 GPU, 10 h | 6517059 | `std_dense_h12_lr6_v3_2026-12-06_05-16-03` | `pc13v40d`, `m8iemgcw` (ungated); `3zlmp3vn` (gated 2⁻⁶) |
| `std_dense_h16_4gpu_entropy_lr6` | 2⁻⁶ | entropy, 4 GPUs, 6 h | 51667 | `std_dense_h16_lr6_v3_4gpu_entropy_2026-12-06_05-16-25` | `ykvdysy0`, `aomp869g` (ungated); `rtag0aeg` (gated 2⁻⁶) |

- **Configs** (`5474e946` on `ame_gate`): the 2⁻⁷ configs one LR step up; the test pins each
  to its standard config but for the LR.
- **Submitted 12-06 05:17,** as the other runs: the local half with the secrets unset, the
  clones checked (262 and 263 files, no live secret line, the expected `#SBATCH` lines), and
  `sbatch` with the W&B key from stdin.
  - Entropy budget: 49,063 of 100,000 GPU-min used; the run needs about 800.
  - LEM project 649: 678,003 inodes used (soft limit 900,096).
- **Both started at once, 05:17,** h16 on h100a, h12 on r18-1.
- **h16 start check passed at step 180 (05:30),** W&B `u2ps18mb`:
  - dff 4096 and no gate in the logged config; step-0 loss 11.1875, as its references; no
    non-finite loss, no spike; gradient norm at most 0.48 after step 100; 1.439 s/step;
  - it trails 2⁻⁷ this early, as each higher LR has: 6.156 against 5.812 at step 180
    (gated 2⁻⁶, `rtag0aeg`: 5.875);
  - training ends about 08:30, inside the 11:17 limit.
- **h12 start check passed at step 157 (05:33),** W&B `1wz6e9kc` (setup took 5 min):
  - dff 3072 and no gate in the logged config; step-0 loss 11.25, as `pc13v40d` and
    `m8iemgcw`; no non-finite loss, no spike; gradient norm at most 0.31 after step 100;
    3.389 s/step (`pc13v40d` 3.402);
  - nearly level with 2⁻⁷ already: 6.000 against 5.969 at step 157 (gated 2⁻⁶,
    `3zlmp3vn`: 6.000; 2⁻⁸: 5.469);
  - training ends about 09:15, inside the 15:17 limit.
- **How to read them:** if 2⁻⁶ beats 2⁻⁷, the ungated model's best moves up a step and the
  gate's lead shrinks or turns. If 2⁻⁶ is worse or blows up, as both gated 2⁻⁶ runs did, the
  grid closes at 2⁻⁷ and the outcome above stands.
- **Result: 2⁻⁶ is worse at both sizes, so both ungated grids close at 2⁻⁷** and the
  outcome above is final.
  - h12 (`1wz6e9kc`): `final_ce` 3.0713, +0.030 behind 2⁻⁷. No blow-up: one spike at step
    604 (+0.19), gradient norm at most 0.59 after step 100. Behind 2⁻⁷ all the way, +0.10
    over steps 500-999, shrinking to +0.03 at the end. 3.383 s/step.
  - h16 (`u2ps18mb`): `final_ce` 2.8809, +0.086 behind 2⁻⁷; it blew up. Spikes from step
    645, then it diverged: loss 9.5 at step 1399, gradient norm 6.8. It recovered slowly
    (+0.98 behind 2⁻⁷ over steps 1500-1999, +0.23 over 2500-2999).
  - Slurm COMPLETED: 51667 at 08:31 (h100a), 6517059 at 09:06 (r18-1). Entropy budget:
    49,840 of 100,000 GPU-min used.

## Implementation plan

Executed on 2026-11-27; the result is in [As built](#as-built-on-ame_gate).

**Goal:** branch `ame_gate` holds both gates as this file specifies (the
[decisions](#decisions-maciej-2026-11-27) and the proposed defaults of
[open points](#open-points-proposed-defaults) 1–3) and passes every CPU test. Points 4–7 are
for the runs, not for this build. The GPU tests are a later, separate pass
([listed below](#later-the-gpu-pass)). This section is written for the agent that executes it.

**Done when:**
- `ame_gate` holds the build in logical commits.
- In the worktree: the CPU gate has 0 failed and 0 errors, with no more skips than the
  baseline (step 2); the slow CPU tests have 0 failed; `black --check` is clean. The final
  report quotes the pytest summary lines and black's output.
- This file's status says: implemented on `ame_gate` at `<sha>`, CPU-tested (with counts), GPU
  tests pending.
- Nothing is pushed; `ame_main` gained only doc commits; no GPU test or cluster job ran.

**Rules:**
- Never change the session's working directory. Reach `~/code/nano-ame-gate` by absolute path
  and `git -C`. Run pytest and black in a subshell:
  `(cd ~/code/nano-ame-gate && ~/code/nano/.pixi/envs/default/bin/python -m pytest …)`.
- Code goes on `ame_gate`. This file is edited in `~/code/nano` and committed on `ame_main`,
  staging only your own hunks (other sessions edit there), then cherry-picked onto `ame_gate`.
- Do not merge `ame_gate` into `ame_main`. Push nothing.
- No GPU test, no cluster job.
- The decisions are final. If the code contradicts this plan or a decision is missing, ask
  Maciej instead of guessing.
- A failure already in the baseline is not yours: record it here, don't fix it.

### Steps

1. **Set up.** Symlink the gitignored `~/code/nano/data` and `~/code/nano/data_eval` into the
   worktree (they stay untracked) so the slow smoke tests run. Read this file in full, then
   `src/core/ame.py` (`AMEAttention.__init__`, `_init_gate`'s `stem` branch, `forward`,
   `instrumentation`), `src/core/attention.py` (`_AME_OPTIONS`, `_build_ame`),
   `src/core/init_rng.py`, `src/core/trainer.py` (`eval`, `_log_layer_instrumentation`),
   `tests/test_init_rng.py` and the AME tests in `tests/test_training_smoke.py`.
2. **Baseline,** on the untouched tree: the CPU gate from `.github/workflows/tests.yml`
   (`pytest -m "not gpu and not slow and not network"`) and the slow CPU tests
   (`-m "slow and not gpu and not network"`). Record passed, skipped and failed here. Save a
   fingerprint of the h4 AME model at seed 1234 (every parameter, and a forward on fixed ids)
   for the no-regression test (step 8).
3. **Options** in `common.attention.ame`, added to `_AME_OPTIONS` and to `AMEAttention`'s
   keyword-only arguments:
   - `read_gate`: `none` (default) | `elementwise` | `headwise`
   - `output_gate`: `none` (default) | `elementwise`
   - `gate_activation`: unset (default) | `sigmoid` | `silu`. Unset means `sigmoid` when a gate
     is on. Setting it while both gates are `none` is a `ValueError`, as `confidence_init` is
     without `bank_gate: confidence`.
   - An unknown value is a `ValueError` that names the valid set.
4. **Parameters,** built last in `__init__` (after `_init_gate`), so every existing parameter
   keeps its place in the state dict:
   - `read_gate_proj`: `Linear(dmodel → d_att)` elementwise, `Linear(dmodel → q_heads)` headwise.
   - `output_gate_proj`: `Linear(dmodel → dmodel)`.
   - No bias. Build them with `_rng_neutral_linear` and initialize them with SwiGLU's rule,
     `llm_random_weight_init(dmodel, init_scale)` (a truncated normal, std `1/√dmodel`), drawn
     on the CPU from `private_generator("read_gate")` and `private_generator("output_gate")`,
     exactly as the `stem` gate is (no draw on the meta device). No other parameter's init may
     move.
5. **Forward,** with `x` the layer's normalized input:
   `out = attend(q, k, v)`, reshaped to `d_att` → A: elementwise `out ⊙ φ(read_gate_proj(x))`,
   headwise each head's `dhead` channels times its scalar → `o = o_proj(out)` →
   B: `o ⊙ φ(output_gate_proj(x))`. `φ` runs in the compute dtype (as the FF's SiLU) and is cast
   to `out`'s dtype. Unchanged: the kernels (flex and reference), `_mixed_qkv`, the scores,
   `score_matrix`, `attention_diagnostics`, `scores_read_hidden_state`.
6. **Optimizer and accounting.** The gate weights decay like every `Linear` weight: they are not
   in `no_weight_decay_parameters`, not banks (`bank_lr_ratio` does not apply) and not in
   `non_matmul_parameters`, so `src/core/mfu.py` counts them as matmul weights. `extra_repr`
   shows the three options.
7. **Readouts that leave the training graph untouched.** This replaces the design's "on the
   heavy-metric interval":
   - Gate statistics are collected only in eval forwards (`self.training` is `False`), so dynamo
     specializes the train graph without a branch or a graph break. A
     `@torch.compiler.disable` helper accumulates them over the eval batches.
   - They are reset at the start of each `Trainer.eval()` and logged at its end, per AME layer
     and gate: the mean gate, the share below 0.05, for `silu` the share below 0, and for
     headwise A the lowest per-head mean.
   - The hook is duck-typed like `instrumentation()`, so a stack without gates logs nothing and
     pays nothing.
   - The statistics are rank-local on multi-GPU; record that here.
   - If this design hits a blocker, choose another that keeps the training path unchanged and
     record why.
8. **Tests,** in a new `tests/test_ame_gates.py` unless noted:
   - **No regression:** without gate options, the h4 fingerprint matches step 2's bit for bit;
     the default layer equals one with explicit `none` (state-dict keys, parameters, output).
   - **Validation:** every bad value, `output_gate: headwise` and `gate_activation` without a
     gate raise a `ValueError` naming the valid set. The three keys pass `build_attention`
     (`tests/test_attention_registry.py`) and reach every AME layer, including AME layers in a
     `mix`.
   - **Shapes, no bias and init,** per mode: weight std ≈ `0.88/√dmodel` (the truncation),
     `|w| ≤ 2/√dmodel`; a sigmoid gate on unit-RMS input averages ≈ 0.50 at init.
   - **Math** (reference backend, fp32): the output equals a manual computation from the layer's
     own parameters for A elementwise, A headwise, B and A+B, under both activations. Headwise A
     equals elementwise A with `W_A`'s rows tied within each head. B equals `φ(W_B x) ⊙` the
     ungated output with the same parameters.
   - **Score table:** `score_matrix` and `attention_diagnostics` are identical with gates on and
     off; `scores_read_hidden_state` stays `False`.
   - **Training path:** gradients are finite and nonzero for both gate weights. The CPU
     fullgraph compile of the layer (as `tests/test_ame.py` does) works with gates on, in train
     mode. A gated `state_dict` round-trips into a fresh model with identical outputs.
   - **Optimizer and accounting:** the gate weights land in `parameter_groups`' decay group, not
     the bank group; the MFU matmul-parameter count rises by exactly the gate weights.
   - **Init isolation** (`tests/test_init_rng.py`'s `SWITCHES`): read gate elementwise, read
     gate headwise, output gate, and both move only `read_gate_proj`/`output_gate_proj`, and
     the global stream after build is unchanged; `gate_activation` `silu` against `sigmoid`
     (with a gate on) moves no parameter.
   - **Matching:** compose `configs/standard/{ame,dense}_h{12,16,20}.yaml` on the meta device,
     AME with gates and `dff = 32·round((26 − 2k)·H/3)`. Active parameters (a bank counts one
     row per layer) are within ±0.3% of dense, reproducing the [matching](#matching) table.
   - **End to end** (`tests/test_training_smoke.py`, slow): AME with A elementwise + B, and with
     A headwise + `silu`, trains through `main.py` on the CPU: finite losses, a checkpoint
     written, the gate readouts in the log (set the eval interval so an eval runs inside the
     run).
9. **Gate.** Rerun the CPU gate and the slow CPU tests as in step 2, plus
   `~/code/nano/.pixi/envs/default/bin/black --check --extend-exclude='\.ipynb$' .`, and
   compare with the baseline.
10. **Update this file:** the status at the top (implemented on `ame_gate` at `<sha>`,
    CPU-tested with counts, GPU tests pending), what was built, the readout mechanism, and
    anything that departs from this plan. Commit it on `ame_main`, then cherry-pick it onto
    `ame_gate`. End with a report: what was built, test counts before and after, the commits,
    what is left open.

### Later: the GPU pass

Not part of this plan; it runs once the build is in.

- flex against reference with gates: forward and backward, bf16 autocast.
- The compiled training path: no new graph breaks.
- Inductor on the gated layer, forward and backward. The CPU tests run dynamo and AOTAutograd
  only ([As built](#as-built-on-ame_gate)).
- The eval path under `compile_blocks_full`: the readout's graph break, the recompiles it costs
  against the recompile limit, and the eval time.
- FSDP2 and the memory-parallel controller with gates, including the rank-local readout;
  checkpoint resume.
- Step time, MFU and peak memory at h16 for no gate, A, and A+B, matched
  ([open point](#open-points-proposed-defaults) 7).

Scheduled as Stage 0 of [Experiments at h12](#experiments-at-h12).

## Experiments at h12

**Status: Stage 0 passed. Stage 1 finished at 05:48 on 2026-11-28: one win (`Aelem_sig`),
five ties and three losses ([results](#stage-1-the-screen-9-runs)). The
[h16 screen](#the-h16-screen-9-runs-on-4-gpus-maciej-2026-11-28), 9 runs on 4 GPUs each,
finished on 2026-11-29: `Aelem_sig` won again. The five runs that blew up rerun
[at LR 2⁻⁹](#the-blow-ups-rerun-one-lr-step-lower-5-runs-maciej-2026-11-30), submitted on
2026-11-30. All five finished without blowing up, and none beats its control.** Maciej agreed to the plan, with every gate under both activations. Stages 0 and 1 are the brief for the agent that runs them. Stage 2 was
not run: on 2026-12-01 Maciej closed the tests and chose `Aelem_sig` for the standard AME
model ([Outcome](#outcome-maciej-2026-12-01)).

**The question.** At matched active parameters, does a gate beat the ungated AME h12, which
gate does, and under which activation? If Qwen's gains carried over
([Evidence](#evidence-qwens-gated-attention); loss = ln PPL), the expected gaps are:

| Gate | Expected gap |
|---|---|
| A elementwise, sigmoid | −0.045 |
| A headwise, sigmoid | −0.040 |
| A elementwise, SiLU | −0.034 |
| B, sigmoid | −0.002 |

Qwen did not measure B under SiLU.

**Settings, for every run:**
- **Recipe:** `configs/standard/ame_h12.yaml` (AME v4):
  - 4B tokens: 3815 steps of 1,048,576 tokens;
  - LR 2⁻⁸, banks at 4× the LR, bank init σ 1e-4;
  - micro-batch 32 × 16, `mem_parallel_size: 1`, `compile_blocks_full`;
  - its seed and data order, so every run is paired with every other.
- **What changes:** only `common.dff`, set to the matched value, and the gate options. The
  cluster is entropy: `_cluster@_here_: entropy` and `gres: gpu:h100:1`, as
  `configs/ame/h12_1gpu.yaml` sets them.
- **Configs:** one file per run in `configs/ame_gate/`, on `ame_gate`, each a copy of
  `configs/standard/ame_h12.yaml`.
  - W&B project `nano-ame`; tags `ame_gate`, `h12` and the run's arm.
  - Names `gate_h12_<arm>_lr8`.
- **Code:** branch `ame_gate`, never merged into `ame_main`. Submit with `run_exp.py` from the
  worktree, by absolute path in a subshell. The W&B key goes on stdin only.
- **Cluster:** entropy only, as `mstefaniak`, within its own 8-GPU cap, where preempting other
  users is allowed.
  - Every run of one comparison stays on one cluster, hence the control run on entropy.
  - Entropy runs sit level with LEM or up to 0.016 behind: three entropy replicates of a LEM
    AME h12 run paired at +0.0157, +0.0002 and +0.0053 over the last 500 steps (2026-11-10).
    Pairing entropy runs with LEM's `b4jgmwco` would bias against the gates.

### Stage 0: before any run

1. **Sink-mass readout.** `attention_diagnostics` also reports `sink_mass/mean`, the share of
   attention on the learned sink (kv column 0), computed from the id-only scores it already
   forms. It gets a CPU test and is committed on `ame_gate`. This is the readout for Qwen's
   mechanism, the gate doing the sink's job.
2. **GPU tests** in `tests/test_ame_gates.py`, marked `gpu`. Run `pytest -m gpu
   tests/test_ame.py tests/test_ame_gates.py tests/test_memory_parallel.py` on an entropy
   h100a node, from the committed tree (the recipe of `archive/doc_mask_report.md`).
   - flex against the reference kernel, for every gate combination under both activations:
     forward and backward, in fp32 and under bf16 autocast;
   - inductor: the gated layer compiled, forward and backward, against eager;
   - `compile_blocks_full` on a gated h4 stack: no more train-mode graph breaks than without
     gates, and an eval forward still records the readout;
   - the memory-parallel controller (`mem_parallel_size: 1`) with gates: it trains, and the
     gate weights step with the backbone optimizer;
   - FSDP2 on 2 GPUs with gates; checkpoint resume.
3. **Smokes.** A 60-step smoke of every Stage 1 config on entropy, at micro-batch 32: the
   first loss, s/step and peak memory, each against the control. A config that does not fit
   runs at micro-batch 16 × 32 (the same tokens per step), and the change is recorded here.

Record the pytest summary lines and the smoke table here. A failure stops the plan: ask Maciej.

**Stage 0 results (2026-11-27): passed.**
1. **The sink-mass readout:** `e01d9b25` on `ame_gate`, tested against the scores
   `score_matrix` forms (`tests/test_ame.py`).
2. **GPU tests:** job 47279 on h100a, two H100s, from the committed tree `b0badea3`:
   `39 passed, 251 deselected, 1 warning in 123.91s (0:02:03)`. That is the 26 new gate tests of
   the list above and AME's 13 existing GPU tests. One CPU test was added beside them: with the
   gates on, the hand-managed bank path stays bit-identical to the ordinary one
   (`tests/test_memory_parallel.py`).
3. **Smokes:** jobs 47280–47288, 60 steps each at micro-batch 32. Every arm trained to step 59
   and logged its gate readout and the sink mass. All fit at micro-batch 32, so no arm changed
   its micro-batch.

   | Arm | W&B | Step-0 loss | s/step | Against control | Peak GiB | Against control |
   |---|---|---:|---:|---:|---:|---:|
   | `control` | `ngw15i0m` | 11.1875 | 3.468 | | 70.7 | |
   | `Ahead_sig` | `uqbtr814` | 11.2500 | 3.557 | +2.6% | 73.0 | +3.2% |
   | `Ahead_silu` | `6sjtpfc6` | 11.2500 | 3.560 | +2.7% | 72.8 | +2.9% |
   | `Aelem_sig` | `bw5rq6dd` | 11.1875 | 3.543 | +2.2% | 73.0 | +3.2% |
   | `Aelem_silu` | `yb922zef` | 11.2500 | 3.580 | +3.2% | 73.0 | +3.2% |
   | `B_sig` | `5g8danh8` | 11.1875 | 3.530 | +1.8% | 73.0 | +3.2% |
   | `B_silu` | `0yntp96b` | 11.1875 | 3.528 | +1.7% | 73.0 | +3.2% |
   | `AelemB_sig` | `ig5m8umj` | 11.1875 | 3.601 | +3.9% | 73.9 | +4.5% |
   | `AelemB_silu` | `4vka4xed` | 11.1875 | 3.636 | +4.8% | 74.1 | +4.8% |

   The step-0 losses sit at ln V + 0.36 to 0.42, as for any fresh model here (bf16 rounds them
   to steps of 1/16). s/step is the median from step 10 on.

**On entropy, two changes to the usual setup:**
- `$HOME` was at its 120G quota, 86G of it the cemetery, so a new clone could not be written.
  The rattler download cache (`~/.cache/rattler`, 7.6G) was deleted to make room; no checkpoint
  and no log was touched.
- The final checkpoints go to `/storage_nvme_3/mstefaniak/ame_gate_h12/<arm>`, not into the
  cemetery: at about 13 GB each they would not fit in `$HOME`.

**Stage 1 submitted** on 2026-11-27 at 19:13: jobs 47294 (`control`) to 47302 (`AelemB_silu`), in
the table's order. The cemetery branches are `gate_h12_<arm>_lr8_2026-11-27_19-0*`, with code
`b0badea3`.

### Stage 1: the screen, 9 runs

| # | Arm | `read_gate` | `output_gate` | `gate_activation` | k | `dff` |
|---|---|---|---|---|---|---|
| 0 | `control` | `none` | `none` | unset | 0 | 3328 |
| 1 | `Ahead_sig` | `headwise` | `none` | `sigmoid` | 0 | 3328 |
| 2 | `Ahead_silu` | `headwise` | `none` | `silu` | 0 | 3328 |
| 3 | `Aelem_sig` | `elementwise` | `none` | `sigmoid` | 1 | 3072 |
| 4 | `Aelem_silu` | `elementwise` | `none` | `silu` | 1 | 3072 |
| 5 | `B_sig` | `none` | `elementwise` | `sigmoid` | 1 | 3072 |
| 6 | `B_silu` | `none` | `elementwise` | `silu` | 1 | 3072 |
| 7 | `AelemB_sig` | `elementwise` | `elementwise` | `sigmoid` | 2 | 2816 |
| 8 | `AelemB_silu` | `elementwise` | `elementwise` | `silu` | 2 | 2816 |

- **Cost:** about 4 h per run on entropy, 38 GPU-h in all. The cap runs 8 at once, then one
  more, about 9 h of wall time. The control goes in the first wave.
- **Supervision** (the long-run rule): check each job about 2 minutes after it starts:
  running, a sane step-0 loss, s/step near its smoke. Check it again only at its expected end,
  when `final_ce` is logged.

**Judging, fixed before the runs:**
- **The measure:** each arm against the control.
  - The paired train-loss gap over the last 500 steps, from `scripts/paired_gap.py` on branch
    `bank_sigma_grid` (`git show bank_sigma_grid:scripts/paired_gap.py`).
  - `final_ce`, which is bf16-quantized: ±0.008 per run.
- **The verdict:** a gap of −0.022 or less is a win, within ±0.022 a tie, +0.022 or more a
  loss. 0.022 is AME h12's band, 3 sd of same-seed runs.
- **Also reported per arm:**
  - s/step and peak memory against the control: a tie that costs time is a loss;
  - the gate readout at the last eval: `mean`, `below_0.05`, `below_0`, `head_mean_min`;
  - attention entropy and sink mass against the control.

**Output:** a results table here, one row per run: W&B id, `final_ce`, the last-500 gap,
s/step, peak memory, verdict. Below it, the readouts and a recommendation from Stage 2's list.
Stop there.

**Stage 1 results (2026-11-28): one win, five ties, three losses.** All nine runs finished,
the last at 05:48 on 11-28, each with `final_ce` in W&B. The gaps and the health numbers come
from `paired_gap.py` (`gaps`, `window_mean`, `health`). s/step is the median over the run; peak
memory is the run's maximum.

| # | Arm | W&B | `final_ce` | Last-500 gap | s/step | Peak GiB | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| 0 | `control` | `pl7uweqs` | 3.1465 | | 3.483 | 70.5 | |
| 1 | `Ahead_sig` | `to1rtqyu` | 3.2197 | +0.0776 | 3.560 (+2.2%) | 73.0 (+3.5%) | loss |
| 2 | `Ahead_silu` | `v1p7ci03` | 3.1924 | +0.0488 | 3.560 (+2.2%) | 73.0 (+3.5%) | loss |
| 3 | `Aelem_sig` | `f61hxi18` | 3.1211 | −0.0287 | 3.540 (+1.7%) | 73.0 (+3.5%) | win |
| 4 | `Aelem_silu` | `n3lhpvy5` | 3.1289 | −0.0177 | 3.540 (+1.7%) | 73.0 (+3.5%) | tie |
| 5 | `B_sig` | `r6f5azgc` | 3.1543 | +0.0062 | 3.560 (+2.2%) | 73.0 (+3.5%) | tie |
| 6 | `B_silu` | `1dtc1vj0` | 3.2168 | +0.0737 | 3.580 (+2.8%) | 73.0 (+3.5%) | loss |
| 7 | `AelemB_sig` | `5kjz5zlw` | 3.1299 | −0.0166 | 3.579 (+2.8%) | 73.9 (+4.8%) | tie |
| 8 | `AelemB_silu` | `368693is` | 3.1602 | +0.0152 | 3.589 (+3.0%) | 73.9 (+4.8%) | tie |

- **The verdict column is the ±0.022 band.** The rules above also make a tie that costs time a
  loss. Every gated arm is 1.7–3.0% slower per step, so by that rule the five ties are losses
  too, and `Aelem_sig` is the one arm left standing.
- **`final_ce` agrees** with every gap, within its ±0.008.
- **Sigmoid beat SiLU in both pairs that trained cleanly:** by 0.011 at A (`Aelem_sig` against
  `Aelem_silu`), inside the band and equal to Qwen's gap, and by 0.032 at A+B, outside it. At B
  the SiLU arm blew up; at A headwise both arms did.
- **B added nothing:** `B_sig` alone is a tie at +0.006 (Qwen: −0.002), and `AelemB_sig` is
  0.012 behind `Aelem_sig`.
- **A fell short of Qwen's gains:** −0.029 against the expected −0.045 under sigmoid, and
  −0.018 against −0.034 under SiLU.

**The three losses are blow-ups, not steady deficits.** Each arm led the control until it blew
up, and none caught up by the end:

| Arm | Gap before | Blow-up | Worst gap | Last-500 gap |
|---|---:|---|---:|---:|
| `Ahead_sig` | −0.05 (steps 300–440) | steps 442–650; grad norm 8.2 at step 465, where the control's 99th percentile is 0.27 | +6.05 at step 466 | +0.078 |
| `Ahead_silu` | −0.51 (steps 50–65) | steps 72–92 | +2.75 at step 89 | +0.049 |
| `B_silu` | −0.47 (steps 50–65) | steps 68–85 | +1.38 at step 82 | +0.074 |

- Both SiLU blow-ups came 30–55 steps after the LR peaked (warmup ends at step 38), so before
  step 100, where the spike rule starts counting. The spike counts below therefore show only
  `Ahead_silu`'s tail (steps 101–105) and nothing for `B_silu`. The 4-of-9 summary put
  `Ahead_silu`'s jump at steps 101–108; that was the tail.
- All four SiLU arms start fast: 0.4–0.8 ahead of the control over steps 20–60. The two that
  did not blow up gave most of it back: `Aelem_silu` ends 0.018 ahead, and `AelemB_silu` falls
  behind from about step 1500.
- Headwise and elementwise A have the same init, LR and weight decay. They differ only in the
  width of `read_gate_proj`: 12 against 768. With one seed each, it is not known whether every
  headwise run blows up.

The gap to `control` by window of steps:

| Arm | 0–100 | 100–250 | 250–500 | 500–1000 | 1000–1500 | 1500–2000 | 2000–2500 | 2500–3000 | 3000–3315 | last 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ahead_sig` | −0.063 | −0.061 | +0.380 | +0.414 | +0.162 | +0.116 | +0.095 | +0.085 | +0.080 | +0.078 |
| `Ahead_silu` | −0.007 | +0.550 | +0.285 | +0.141 | +0.090 | +0.069 | +0.059 | +0.054 | +0.051 | +0.049 |
| `Aelem_sig` | −0.135 | −0.163 | −0.107 | −0.059 | −0.038 | −0.032 | −0.030 | −0.029 | −0.028 | −0.029 |
| `Aelem_silu` | −0.525 | −0.327 | −0.162 | −0.076 | −0.043 | −0.029 | −0.022 | −0.019 | −0.018 | −0.018 |
| `B_sig` | +0.097 | +0.003 | −0.023 | −0.008 | +0.002 | +0.005 | +0.006 | +0.007 | +0.006 | +0.006 |
| `B_silu` | −0.168 | +0.177 | +0.147 | +0.115 | +0.095 | +0.086 | +0.080 | +0.077 | +0.074 | +0.074 |
| `AelemB_sig` | +0.021 | −0.025 | −0.046 | −0.030 | −0.021 | −0.019 | −0.018 | −0.017 | −0.017 | −0.017 |
| `AelemB_silu` | −0.461 | −0.300 | −0.119 | −0.032 | −0.002 | +0.008 | +0.012 | +0.014 | +0.015 | +0.015 |

`Aelem_sig` led the whole way without a spike. Its lead fell from 0.16 early to a steady 0.03
from step 1500 on.

**Readouts at the last eval**, each the mean over the 12 layers:
- `head_mean_min` is the lowest head's mean gate, the minimum over the layers.
- Entropy and sink mass come from the last heavy-metric step.
- Loss spikes are steps after step 100 that sit more than 0.1 above the median of the 50 steps
  before them.
- `below_0` is logged only under SiLU: a sigmoid gate cannot go below 0.

| Arm | Attention entropy (norm.) | Sink mass | A mean | A below 0.05 | A below 0 | A `head_mean_min` | B mean | B below 0.05 | B below 0 | Loss spikes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `control` | 0.534 | 0.181 | | | | | | | | 0 |
| `Ahead_sig` | 0.510 | 0.176 | 0.467 | 0.016 | | 0.067 | | | | 62 |
| `Ahead_silu` | 0.546 | 0.134 | 0.591 | 0.469 | 0.440 | −0.246 | | | | 5 |
| `Aelem_sig` | 0.531 | 0.127 | 0.335 | 0.127 | | | | | | 0 |
| `Aelem_silu` | 0.557 | 0.112 | 0.465 | 0.443 | 0.402 | | | | | 0 |
| `B_sig` | 0.520 | 0.174 | | | | | 0.518 | 0.018 | | 0 |
| `B_silu` | 0.528 | 0.164 | | | | | 0.791 | 0.327 | 0.293 | 0 |
| `AelemB_sig` | 0.550 | 0.116 | 0.351 | 0.136 | | | 0.622 | 0.013 | | 0 |
| `AelemB_silu` | 0.566 | 0.123 | 0.403 | 0.464 | 0.424 | | 1.035 | 0.279 | 0.252 | 0 |

- **A takes over part of the sink's job; B does not.** Every elementwise A arm cut the sink's
  share of attention from 0.18 to 0.11–0.13, and so did headwise SiLU (0.13). B alone left it
  at 0.16–0.17, and headwise sigmoid at 0.18. This is Qwen's mechanism, and it shows only at A.
- **Sigmoid A is sparse; sigmoid B is not.** A's mean is 0.34–0.35, with 13–14% of its values
  below 0.05. B's mean is 0.52–0.62, with 1–2% below 0.05.
- **Under SiLU, 40–44% of A's values and 25–29% of B's are below 0.** SiLU's B has a mean of
  0.79–1.04: it rescales the output more than it gates it.

**Recommendation for Stage 2**, item by item from the list below:

| Stage 2 item | Its condition | Holds? | Recommended |
|---|---|---|---|
| A second seed of the winner and the control | the winner's gap between 0.022 and 0.044 | yes: 0.029 | **yes, 2 runs** |
| The winner at LR 2⁻⁷ | A wins | yes | **yes, 1 run** |
| The winner at h16 | A wins | yes | done by the h16 screen: a win at −0.035 |
| 3 more seeds each of sigmoid and SiLU at A | they tie at A | yes: 0.011 apart | optional, 6 runs |
| A headwise with the sink off, sigmoid and SiLU | A wins | yes | no: headwise blew up under both activations at h12 and only tied at h16 |
| A headwise + B, both activations | none | | no: headwise only ties at best, and SiLU B blew up at both sizes |
| The open init | A ties | no | no |
| Mixed activations | each gate prefers a different activation | no: both prefer sigmoid | no |
| AME against dense, gates on both | none; needs code | | not now |

- **The recommended runs**, at h12 on entropy and paired as in Stage 1:
  1. `Aelem_sig` and `control` with a second seed: whether the win holds;
  2. `Aelem_sig` at LR 2⁻⁷, against the 2⁻⁸ control: whether the gate moves AME's best LR.
- **Cost:** about 12 GPU-h, one wave. Entropy's h100 budget has 962 GPU-h left after the h16
  screen (2026-11-29).
- **The SiLU seeds are optional.** Sigmoid leads in every clean pair at both sizes, and SiLU
  blew up in two of its four arms at each size. Run them only if SiLU at A still matters.
- **The [h16 screen](#the-h16-screen-9-runs-on-4-gpus-maciej-2026-11-28)** agrees:
  `Aelem_sig` wins at h16 too (−0.035), and SiLU on B blew up again. Neither headwise arm blew
  up there.

### The h16 screen: 9 runs on 4 GPUs (Maciej, 2026-11-28)

Asked by Maciej on 2026-11-28, while Stage 1 was running: Stage 1's nine arms at h16, at
h16's own LR and token budget, on 4 GPUs per run, on entropy.

- **Recipe:** `configs/standard/ame_h16_4gpu.yaml`, which is `ame_h16.yaml` (AME v4) on 4 GPUs:
  - 8B tokens: 7630 steps of 1,048,576 tokens;
  - LR 2⁻⁸ (AME h16's best n), banks at 4× the LR, bank init σ 1e-4;
  - micro-batch 16 × grad-acc 8 on 4 GPUs;
  - FSDP2 in bf16 mixed precision, with `reshard_after_forward: false`;
  - the banks column-sharded over the 4 GPUs (`mem_parallel_size: 4`).
- **What changes:** as in Stage 1, only `common.dff` and the gate options. The matched `dff`
  is 4448, 4096 and 3744 for k = 0, 1 and 2.
- **Configs:** `configs/ame_gate/h16_<arm>.yaml` (`89e00ed1` on `ame_gate`), with run names
  `gate_h16_<arm>_lr8` and tag `4gpu`.
  - Composed against the standard config, they differ only in the cluster keys, `dff`, the
    gates, names, tags and the checkpoint path.
  - The final checkpoints, about 23 GB each, go to `/storage_nvme_3/mstefaniak/ame_gate_h16/<arm>`.
- **Submitted** on 2026-11-28 at 01:52: jobs 47392 (`control`) to 47400 (`AelemB_silu`), in
  Stage 1's order, from the cemetery branches `gate_h16_<arm>_lr8_2026-11-28_01-*`.
- **Ran** one at a time, back to back, from 05:46 on 11-28 to 18:02 on 11-29, because other
  users' jobs held h100a's other 4 GPUs. The results are at the end of this section.
- **Cost:** about 4 h per run, so about 150 GPU-h for the nine. That is from about 1,128
  GPU-h left under entropy's lifetime cap of 100,000 GPU-minutes.
  - The standard twin `8etlkkts` took 4.20 h on LEM, and LEM's H100s ran AME h12 about 10%
    slower than entropy's.
  - Our 8-GPU cap fits two such runs at once, and only after the h12 runs end. With other
    users' jobs on h100a, expect one or two at a time.
- **Readouts:** with the banks sharded, attention entropy and sink mass are not logged. The
  gate readout is logged; Stage 0 tested it under FSDP2.
- **Not tested before the runs:** the gates together with column-sharded banks.
  - The controller replaces only the `q_bank`/`k_bank` embeddings.
  - Each rank gathers whole bank rows for its own batch, so the gates see what they see on
    one GPU.
  - Checked at `Ahead_sig`'s start: it trains with a finite loss, and its step-100 eval logged
    the read gate for all 16 layers (mean 0.73).
- **Judging:** as in Stage 1, against this screen's own control. The ±0.022 band was measured
  at h12; none is measured at h16
  ([standard_baselines_report.md](standard_baselines_report.md)).

**h16 results (2026-11-29): two wins, four ties, two losses.** All nine runs finished, the
last at 18:02 on 11-29, each at its last step with `final_ce` in W&B, in about 4.0 h each.
Computed as in Stage 1. Runs 3–8 got no start check (the session's job watcher did not fire
while they ran); the numbers below are from their ends.

| # | Arm | W&B | `final_ce` | Last-500 gap | s/step | Peak GiB | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| 0 | `control` | `yp9nytah` | 2.8857 | | 1.761 | 45.8 | |
| 1 | `Ahead_sig` | `hrbsn8bo` | 2.8662 | −0.0206 | 1.790 (+1.6%) | 46.9 (+2.4%) | tie |
| 2 | `Ahead_silu` | `3t9s3g85` | 2.8789 | −0.0064 | 1.794 (+1.8%) | 46.9 (+2.4%) | tie |
| 3 | `Aelem_sig` | `apwaw6a9` | 2.8516 | −0.0347 | 1.779 (+1.0%) | 46.8 (+2.1%) | win |
| 4 | `Aelem_silu` | `fsdq700c` | 2.8721 | −0.0179 | 1.777 (+0.9%) | 46.8 (+2.1%) | tie |
| 5 | `B_sig` | `qjclu1mx` | 2.8887 | +0.0034 | 1.777 (+0.9%) | 46.8 (+2.1%) | tie |
| 6 | `B_silu` | `btcsw2np` | 2.9453 | +0.0578 | 1.779 (+1.0%) | 46.8 (+2.1%) | loss |
| 7 | `AelemB_sig` | `utx33tp9` | 2.8604 | −0.0273 | 1.817 (+3.1%) | 47.8 (+4.4%) | win |
| 8 | `AelemB_silu` | `pnmu6ro2` | 2.9395 | +0.0544 | 1.816 (+3.1%) | 47.8 (+4.4%) | loss |

- The control matches its LEM twin `8etlkkts` (2.8848).
- By the time rule, the four ties are losses too: every gated arm is 0.9–3.1% slower per step.

**h12 against h16**, the last-500 gap of each arm against its own control:

| Arm | h12 | h16 | Verdicts |
|---|---:|---:|---|
| `Ahead_sig` | +0.0776, blow-up | −0.0206 | loss → tie |
| `Ahead_silu` | +0.0488, blow-up | −0.0064 | loss → tie |
| `Aelem_sig` | −0.0287 | −0.0347 | win at both |
| `Aelem_silu` | −0.0177 | −0.0179 | tie at both |
| `B_sig` | +0.0062 | +0.0034 | tie at both |
| `B_silu` | +0.0737, blow-up | +0.0578, blow-up | loss at both |
| `AelemB_sig` | −0.0166 | −0.0273 | tie → win |
| `AelemB_silu` | +0.0152 | +0.0544, blow-up | tie → loss |

- **`Aelem_sig` wins at both sizes,** by more at h16, for 1.0% more time per step. This is
  Stage 2's "winner at h16" run, already done.
- **`AelemB_sig` also wins at h16,** but it is 0.007 behind `Aelem_sig` and 2% slower: B still
  adds nothing.
- **SiLU on B blew up in all three arms that have it,** `B_silu` at both sizes and `AelemB_silu`
  at h16. Each was 0.5–0.9 ahead of its control just before.
- **Neither headwise arm blew up at h16:** both tie. One seed per size cannot say how often
  headwise blows up.
- **Sigmoid beat SiLU at A again,** by 0.017 (0.011 at h12), inside the band both times.

The two h16 blow-ups, against the control's late grad norm (99th percentile 0.25 after step
100):

| Arm | Gap before (steps 50–65) | Blow-up | Worst gap | Largest grad norm | Last-500 gap |
|---|---:|---|---:|---:|---:|
| `B_silu` | −0.70 | steps 62–79 | +1.91 at step 76 | 5.95 at step 76 | +0.058 |
| `AelemB_silu` | −0.90 | steps 72–87 | +2.56 at step 84 | 8.11 at step 83 | +0.054 |

The other spikes are small:
- `B_sig`'s four (steps 554–560) sit 0.06–0.09 above the control.
- `Ahead_silu`'s one (step 6240) hit the control too: a gap of 0.0.
- `AelemB_silu`'s four (steps 101–104) are its blow-up's tail.

The gap to `control` by window of steps:

| Arm | 0–100 | 100–250 | 250–500 | 500–1000 | 1000–2000 | 2000–3000 | 3000–4000 | 4000–5000 | 5000–6000 | 6000–7130 | last 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ahead_sig` | +0.011 | +0.021 | −0.005 | −0.022 | −0.026 | −0.024 | −0.022 | −0.021 | −0.021 | −0.021 | −0.021 |
| `Ahead_silu` | −0.464 | −0.378 | −0.200 | −0.090 | −0.038 | −0.018 | −0.010 | −0.007 | −0.006 | −0.006 | −0.006 |
| `Aelem_sig` | +0.107 | +0.006 | −0.038 | −0.047 | −0.038 | −0.036 | −0.035 | −0.033 | −0.035 | −0.035 | −0.035 |
| `Aelem_silu` | −0.383 | −0.376 | −0.203 | −0.093 | −0.045 | −0.026 | −0.020 | −0.017 | −0.017 | −0.017 | −0.018 |
| `B_sig` | −0.077 | −0.106 | −0.057 | −0.010 | +0.000 | +0.004 | +0.004 | +0.004 | +0.004 | +0.004 | +0.003 |
| `B_silu` | −0.237 | +0.055 | +0.108 | +0.112 | +0.086 | +0.072 | +0.065 | +0.063 | +0.061 | +0.059 | +0.058 |
| `AelemB_sig` | −0.269 | −0.290 | −0.170 | −0.087 | −0.050 | −0.036 | −0.032 | −0.029 | −0.028 | −0.027 | −0.027 |
| `AelemB_silu` | −0.256 | +0.141 | +0.051 | +0.108 | +0.106 | +0.078 | +0.065 | +0.060 | +0.057 | +0.056 | +0.054 |

**Readouts at the last eval**, each the mean over the 16 layers. With the banks sharded, there
is no attention entropy or sink mass.

| Arm | A mean | A below 0.05 | A below 0 | A `head_mean_min` | B mean | B below 0.05 | B below 0 | Loss spikes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `control` | | | | | | | | 0 |
| `Ahead_sig` | 0.389 | 0.031 | | 0.066 | | | | 0 |
| `Ahead_silu` | 0.456 | 0.400 | 0.354 | −0.184 | | | | 1 |
| `Aelem_sig` | 0.234 | 0.225 | | | | | | 0 |
| `Aelem_silu` | 0.295 | 0.477 | 0.420 | | | | | 0 |
| `B_sig` | | | | | 0.422 | 0.022 | | 4 |
| `B_silu` | | | | | 0.506 | 0.342 | 0.289 | 0 |
| `AelemB_sig` | 0.242 | 0.218 | | | 0.605 | 0.010 | | 0 |
| `AelemB_silu` | 0.252 | 0.521 | 0.467 | | 0.776 | 0.298 | 0.265 | 4 |

- **Sigmoid A is sparser at h16:** a mean of 0.23–0.24, with 22% of values below 0.05, against
  0.34–0.35 and 13–14% at h12.
- Sigmoid B is again not sparse: a mean of 0.42–0.61, with 1–2% below 0.05.

### The blow-ups rerun one LR step lower: 5 runs (Maciej, 2026-11-30)

Asked by Maciej on 2026-11-30: every run that blew up at LR 2⁻⁸, at either size, reruns one
LR step lower. Nothing else changes: same cluster and GPUs, same seed, data order, steps and
schedule.

**Result (all five done 2026-11-30): the lower LR removed every blow-up, and no rerun beats its
control.** The four SiLU runs end where their blown-up runs ended, within 0.011, so the
blow-ups were not what cost them. Only `Ahead_sig` at h12 gained from the lower LR (−0.059),
and only up to a tie. The gaps are the last-500 paired gaps against the size's 2⁻⁸ control.

| Job | Run | GPUs | Gap at 2⁻⁸ | Blow-up at 2⁻⁸ | Gap at 2⁻⁹ | Blow-up at 2⁻⁹ | Verdict at 2⁻⁹ |
|---|---|---:|---:|---|---:|---|---|
| 48574 | `gate_h12_Ahead_sig_lr9` | 1 | +0.0776 | steps 442–650 | +0.0184 | none | tie, so a loss by the time rule |
| 48576 | `gate_h12_Ahead_silu_lr9` | 1 | +0.0488 | steps 72–92 | +0.0386 | none | loss |
| 48577 | `gate_h12_B_silu_lr9` | 1 | +0.0737 | steps 68–85 | +0.0734 | none | loss |
| 48573 | `gate_h16_B_silu_lr9` | 4 | +0.0578 | steps 62–79 | +0.0571 | none; a +0.22 bump at steps 45–47 | loss |
| 48575 | `gate_h16_AelemB_silu_lr9` | 4 | +0.0544 | steps 72–87 | +0.0535 | none | loss |

- **Configs:** `configs/ame_gate/<size>_<arm>_lr9.yaml` (`757b04f6` on `ame_gate`), copies of
  the screen's files.
  - Composed, each differs from its standard recipe as the screen's file does, plus
    `trainer.learning_rate` 8 → 9.
  - The banks stay at 4× the LR, so at 2⁻⁷.
  - The final checkpoints go to `<arm>_lr9`, so the 2⁻⁸ ones stay.
- **Submitted** on 2026-11-30 at 01:04: jobs 48573–48577, from the cemetery branches
  `gate_<size>_<arm>_lr9_2026-11-30_01-0*`. 4-GPU and 1-GPU runs alternate in the queue, so
  that together they fill the five GPUs our QOS can preempt (lukaskoz's). The other three
  GPUs on h100a (m1kush's and pzal's jobs) cannot be preempted.
- **Cost:** about 44 GPU-h (3 × 4 at h12, 2 × 16 at h16), from 962 left. On five GPUs, about
  12 h for all five.
- **Judging:** two comparisons per run.
  - Against the screen's 2⁻⁸ control of its size (`pl7uweqs` at h12, `yp9nytah` at h16),
    each size's tuned baseline: a win means beating AME at its best LR.
  - Against the arm's own 2⁻⁸ run: whether the blow-up is gone.
  - Blow-ups before step 100 are found by the early-rise check (steps 12–100, a loss more
    than 0.1 above the median of the previous 10 steps), which the spike rule misses.
- **Not rerun:** the three runs of these arms that trained cleanly at 2⁻⁸ (`Ahead_sig` and
  `Ahead_silu` at h16, `AelemB_silu` at h12).
- **Ran:** the three h12 runs started between 01:06 and 01:59 and took about 4.0 h each; the
  last finished at 05:59. The two h16 runs waited for 4 free GPUs, behind a higher-priority
  4-GPU job of another user, then ran one after the other: `B_silu` from 14:09 to 18:11,
  `AelemB_silu` from 18:11 to 22:19.

**h12 results (2026-11-30): no blow-ups, no wins.** The three h12 runs finished at their last
step with `final_ce` in W&B. The numbers are computed as in Stage 1, plus the gap to each arm's
own 2⁻⁸ run.

| Arm | W&B | `final_ce` | Last-500 gap to `control` | To its own 2⁻⁸ run | s/step | Verdict |
|---|---|---:|---:|---:|---:|---|
| `control`, 2⁻⁸ | `pl7uweqs` | 3.1465 | | | 3.483 | |
| `Ahead_sig` | `4tapp9cq` | 3.1680 | +0.0184 | −0.0592 | 3.588 (+3.0%) | tie, so a loss by the time rule |
| `Ahead_silu` | `wocvbgad` | 3.1846 | +0.0386 | −0.0102 | 3.560 (+2.2%) | loss |
| `B_silu` | `fer8n66g` | 3.2197 | +0.0734 | −0.0003 | 3.523 (+1.2%) | loss |

- **The lower LR removed every blow-up.** None of the three runs had an early rise (steps
  12–100) or a spike after step 100. At 2⁻⁸ they had 62, 5 and 0 spikes plus the blow-ups.
  Peak memory is 73.0 GiB for each (+3.5%), as at 2⁻⁸.
- **No arm beats AME at its tuned LR.** `Ahead_sig` lost 0.059 to its blow-up. Without it, the
  arm ties, but on the losing side, and its gap still grows at the end: +0.010, +0.015 and
  +0.018 over the last three windows.
- **The SiLU arms lose without blowing up.** `B_silu` ends where its blown-up run ended
  (−0.0003). `Ahead_silu` ends 0.010 better, inside the band. The blow-ups are not what
  costs SiLU.
- **All three start fast,** 0.55–0.62 ahead of the 2⁻⁸ control over steps 20–60. The lead is
  gone by step 604 (`B_silu`), 1253 (`Ahead_silu`) and 1935 (`Ahead_sig`). At 2⁻⁸ only the
  SiLU arms started fast, so the lower LR explains part of it. No 2⁻⁹ control was run.
- **Stage 2's recommendation stands.** Headwise A still only ties at best, and SiLU on B loses
  with or without a blow-up.

The gap to `control` by window of steps:

| Arm | 0–100 | 100–250 | 250–500 | 500–1000 | 1000–1500 | 1500–2000 | 2000–2500 | 2500–3000 | 3000–3315 | last 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ahead_sig` | −0.381 | −0.245 | −0.119 | −0.041 | −0.013 | −0.002 | +0.004 | +0.010 | +0.015 | +0.018 |
| `Ahead_silu` | −0.451 | −0.311 | −0.133 | −0.041 | −0.002 | +0.013 | +0.022 | +0.030 | +0.036 | +0.039 |
| `B_silu` | −0.397 | −0.202 | −0.065 | +0.013 | +0.042 | +0.053 | +0.060 | +0.066 | +0.070 | +0.073 |

The gap to the arm's own 2⁻⁸ run, the same windows:

| Arm | 0–100 | 100–250 | 250–500 | 500–1000 | 1000–1500 | 1500–2000 | 2000–2500 | 2500–3000 | 3000–3315 | last 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ahead_sig` | −0.317 | −0.184 | −0.499 | −0.455 | −0.174 | −0.119 | −0.091 | −0.074 | −0.065 | −0.059 |
| `Ahead_silu` | −0.445 | −0.861 | −0.418 | −0.182 | −0.092 | −0.056 | −0.037 | −0.024 | −0.016 | −0.010 |
| `B_silu` | −0.230 | −0.379 | −0.212 | −0.102 | −0.053 | −0.033 | −0.020 | −0.010 | −0.004 | −0.000 |

**Readouts at the last eval**, 2⁻⁸ → 2⁻⁹, as in Stage 1's table (`control`: entropy 0.534,
sink mass 0.181):

| Arm | Attention entropy (norm.) | Sink mass | A mean | A below 0.05 | A below 0 | A `head_mean_min` | B mean | B below 0.05 | B below 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ahead_sig` | 0.510 → 0.515 | 0.176 → 0.122 | 0.467 → 0.430 | 0.016 → 0.037 | | 0.067 → 0.170 | | | |
| `Ahead_silu` | 0.546 → 0.544 | 0.134 → 0.130 | 0.591 → 0.850 | 0.469 → 0.372 | 0.440 → 0.343 | −0.246 → −0.068 | | | |
| `B_silu` | 0.528 → 0.518 | 0.164 → 0.191 | | | | | 0.791 → 1.050 | 0.327 → 0.329 | 0.293 → 0.303 |

- **Trained cleanly, headwise sigmoid takes over part of the sink's job too:** sink mass 0.122,
  inside elementwise A's 0.11–0.13. Stage 1's 0.18 for headwise sigmoid came from its blown-up
  run. The loss still does not improve.
- **SiLU's B rescales even more at 2⁻⁹:** a mean of 1.05, against 0.79 at 2⁻⁸. The sink keeps
  its share, 0.19.

**h16 results (2026-11-30): no blow-ups, no wins.** Both runs finished at their last step with
`final_ce` in W&B, in 4.0 h (`B_silu`) and 4.1 h (`AelemB_silu`). Computed as at h12.

| Arm | W&B | `final_ce` | Last-500 gap to `control` | To its own 2⁻⁸ run | s/step | Peak GiB | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `control`, 2⁻⁸ | `yp9nytah` | 2.8857 | | | 1.761 | 45.8 | |
| `B_silu` | `9bwy5oaa` | 2.9453 | +0.0571 | −0.0006 | 1.777 (+0.9%) | 46.8 (+2.1%) | loss |
| `AelemB_silu` | `fxrmm486` | 2.9404 | +0.0535 | −0.0010 | 1.814 (+3.0%) | 47.8 (+4.4%) | loss |

- **Neither blew up.** `AelemB_silu` had no early rise and no spike. `B_silu` had one bump at
  steps 45–47: +0.22 above the median of the 10 steps before it, gone by step 49, with a grad
  norm of at most 1.9. Its 2⁻⁸ blow-up reached +1.91, with a grad norm of 6.0. Neither run
  had a spike after step 100; `AelemB_silu`'s four at 2⁻⁸ were its blow-up's tail.
- **Both end where their blown-up runs ended,** within 0.001, as `B_silu` did at h12. SiLU on B
  costs about 0.055 at h16, with or without a blow-up.
- **Both start fast,** 0.88–0.90 ahead of the control over steps 20–60, and fall behind from
  about step 1080.

The gap to `control` by window of steps:

| Arm | 0–100 | 100–250 | 250–500 | 500–1000 | 1000–2000 | 2000–3000 | 3000–4000 | 4000–5000 | 5000–6000 | 6000–7130 | last 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B_silu` | −0.673 | −0.378 | −0.163 | −0.039 | +0.013 | +0.029 | +0.034 | +0.041 | +0.046 | +0.053 | +0.057 |
| `AelemB_silu` | −0.722 | −0.450 | −0.185 | −0.044 | +0.010 | +0.025 | +0.029 | +0.036 | +0.042 | +0.050 | +0.053 |

The gap to the arm's own 2⁻⁸ run, the same windows:

| Arm | 0–100 | 100–250 | 250–500 | 500–1000 | 1000–2000 | 2000–3000 | 3000–4000 | 4000–5000 | 5000–6000 | 6000–7130 | last 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B_silu` | −0.436 | −0.433 | −0.271 | −0.151 | −0.073 | −0.043 | −0.031 | −0.022 | −0.015 | −0.006 | −0.001 |
| `AelemB_silu` | −0.465 | −0.592 | −0.236 | −0.152 | −0.096 | −0.053 | −0.036 | −0.024 | −0.015 | −0.006 | −0.001 |

**Readouts at the last eval**, 2⁻⁸ → 2⁻⁹, each the mean over the 16 layers. With the banks
sharded, there is no attention entropy or sink mass.

| Arm | A mean | A below 0.05 | A below 0 | B mean | B below 0.05 | B below 0 | Loss spikes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B_silu` | | | | 0.506 → 0.807 | 0.342 → 0.306 | 0.289 → 0.272 | 0 → 0 |
| `AelemB_silu` | 0.252 → 0.337 | 0.521 → 0.476 | 0.467 → 0.432 | 0.776 → 1.132 | 0.298 → 0.225 | 0.265 → 0.199 | 4 → 0 |

- SiLU's B rescales more at 2⁻⁹ at h16 too: a mean of 0.81 and 1.13, against 0.51 and 0.78.

### Stage 2: follow-ups, chosen by Maciej after Stage 1

**Not run.** On 2026-12-01 Maciej closed the gate tests and chose `Aelem_sig`
([Outcome](#outcome-maciej-2026-12-01)). The list below records what was proposed.

- **If A wins:**
  - the winner at LR 2⁻⁷ (Qwen trained gated models at an LR where the ungated one diverged);
  - A headwise with the sink off, under sigmoid and SiLU: does the gate take over the sink;
  - a second seed of the winner and the control, if its gap is between 0.022 and 0.044;
  - the winner at h16 (8B tokens, ~15.5 h), against the standard AME h16.
- **If sigmoid and SiLU tie at A:** 3 more seeds of each, 6 runs. Qwen's gap between them,
  0.011, is half the band.
- **A headwise + B**, under both activations.
- **If A ties:** an open init, `W = 0` plus a bias, so the gate starts close to fully open.
  Needs a code change.
- **AME against dense with gates on both:** needs the gates on the dense layer (code).
- **Mixed activations** (A sigmoid, B SiLU): needs one switch per gate (code). Only if the
  screen shows each gate preferring a different activation.
