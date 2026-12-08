# FP8 training: no gain expected at our scale

Tried 2026-11-30 to 12-08 (line 6) with torchao 0.11 float8 on H100s, FSDP2 and
`compile_blocks_full`. Not landed: at the sizes we train (up to ~1.5B, h30) it is slower or
barely faster, and it costs loss. The code was not kept: the `line6-fp8` worktree was deleted
uncommitted, and only its Claude session transcript (`d4794f15`) can rebuild it.

## Why it doesn't pay

FP8 speeds up only the matmuls, about 1.5x at h12 to 1.75x at h24-h30. In exchange, every
converted layer computes an abs-max and a scale and casts its input, weight and gradient
each step. That work grows with tokens x width, while matmul time grows with tokens x width².
At dmodel 768-1920 the casts eat most of the gain: even at h30 they give back ~80% of what
the matmuls save. The LM head, attention scores, norms, the loss and communication don't
get faster at all.

Step time, FP8 tensorwise (the fastest recipe) against bf16, 4 x H100, 200-step runs
(W&B tag `fp8_sweep`):

| H | 12 | 16 | 20 | 24 | 30 |
| --- | --- | --- | --- | --- | --- |
| FP8, bf16 head | +9% | +6% | 0% | -5% | -6% |
| FP8, FP8 head | +9% | +5% | -1% | -7% | -7% |

Peak memory is 13-20% lower. Rowwise scaling was 17-26% slower than bf16; float8
all-gather under FSDP2 never helped.

## It also costs loss

Token-matched h12 runs (`h12_chinchilla` recipe, LR 10, 3.27B tokens):

| run | final_ce |
| --- | --- |
| bf16 (`kiu7rawb`) | 3.106 |
| FP8, bf16 head (`q06iwocw`) | 3.122 |
| FP8, FP8 head (`w2zxsg78`) | 3.419: grad norm climbed from ~8k steps, loss rose in the stable phase |

With the head in bf16 training is stable, but the loss stays ~0.016 behind the whole run,
roughly 10-15% more training to make up. So the best case at our scale, about 5% faster
per step from h24 up, likely costs more in loss than it saves in time.

## When to look again

- Much wider models (dmodel 4096+), where the matmuls dominate the step; published FP8
  gains (1.2-1.5x) are at 8B-70B.
- Blackwell GPUs: MXFP8 scales blocks in hardware, which removes most of the cast work.
- Fixed or delayed scales (as in the modded-nanogpt speedrun), which skip the abs-max passes.

Whatever the setup, keep the LM head in bf16, and check loss with a token-matched run
before trusting a speedup.
