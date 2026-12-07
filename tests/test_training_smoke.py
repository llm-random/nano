"""Tier 2 of the baseline audit, in the form that runs without a cluster.

See documents/notes/archive/main_baseline_audit.md. These drive main.py end to end the way the
README documents a local run -- a tiny model, the dummy dataset in data/, CPU only --
and assert that a checkpoint actually lands on disk.

Unit tests cover the save-type *dispatch*; this covers the part that only a real run
exercises: the training loop, the final-checkpoint branch, and the writers themselves.
It is what caught nothing during the audit precisely because it was run, and it is
cheap insurance against a refactor of Trainer.train() that unit tests would miss.

Marked slow (about 40s each) so CI deselects it, and skipped where the local dataset is
absent -- data/ and data_eval/ are gitignored, so a fresh clone or a git worktree does
not have them.
"""

import os
import re
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not (
            os.path.isdir(os.path.join(REPO_ROOT, "data"))
            and os.path.isdir(os.path.join(REPO_ROOT, "data_eval"))
        ),
        reason="local dummy dataset not present (data/ and data_eval/ are gitignored)",
    ),
]

N_STEPS = 12


def _run(tmp_path, save_type, n_steps=N_STEPS, name="ckpt", extra=()):
    save_path = str(tmp_path / name)
    from conftest import free_port

    environment = {
        **os.environ,
        # own rendezvous port per subprocess: the parent pytest process may have
        # leaked a MASTER_PORT into the environment, and on a shared GPU node a
        # fixed port collides across runs
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(free_port()),
    }
    result = subprocess.run(
        [
            sys.executable,
            "-W",
            "ignore",
            "main.py",
            "--config-path",
            "configs",
            "--config-name",
            "tiny_local",
            "infrastructure.metric_logger.type=stdout",
            f"trainer.n_steps={n_steps}",
            f"trainer.checkpoint.save.type={save_type}",
            f"trainer.checkpoint.save.path={save_path}",
            *extra,
        ],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, (
        f"save.type={save_type} run failed:\n"
        f"{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
    )
    return save_path, result.stdout + result.stderr


def _losses_by_step(output):
    """step -> train loss, parsed from the stdout metric logger."""
    found = {}
    for line in output.splitlines():
        match = re.search(r"step:(\d+) .*train/loss: ([0-9.]+)", line)
        if match:
            found[int(match.group(1))] = match.group(2)
    return found


def test_local_training_writes_a_nano_checkpoint(tmp_path):
    save_path, _ = _run(tmp_path, "nano")
    step_dir = os.path.join(save_path, f"step_{N_STEPS - 1}")
    assert os.path.isdir(step_dir), f"no step_{N_STEPS - 1} directory under {save_path}"
    written = os.listdir(step_dir)
    # On CPU the model lands as a plain torch.save file; on a CUDA node the
    # model is FSDP2-wrapped even at world size 1, so it lands as a dcp shard
    # (__0_0.distcp + .metadata). Both resume correctly -- the resume test
    # proves that -- so both artifact shapes pass here.
    plain = any("model" in name for name in written)
    sharded = any(name.endswith(".distcp") for name in written) and (
        ".metadata" in written
    )
    assert plain or sharded, f"no model checkpoint in either form: {written}"
    assert any(
        "training_state" in name for name in written
    ), f"no training state, so the run could not be resumed: {written}"


def test_training_loop_reports_a_loss_for_every_step(tmp_path):
    """A silent loop that trains nothing would still exit 0 and save a checkpoint."""
    _, output = _run(tmp_path, "nano")
    losses = [
        float(line.split("loss:")[1].split()[0].rstrip(","))
        for line in output.splitlines()
        if "loss:" in line
    ]
    assert len(losses) >= N_STEPS, f"expected >= {N_STEPS} losses, got {len(losses)}"
    assert all(value == value for value in losses), "loss went NaN"
    assert all(value > 0 for value in losses), "loss is not positive"
    # A fresh model's first loss is ~ln(vocab_size) + sigma^2 / 2, sigma being
    # the logits' std at init: about 0.88 here (a 1/sqrt(dmodel) head on a
    # unit-RMS stream), so ln V + 0.39. One batch of 2 x 15 targets moves it by
    # about 0.16 (8 inits x 25 batches, 2026-11-25). A wrong init scale, a vocab
    # mismatch or a head-wiring bug land outside this band before any GPU time
    # is spent. The old band, 0.15 around ln V, held for 14 of those 200 draws:
    # it passed by the luck of one init and failed when the init changed (N6).
    import math

    expected = math.log(50304) + 0.39
    assert abs(losses[0] - expected) < 0.8, (
        f"first loss {losses[0]:.3f} is far from ln(50304) + 0.39 = {expected:.3f}; "
        "suspect init, vocab or head wiring"
    )


def test_an_ame_stack_trains_end_to_end_through_main(tmp_path):
    """AME through the real entry point: config composition, the token-id
    plumbing at every layer, the training loop, and the checkpoint writers.

    The unit tests drive the layer directly, so none of them would catch a
    config key that does not compose or ids that stop reaching layer 3.

    Deliberately *not* asserting the first loss is within 0.15 of ln(vocab), the
    way test_training_loop_reports_a_loss_for_every_step does: one step of this
    config is batch 2 x seq 16 = 30 tokens, and measured over six steps both gqa
    (10.92-11.45) and ame (10.55-11.34) wander by about +-0.5 around it. That
    assertion holds for gqa on the strength of a single lucky batch. The band
    here is wide enough to mean something when it fails.
    """
    import math

    save_path, output = _run(
        tmp_path,
        "nano",
        name="ame",
        extra=[
            "common.attention.type=ame",
            # Every step, so the per-layer instrumentation actually fires inside
            # this run rather than only on the production interval of 100.
            "infrastructure.metric_logger.heavy_metrics_calculation_interval=1",
        ],
    )
    losses = [
        float(line.split("loss:")[1].split()[0].rstrip(","))
        for line in output.splitlines()
        if "loss:" in line
    ]
    assert len(losses) >= N_STEPS, f"expected >= {N_STEPS} losses, got {len(losses)}"
    assert all(value == value for value in losses), "loss went NaN"
    assert all(value > 0 for value in losses), "loss is not positive"
    assert abs(losses[0] - math.log(50304)) < 1.0, (
        f"first loss {losses[0]:.3f} is nowhere near ln(50304)={math.log(50304):.3f}; "
        "suspect bank init, vocab or the token-id plumbing"
    )
    step_dir = os.path.join(save_path, f"step_{N_STEPS - 1}")
    assert os.path.isdir(step_dir), f"no checkpoint under {save_path}"

    # The instrumentation, end to end. The parameter half (alpha_2, tau,
    # horizons) only needs the module; `attention_entropy` additionally needs
    # the trainer to have stashed the micro-batch's ids, which is the one link
    # in that chain no unit test can reach -- a stub supplies _last_input_ids
    # directly, so dropping the stash in calculate_loss breaks nothing until a
    # real run goes looking for it.
    for metric in ("alpha_2/absmean", "tau/mean", "horizon/max"):
        assert metric in output, f"{metric} never reached the metric logger"
    assert "attention_entropy/normalized" in output, (
        "the attention diagnostics never fired: the trainer is not handing the "
        "layer the token ids it needs (Trainer.calculate_loss stashes them)"
    )


def _gated_run(tmp_path, name, options, attention="ame", extra=()):
    """A stack with attention gates (documents/notes/ame_attention_gate.md)
    through main.py, evaluated at steps 5 and 10 so the eval-time gate readout
    fires inside the run: finite losses for every step and the final checkpoint,
    as for the ungated stack. `attention` is the type whose options block takes
    the gates: ame, or gqa for the dense attention."""
    save_path, output = _run(
        tmp_path,
        "nano",
        name=name,
        extra=[
            f"common.attention.type={attention}",
            f"++common.attention.{attention}={options}",
            *extra,
            "trainer.eval_interval=5",
            "trainer.n_eval_steps=2",
        ],
    )
    losses = _losses_by_step(output)
    assert len(losses) >= N_STEPS, f"expected >= {N_STEPS} losses, got {len(losses)}"
    values = [float(v) for v in losses.values()]
    assert all(0 < v < float("inf") for v in values), f"bad losses {values}"
    step_dir = os.path.join(save_path, f"step_{N_STEPS - 1}")
    assert os.path.isdir(step_dir), f"no checkpoint at {step_dir}"
    assert output.count("eval/loss:") == 2, "expected the evals at steps 5 and 10"
    return output


def _gate_readouts(output):
    """`<gate>/<statistic>` -> the values logged for it, one per gated layer and
    eval, from the eval/<layer>/<gate>/<statistic> lines."""
    found = {}
    pattern = (
        r"-> eval/encoder\.blocks\.\d+\.attention_layer\.layer/(\w+/[\w.]+): (\S+)"
    )
    for line in output.splitlines():
        match = re.search(pattern, line)
        if match:
            found.setdefault(match.group(1), []).append(float(match.group(2)))
    return found


def test_an_ame_stack_with_both_attention_gates_trains_end_to_end(tmp_path):
    """A elementwise and B together, the sigmoid default."""
    output = _gated_run(
        tmp_path, "ame_gates", "{read_gate: elementwise, output_gate: elementwise}"
    )
    readouts = _gate_readouts(output)
    assert set(readouts) == {
        "read_gate/mean",
        "read_gate/below_0.05",
        "output_gate/mean",
        "output_gate/below_0.05",
    }, "the gate readout never reached the metric logger"
    for key, values in readouts.items():
        assert len(values) == 4 * 2, f"{key}: 4 AME layers x 2 evals, got {values}"
        assert all(0.0 <= v <= 1.0 for v in values), f"{key} out of [0, 1]: {values}"


def test_an_ame_stack_with_a_headwise_silu_read_gate_trains_end_to_end(tmp_path):
    output = _gated_run(
        tmp_path, "ame_gate_headwise", "{read_gate: headwise, gate_activation: silu}"
    )
    readouts = _gate_readouts(output)
    assert set(readouts) == {
        "read_gate/mean",
        "read_gate/below_0.05",
        "read_gate/below_0",
        "read_gate/head_mean_min",
    }, "the gate readout never reached the metric logger"
    for key, values in readouts.items():
        assert len(values) == 4 * 2, f"{key}: 4 AME layers x 2 evals, got {values}"
        assert all(v == v and abs(v) < float("inf") for v in values), key


def test_a_dense_stack_with_the_aelem_sig_gate_trains_end_to_end(tmp_path):
    """The dense attention with A elementwise under sigmoid, the `Aelem_sig`
    gate (tests/test_dense_gates.py), beside the standard dense model's QK-norm
    and KV shift."""
    output = _gated_run(
        tmp_path,
        "dense_gate",
        "{read_gate: elementwise, gate_activation: sigmoid}",
        attention="gqa",
        extra=["++common.attention.qk_norm=true", "++common.attention.shift=true"],
    )
    readouts = _gate_readouts(output)
    assert set(readouts) == {
        "read_gate/mean",
        "read_gate/below_0.05",
    }, "the gate readout never reached the metric logger"
    for key, values in readouts.items():
        assert len(values) == 4 * 2, f"{key}: 4 dense layers x 2 evals, got {values}"
        assert all(0.0 <= v <= 1.0 for v in values), f"{key} out of [0, 1]: {values}"


def test_a_token_budget_trains_for_the_steps_it_resolves_to(tmp_path):
    """trainer.n_tokens_b through the real entry point. The dumped/composed
    config says tokens and leaves n_steps null; main.run must turn that into
    steps before the scheduler, the loop and the checkpoint name read it. One
    step of tiny_local trains on 2 x (16 - 1) = 30 tokens, so N_STEPS * 30
    tokens is exactly N_STEPS steps."""
    budget = N_STEPS * 30 / 1e9
    save_path, output = _run(
        tmp_path,
        "nano",
        n_steps="null",
        name="tokens",
        extra=[f"trainer.n_tokens_b={budget}"],
    )
    steps = _losses_by_step(output)
    assert max(steps) == N_STEPS - 1, f"trained steps {sorted(steps)}"
    step_dir = os.path.join(save_path, f"step_{N_STEPS - 1}")
    assert os.path.isdir(step_dir), f"no checkpoint at {step_dir}"


def test_a_dense_stack_matching_ame_trains_end_to_end(tmp_path):
    """The dense control with AME's QK-norm and KV shifting, through main.py:
    composition of both switches, the temperature and shift coefficients
    through the optimizer groups, the training loop."""
    _, output = _run(
        tmp_path,
        "nano",
        name="dense_matched",
        extra=["common.attention.qk_norm=true", "common.attention.shift=true"],
    )
    losses = _losses_by_step(output)
    assert len(losses) >= N_STEPS, f"expected >= {N_STEPS} losses, got {len(losses)}"
    values = [float(v) for v in losses.values()]
    assert all(v == v and v > 0 for v in values), f"bad losses {values}"


def test_gradient_accumulation_does_not_change_what_a_step_trains_on(tmp_path):
    """The trainer splits each step's batch into gradient_accumulation_steps
    micro-batches after loading, so a step trains on the same sequences at any
    accumulation (Maciej, 2026-11-26; tests/test_data_order.py covers the GPU
    count). Same seed, same init, same data: the losses agree step for step up to
    float rounding. Had a step's data moved, its loss would be off by about one
    batch's spread, 0.16 on this config."""
    _, whole = _run(tmp_path, "nano", name="accumulate_1")
    _, split = _run(
        tmp_path,
        "nano",
        name="accumulate_2",
        extra=["trainer.gradient_accumulation_steps=2"],
    )
    a, b = _losses_by_step(whole), _losses_by_step(split)
    assert len(a) >= N_STEPS, f"expected >= {N_STEPS} steps, got {sorted(a)}"
    assert sorted(a) == sorted(b), f"steps {sorted(a)} against {sorted(b)}"
    worst = max(abs(float(a[s]) - float(b[s])) for s in a)
    assert worst < 1e-3, (
        f"the losses part by {worst:.2e} between accumulation 1 and 2: the steps "
        "did not train on the same data"
    )


RESUME_STEPS = 20
RESUME_AT = 10


def test_resuming_reproduces_the_uninterrupted_run(tmp_path):
    """A resumed run must continue, not start the data over.

    The datasets reseed in __iter__ and train() takes one batch per step, so a resumed
    run used to get a fresh iterator at batch 0 and re-train on data it had already
    seen, while the step counter carried on from the checkpoint. It failed in the worst
    possible direction: the loss after a resume came out *lower*, because the model was
    being shown examples it had already learned, so it read as a good run rather than a
    broken one. Measured at 10.17 against 12.39 on this config.

    n_steps is held equal across both runs on purpose. warmup_steps and the cosine
    T_max are derived from n_steps, so a shorter first run would train under a
    different learning-rate schedule and the comparison would be meaningless.
    """
    uninterrupted, output_a = _run(
        tmp_path,
        "nano",
        n_steps=RESUME_STEPS,
        name="straight",
        extra=[f"trainer.checkpoint.save.interval={RESUME_AT}"],
    )
    checkpoint = os.path.join(uninterrupted, f"step_{RESUME_AT}")
    assert os.path.isdir(checkpoint), f"no mid-run checkpoint at {checkpoint}"

    _, output_b = _run(
        tmp_path,
        "nano",
        n_steps=RESUME_STEPS,
        name="resumed",
        extra=[
            "trainer.checkpoint.load.type=nano",
            f"trainer.checkpoint.load.path={checkpoint}",
            "trainer.checkpoint.load.training_state_filename="
            "__training_state_filename.pt",
            "trainer.checkpoint.load.only_weights=false",
        ],
    )

    straight = _losses_by_step(output_a)
    resumed = _losses_by_step(output_b)

    compared = [s for s in range(RESUME_AT + 1, RESUME_STEPS) if s in straight]
    assert len(compared) >= 5, f"too few steps to compare: {compared}"
    assert set(compared) <= set(resumed), (
        f"resumed run is missing steps {sorted(set(compared) - set(resumed))} -- "
        "it did not pick up where the checkpoint left off"
    )

    mismatched = {
        s: (straight[s], resumed[s]) for s in compared if straight[s] != resumed[s]
    }
    assert not mismatched, (
        "resumed run diverged from the uninterrupted one "
        f"(step: straight vs resumed): {mismatched}"
    )
