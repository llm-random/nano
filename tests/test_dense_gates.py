"""The attention gates on the dense attention: RoPEAttention, the `gqa` type.

They are AME's gates (one implementation, src/core/attention_gates.py; the spec,
documents/notes/ame_attention_gate.md) on the dense layer's heads' output. A
multiplies the query heads' output by `phi(W_A x)` just before W_O, per channel
(`elementwise`) or per query head (`headwise`); B multiplies W_O's output by
`phi(W_B x)` just before the residual add. `x` is the layer's normalized input,
`phi` sigmoid (the default) or SiLU. The options live in `attention.gqa`:
`read_gate`, `output_gate`, `gate_activation`. `Aelem_sig` -- A elementwise under
sigmoid, Qwen's G1 gate -- is the arm the AME screens chose.

What these tests guard, beyond "the gated layer runs":

- **no regression:** with both gates off the dense model is the pre-gate model bit
  for bit -- its state dict and its forward -- both plain and with the standard
  dense model's QK-norm and KV shift;
- **the math:** each gate against values computed without the gate code, from the
  heads' output of an ungated twin (a forward hook on W_O);
- **GQA:** A gates the query heads, H*d channels, not the kv heads;
- **init isolation:** a gate draws from a generator of its own and moves no other
  parameter, of the layer or of the model;
- **the training graph:** the eval-time readout must not reach it, so the gated
  layer still compiles to one graph in train mode;
- **matching:** the gated dense configs (configs/ame_gate/dense_h*_Aelem_sig*.yaml)
  differ from the standard dense configs only in the FF width, the gate and the
  run's names, and the FF gives up the gate's dmodel^2 per layer: the standard
  dense model's active parameters and training FLOPs, exactly at h12;
- **the LR checks:** the gated AME config on LEM is the standard AME h12 config but
  for the gate and the FF width; the Helios h16 bases train exactly as their LEM or
  entropy twins; and each LR variant (h12 on LEM, h16 on Helios, dense and AME) is its
  base but for the LR. The h16 2^-7 points on entropy are their base but for the LR and
  where the final checkpoint goes, and the dense h16 2^-6 point (the edge rule) is the
  2^-7 one but for the same. The ungated dense configs at the gated model's LRs, and
  their 2^-6 points (the edge rule), are their standard config but for the LR (and, on
  entropy, the cluster and the checkpoint).

Elsewhere: the options through build_attention in tests/test_attention_registry.py;
init isolation in tests/test_init_rng.py (`SWITCHES`); a gated dense stack through
main.py in tests/test_training_smoke.py (slow). AME's side: tests/test_ame_gates.py.
"""

import hashlib
import math
import os

import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

import resolver  # noqa: F401  (registers the eval resolver the configs use)
from src.core.attention import build_attention
from src.core.attention_gates import GATE_ACTIVATIONS, OUTPUT_GATES, READ_GATES
from src.core.mfu import model_flops_per_token
from src.core.model import RoPEAttention, parameter_groups
from src.definitions import check_point, job_gpu_count

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Four query heads over two kv heads: GQA, as in the H family (kv = H/2).
DIMS = dict(dmodel=32, q_heads=4, kv_heads=2, seq_len=10)
SWITCHES = {
    "plain": {},
    "qk_norm_shift": {"qk_norm": True, "shift": True},  # the standard dense model's
}

# Every combination with at least one gate on, under both activations.
GATED = [
    (read_gate, output_gate, activation)
    for read_gate in READ_GATES
    for output_gate in OUTPUT_GATES
    for activation in GATE_ACTIVATIONS
    if (read_gate, output_gate) != ("none", "none")
]


def _ids(combo):
    read_gate, output_gate, activation = combo
    return f"A_{read_gate}-B_{output_gate}-{activation}"


def _layer(seed=0, dims=DIMS, qk_norm=False, shift=False, **options):
    """One gqa layer, built as a model builds it: through build_attention."""
    torch.manual_seed(seed)
    attention = {"type": "gqa", "gqa": options, "qk_norm": qk_norm, "shift": shift}
    return build_attention(0, attention=attention, n_blocks=1, **dims)


def _gated(seed, read_gate, output_gate, activation, **switches):
    return _layer(
        seed,
        read_gate=read_gate,
        output_gate=output_gate,
        gate_activation=activation,
        **switches,
    )


def _batch(batch=2, seed=1, dims=DIMS):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, dims["seq_len"], dims["dmodel"], generator=generator)


def _gate_weights(module):
    return {name: p for name, p in module.named_parameters() if "gate_proj" in name}


def _h4_model(overrides=(), seed=1234, device="cpu"):
    """A dense h4 model built as main.py builds one (torch.manual_seed, then
    instantiate), at test_init_rng.py's size: sequence 16, vocab 96."""
    with initialize_config_dir(
        version_base=None,
        config_dir=os.path.join(REPO_ROOT, "configs", "_model", "h_balanced"),
    ):
        cfg = compose(
            config_name="h4",
            overrides=[
                "common.sequence_length=16",
                "common.vocab_size=96",
                "common.attention.type=gqa",
                *overrides,
            ],
        )
    torch.manual_seed(seed)
    with torch.device(device):
        return instantiate(cfg.model, _convert_="all")


def _dense_layers(model):
    return [m for m in model.modules() if isinstance(m, RoPEAttention)]


def _heads_output(layer, x):
    """The layer's output and its heads' output: what W_O receives, `[B, n, H*d]`,
    captured by a forward hook."""
    captured = []
    handle = layer.o_proj.register_forward_hook(
        lambda module, args, out: captured.append(args[0])
    )
    try:
        out = layer(x)
    finally:
        handle.remove()
    assert len(captured) == 1
    return out, captured[0]


# ---------------------------------------------------------------------------
# The gates, transcribed from the doc's equations around the heads' output `r`
# an ungated twin computed. Naive on purpose, like test_ame_gates.py's
# _spec_forward: it must not share code with src/core/attention_gates.py.


def _spec_gates(layer, x, r):
    phi = {"sigmoid": torch.sigmoid, "silu": F.silu}.get(layer.gate_activation)
    heads, d = layer.q_heads, layer.dhead
    w_o = layer.o_proj.weight  # query head h owns columns h*d .. (h+1)*d - 1
    if layer.read_gate == "headwise":
        # o_i = sum_h g_ih * W_O^h r_i^h
        g = phi(x @ layer.read_gate_proj.weight.T)  # [B, n, H]
        o = sum(
            g[..., h, None]
            * (r[..., h * d : (h + 1) * d] @ w_o[:, h * d : (h + 1) * d].T)
            for h in range(heads)
        )
    else:
        if layer.read_gate == "elementwise":
            # o_i = W_O (g_i (.) r_i)
            r = phi(x @ layer.read_gate_proj.weight.T) * r  # [B, n, H*d]
        o = r @ w_o.T
    if layer.output_gate == "elementwise":
        # x_i' = x_i + g_i^B (.) o_i: the layer returns g^B (.) o
        o = phi(x @ layer.output_gate_proj.weight.T) * o
    return o


# ---------------------------------------------------------------------------
# No regression: with both gates off, the dense model is the model it was before
# the gates reached it.

# The dense h4 model at seed 1234 (test_init_rng.py's build: sequence 16, vocab
# 96) on the tree before any dense gate code: ame_gate at 82743606, 2026-12-01,
# torch 2.7.1. The state dict is a pure function of the seed, so its digest holds
# on any x86 machine. The forward's last bits depend on the CPU kernels torch
# dispatches to: its digest is compared where the CPU capability matches the
# recording's, and elsewhere its sums to 1e-6.
# name -> (overrides, state dict entries, state dict sha256, forward sha256,
#          forward sum, forward |sum|)
BASELINES = {
    "plain": (
        [],
        39,
        "12707c9c3725a62c42914e2e88020d0eaf70f8fd0bed3276e1a90eda6dfa1be2",
        "758b46bfe02d688b632386c864303ddaca7093d4fdfea6f56d9322061bd5e356",
        83.41824479833303,
        2037.4254669908987,
    ),
    "qk_norm_shift": (
        ["++common.attention.qk_norm=true", "++common.attention.shift=true"],
        51,
        "3e886456aa0909f940704cb3d702502d11e4e0c782fed6b803054175f3b6beb7",
        "95ffdaf0565ba1f895b100bb4b04c6c2573189e3b94f1f16743c30c77f43da17",
        51.44054396272986,
        2054.745738710073,
    ),
}
BASELINE_FORWARD_CPU = "AVX2"


def _state_dict_sha256(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        t = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(t.dtype).encode())
        digest.update(str(tuple(t.shape)).encode())
        digest.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return digest.hexdigest()


def _fixed_ids():
    return (torch.arange(2 * 16).reshape(2, 16) * 37 + 11) % 96


@pytest.mark.parametrize("name", BASELINES)
def test_without_gates_the_dense_h4_model_is_the_pre_gate_model_bit_for_bit(name):
    overrides, entries, state_sha, forward_sha, total, absolute = BASELINES[name]
    model = _h4_model(overrides)
    assert len(model.state_dict()) == entries
    assert _state_dict_sha256(model) == state_sha, (
        "the ungated dense h4 model no longer initializes as it did before the "
        "gates: a parameter moved, or the state dict changed its keys or order"
    )
    with torch.no_grad():
        logits = model(_fixed_ids())
    if torch.backends.cpu.get_cpu_capability() == BASELINE_FORWARD_CPU:
        forward = logits.contiguous().view(torch.uint8).numpy().tobytes()
        assert (
            hashlib.sha256(forward).hexdigest() == forward_sha
        ), "the ungated forward is no longer the pre-gate forward bit for bit"
    else:
        assert logits.double().sum().item() == pytest.approx(total, rel=1e-6)
        assert logits.double().abs().sum().item() == pytest.approx(absolute, rel=1e-6)


@pytest.mark.parametrize("switches", SWITCHES.values(), ids=SWITCHES.keys())
def test_the_default_is_both_gates_none_and_adds_nothing(switches):
    default = _layer(seed=3, **switches)
    explicit = _layer(seed=3, read_gate="none", output_gate="none", **switches)
    assert isinstance(default, RoPEAttention)
    assert default.read_gate == explicit.read_gate == "none"
    assert default.output_gate == explicit.output_gate == "none"
    assert default.gate_activation is explicit.gate_activation is None
    assert list(default.state_dict()) == list(explicit.state_dict())
    for name, tensor in default.state_dict().items():
        assert torch.equal(tensor, explicit.state_dict()[name]), name
    assert _gate_weights(default) == {}
    x = _batch()
    assert torch.equal(default(x), explicit(x))


def test_mha_and_mqa_build_without_gates():
    """Only the `gqa` options block reaches the gates; mha and mqa take none."""
    for kind in ("mha", "mqa"):
        torch.manual_seed(0)
        layer = build_attention(0, attention={"type": kind}, n_blocks=1, **DIMS)
        assert (layer.read_gate, layer.output_gate, layer.gate_activation) == (
            "none",
            "none",
            None,
        )
        assert _gate_weights(layer) == {}


# ---------------------------------------------------------------------------
# Options and validation: AME's rules, with `gqa` in the messages.


@pytest.mark.parametrize(
    "options, valid_set",
    [
        ({"read_gate": "elementwize"}, "none, elementwise, headwise"),
        ({"read_gate": "None"}, "none, elementwise, headwise"),
        ({"output_gate": "headwise"}, "none, elementwise"),
        ({"output_gate": "channelwise"}, "none, elementwise"),
        ({"read_gate": "headwise", "gate_activation": "tanh"}, "sigmoid, silu"),
        ({"output_gate": "elementwise", "gate_activation": "none"}, "sigmoid, silu"),
        ({"gate_activation": "sigmoid"}, "read_gate (elementwise, headwise)"),
        ({"gate_activation": "silu"}, "output_gate (elementwise)"),
    ],
    ids=[
        "read_gate_typo",
        "read_gate_yaml_None",
        "output_gate_headwise",
        "output_gate_unknown",
        "activation_unknown",
        "activation_string_none",
        "activation_without_a_gate",
        "silu_without_a_gate",
    ],
)
def test_a_bad_gate_option_is_rejected_with_the_valid_set(options, valid_set):
    with pytest.raises(ValueError) as caught:
        _layer(**options)
    assert valid_set in str(caught.value)
    assert "gqa" in str(caught.value), "the message names the options block"


def test_output_gate_headwise_says_why_it_does_not_exist():
    with pytest.raises(ValueError, match="no heads"):
        _layer(output_gate="headwise")


def test_an_unknown_gqa_option_lists_the_gates():
    with pytest.raises(ValueError, match="unknown attention.gqa options") as caught:
        _layer(read_gates="elementwise")
    for key in ("read_gate", "output_gate", "gate_activation"):
        assert key in str(caught.value), "the error lists the valid options"


@pytest.mark.parametrize(
    "options, activation",
    [
        ({"read_gate": "elementwise"}, "sigmoid"),
        ({"output_gate": "elementwise"}, "sigmoid"),
        ({"read_gate": "headwise", "gate_activation": "silu"}, "silu"),
        ({"read_gate": "elementwise", "gate_activation": "sigmoid"}, "sigmoid"),
        ({}, None),
    ],
)
def test_an_unset_activation_is_sigmoid_once_a_gate_is_on(options, activation):
    assert _layer(**options).gate_activation == activation


def test_extra_repr_shows_the_three_options():
    text = repr(_layer(read_gate="elementwise", gate_activation="sigmoid"))
    assert "read_gate=elementwise, output_gate=none, gate_activation=sigmoid" in text


def test_a_gated_layer_without_an_init_scale_is_refused():
    """The gate weights are drawn by the SwiGLU rule, which needs init_scale; a
    RoPEAttention built by hand without one must not get a gate silently."""
    torch.manual_seed(0)
    template = build_attention(0, attention={"type": "gqa"}, n_blocks=1, **DIMS)
    linear = lambda module: (lambda: module)  # noqa: E731
    with pytest.raises(ValueError, match="init_scale"):
        RoPEAttention(
            q_proj_fn=linear(template.q_proj),
            k_proj_fn=linear(template.k_proj),
            v_proj_fn=linear(template.v_proj),
            o_proj_fn=linear(template.o_proj),
            dmodel=DIMS["dmodel"],
            q_heads=DIMS["q_heads"],
            kv_heads=DIMS["kv_heads"],
            seq_len=DIMS["seq_len"],
            rope_base=10000,
            rope_scale_freqs=False,
            read_gate="elementwise",
        )


# ---------------------------------------------------------------------------
# Shapes, no bias, and the init: SwiGLU's gate rule, a truncated normal of std
# 1/sqrt(dmodel) cut at 2 std, whose actual std is 0.8796/sqrt(dmodel).

TRUNCATED_STD = 0.8796  # std of N(0, 1) truncated to [-2, 2]
# d_head 64, as in the H family; four query heads over two kv heads.
WIDE = dict(dmodel=256, q_heads=4, kv_heads=2, seq_len=10)


@pytest.mark.parametrize(
    "options, name, rows, tolerance",
    [
        # A gates the query heads' output: 4 heads x 64 = 256 channels, not the
        # 2 x 64 the kv heads hold.
        ({"read_gate": "elementwise"}, "read_gate_proj", 256, 0.03),
        ({"read_gate": "headwise"}, "read_gate_proj", 4, 0.08),
        ({"output_gate": "elementwise"}, "output_gate_proj", 256, 0.03),
    ],
    ids=["A_elementwise", "A_headwise", "B"],
)
def test_each_gate_has_its_shape_no_bias_and_the_swiglu_init(
    options, name, rows, tolerance
):
    layer = _layer(dims=WIDE, **options)
    assert layer.dhead == 64 and layer.kv_heads == 2
    linear = getattr(layer, name)
    assert isinstance(linear, torch.nn.Linear)
    assert linear.bias is None
    assert linear.weight.shape == (rows, WIDE["dmodel"])
    assert linear.weight.dtype == layer.v_proj.weight.dtype
    bound = 2 / math.sqrt(WIDE["dmodel"])
    assert linear.weight.abs().max() <= bound
    std = linear.weight.std().item()
    assert std == pytest.approx(
        TRUNCATED_STD / math.sqrt(WIDE["dmodel"]), rel=tolerance
    )


@pytest.mark.parametrize(
    "activation, mean, rms",
    [("sigmoid", 0.500, 0.535), ("silu", 0.166, 0.513)],
)
def test_a_gate_on_unit_rms_input_starts_where_the_doc_says(activation, mean, rms):
    layer = _layer(dims=WIDE, read_gate="elementwise", gate_activation=activation)
    x = torch.randn(8, 64, WIDE["dmodel"], generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        phi = torch.sigmoid if activation == "sigmoid" else F.silu
        gate = phi(layer.read_gate_proj(x))
    assert gate.mean().item() == pytest.approx(mean, abs=0.01)
    assert gate.pow(2).mean().sqrt().item() == pytest.approx(rms, abs=0.01)


def test_the_gates_build_on_the_meta_device_without_drawing():
    with torch.device("meta"):
        layer = _layer(read_gate="elementwise", output_gate="elementwise")
    assert layer.read_gate_proj.weight.is_meta
    assert layer.output_gate_proj.weight.is_meta


@pytest.mark.parametrize("switches", SWITCHES.values(), ids=SWITCHES.keys())
@pytest.mark.parametrize(
    "read_gate, output_gate, activation", GATED, ids=[_ids(c) for c in GATED]
)
def test_a_gate_moves_no_other_parameter_of_the_layer(
    read_gate, output_gate, activation, switches
):
    ungated = _layer(seed=4, **switches)
    gated = _gated(4, read_gate, output_gate, activation, **switches)
    gated_state = gated.state_dict()
    # The ungated layer's entries first, in their order, then the gates'.
    assert list(gated_state)[: len(ungated.state_dict())] == list(ungated.state_dict())
    for name, tensor in ungated.state_dict().items():
        assert torch.equal(gated_state[name], tensor), name
    assert set(gated_state) - set(ungated.state_dict()) == {
        f"{which}_proj.weight"
        for which, value in (("read_gate", read_gate), ("output_gate", output_gate))
        if value != "none"
    }


# ---------------------------------------------------------------------------
# The math (fp32): the gates around the heads' output of an ungated twin.


@pytest.mark.parametrize("switches", SWITCHES.values(), ids=SWITCHES.keys())
@pytest.mark.parametrize(
    "read_gate, output_gate, activation",
    [("none", "none", None), *GATED],
    ids=["ungated"] + [_ids(c) for c in GATED],
)
def test_the_gated_forward_is_the_docs_gates_around_the_ungated_heads_output(
    read_gate, output_gate, activation, switches
):
    ungated = _layer(seed=5, **switches)
    gated = _gated(5, read_gate, output_gate, activation, **switches)
    x = _batch()
    ungated_out, r = _heads_output(ungated, x)
    gated_out, gated_r = _heads_output(gated, x)
    if read_gate == "none":
        # Nothing touches the heads' output: W_O reads the ungated one exactly.
        assert torch.equal(gated_r, r)
    if (read_gate, output_gate) == ("none", "none"):
        assert torch.equal(gated_out, ungated_out)
    torch.testing.assert_close(
        gated_out, _spec_gates(gated, x, r), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("activation", GATE_ACTIVATIONS)
@pytest.mark.parametrize("output_gate", OUTPUT_GATES)
def test_headwise_a_is_elementwise_a_with_its_rows_tied_within_each_head(
    activation, output_gate
):
    headwise = _gated(4, "headwise", output_gate, activation, qk_norm=True, shift=True)
    elementwise = _gated(
        4, "elementwise", output_gate, activation, qk_norm=True, shift=True
    )
    with torch.no_grad():
        elementwise.read_gate_proj.weight.copy_(
            headwise.read_gate_proj.weight.repeat_interleave(headwise.dhead, dim=0)
        )
    x = _batch()
    # Not bit for bit: the GEMM need not round d tied rows identically.
    torch.testing.assert_close(headwise(x), elementwise(x), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("activation", GATE_ACTIVATIONS)
def test_b_is_its_gate_times_the_ungated_output(activation):
    ungated = _layer(seed=6, qk_norm=True, shift=True)
    gated = _layer(
        seed=6,
        qk_norm=True,
        shift=True,
        output_gate="elementwise",
        gate_activation=activation,
    )
    x = _batch()
    phi = torch.sigmoid if activation == "sigmoid" else F.silu
    expected = phi(F.linear(x, gated.output_gate_proj.weight)) * ungated(x)
    torch.testing.assert_close(gated(x), expected, rtol=1e-6, atol=1e-7)


def test_headwise_a_switches_off_query_heads_not_kv_heads():
    """GQA: query heads 0 and 1 read kv head 0, heads 2 and 3 read kv head 1
    (repeat_kv). Under SiLU a zero gate row closes its query head exactly
    (silu(0) = 0). With heads 0 and 1 both closed, nothing kv head 0 holds
    reaches the output, so its value weights can be anything; with head 0 alone
    closed, head 1 still reads kv head 0."""
    layer = _layer(seed=8, read_gate="headwise", gate_activation="silu")
    x = _batch()
    d = layer.dhead
    kv0, kv1 = slice(0, d), slice(d, 2 * d)  # the kv heads' rows of v_proj

    def output_after(rows):
        with torch.no_grad():
            layer.v_proj.weight[rows].normal_()
            return layer(x)

    with torch.no_grad():
        layer.read_gate_proj.weight[0].zero_()
        before = layer(x)
    assert not torch.equal(output_after(kv0), before), "head 1 still reads kv head 0"
    with torch.no_grad():
        layer.read_gate_proj.weight[1].zero_()
        before = layer(x)
    assert torch.equal(output_after(kv0), before), "heads 0 and 1 are closed"
    assert not torch.equal(output_after(kv1), before), "heads 2 and 3 are open"


# ---------------------------------------------------------------------------
# The training path.


@pytest.mark.parametrize("activation", GATE_ACTIVATIONS)
@pytest.mark.parametrize("read_gate", ["elementwise", "headwise"])
def test_both_gate_weights_get_finite_nonzero_gradients(read_gate, activation):
    layer = _gated(1, read_gate, "elementwise", activation, qk_norm=True, shift=True)
    x = _batch()
    target = torch.randn(x.shape, generator=torch.Generator().manual_seed(5))
    (layer(x) * target).sum().backward()
    for name, weight in _gate_weights(layer).items():
        assert weight.grad is not None, name
        assert torch.isfinite(weight.grad).all(), name
        assert weight.grad.abs().sum() > 0, name
    missing = [n for n, p in layer.named_parameters() if p.grad is None]
    assert missing == []


# As in test_ame_gates.py: dynamo and AOTAutograd with eager kernels. Whether a
# graph breaks is dynamo's decision whatever the backend, and fullgraph=True
# fails on any break.
CPU_COMPILE_BACKEND = "aot_eager"


@pytest.mark.parametrize("read_gate", ["elementwise", "headwise"])
def test_the_gated_layer_compiles_to_one_graph_in_train_mode(read_gate):
    torch._dynamo.reset()
    layer = _layer(
        seed=7, qk_norm=True, shift=True, read_gate=read_gate, output_gate="elementwise"
    )
    assert layer.training
    x = _batch()
    eager = layer(x)
    compiled = torch.compile(layer, fullgraph=True, backend=CPU_COMPILE_BACKEND)(x)
    torch.testing.assert_close(compiled, eager, rtol=1e-5, atol=1e-6)
    compiled.sum().backward()
    for name, weight in _gate_weights(layer).items():
        assert weight.grad is not None and weight.grad.abs().sum() > 0, name
    assert layer.gate_statistics() == {}, "a train-mode forward recorded the gates"


@pytest.mark.parametrize("read_gate", ["elementwise", "headwise"])
def test_a_gated_state_dict_round_trips_into_a_fresh_model(read_gate):
    options = [
        f"+common.attention.gqa={{read_gate: {read_gate}, output_gate: elementwise}}"
    ]
    trained = _h4_model(options, seed=1)
    fresh = _h4_model(options, seed=2)
    with torch.no_grad():
        for weight in _gate_weights(trained).values():
            weight.mul_(3.0)  # off the init: a fresh init cannot match by chance
        assert not torch.equal(fresh(_fixed_ids()), trained(_fixed_ids()))
        fresh.load_state_dict(trained.state_dict(), strict=True)
        assert torch.equal(fresh(_fixed_ids()), trained(_fixed_ids()))
    assert list(fresh.state_dict()) == list(trained.state_dict())


# ---------------------------------------------------------------------------
# Optimizer groups and the FLOP accounting.


def test_the_gate_weights_decay_like_every_linear_weight():
    model = _h4_model(
        [
            "++common.attention.qk_norm=true",
            "++common.attention.shift=true",
            "+common.attention.gqa={read_gate: headwise, output_gate: elementwise}",
        ]
    )
    gates = {id(p) for p in _gate_weights(model).values()}
    assert len(gates) == 2 * 4
    groups = parameter_groups(model, 0.1, lr=1e-3, bank_lr_ratio=4.0)
    decayed = [g for g in groups if g["weight_decay"] == 0.1]
    assert len(decayed) == 1
    assert gates <= {id(p) for p in decayed[0]["params"]}
    q_proj = model.encoder.blocks[0].attention_layer.layer.q_proj.weight
    assert id(q_proj) in {id(p) for p in decayed[0]["params"]}, "as W_Q does"
    for group in groups:
        if group is not decayed[0]:
            assert gates.isdisjoint(id(p) for p in group["params"])
    assert not [g for g in groups if "lr" in g], "a dense model has no banks"


@pytest.mark.parametrize(
    "options, per_layer",
    [
        ("{read_gate: elementwise}", 256 * 256),
        ("{read_gate: headwise}", 4 * 256),
        ("{output_gate: elementwise}", 256 * 256),
        ("{read_gate: elementwise, output_gate: elementwise}", 2 * 256 * 256),
        ("{read_gate: headwise, output_gate: elementwise}", 4 * 256 + 256 * 256),
    ],
)
def test_the_mfu_count_rises_by_exactly_the_gate_weights(options, per_layer):
    plain = _h4_model(device="meta")
    gated = _h4_model([f"+common.attention.gqa={options}"], device="meta")
    added = sum(p.numel() for p in _gate_weights(gated).values())
    assert added == 4 * per_layer
    assert (
        model_flops_per_token(gated, 16) - model_flops_per_token(plain, 16) == 6 * added
    )


# ---------------------------------------------------------------------------
# The readout: gate statistics from eval forwards only.


def _expected_readout(layer, xs):
    """The readout computed by hand from the gate values on `xs`."""
    phi = torch.sigmoid if layer.gate_activation == "sigmoid" else F.silu
    expected = {}
    for which in ("read_gate", "output_gate"):
        if getattr(layer, which) == "none":
            continue
        weight = getattr(layer, f"{which}_proj").weight
        values = torch.cat([phi(F.linear(x, weight)).flatten(0, 1) for x in xs])
        values = values.double()
        expected[f"{which}/mean"] = values.mean().item()
        expected[f"{which}/below_0.05"] = (values < 0.05).double().mean().item()
        if layer.gate_activation == "silu":
            expected[f"{which}/below_0"] = (values < 0).double().mean().item()
        if which == "read_gate" and layer.read_gate == "headwise":
            expected[f"{which}/head_mean_min"] = values.mean(0).min().item()
    return expected


@pytest.mark.parametrize(
    "read_gate, output_gate, activation", GATED, ids=[_ids(c) for c in GATED]
)
def test_eval_forwards_record_the_gates_and_reset_clears_them(
    read_gate, output_gate, activation
):
    layer = _gated(3, read_gate, output_gate, activation).eval()
    xs = [_batch(seed=s) for s in (11, 12)]
    with torch.no_grad():
        for x in xs:
            layer(x)
    readout = layer.gate_statistics()
    expected = _expected_readout(layer, xs)
    assert set(readout) == set(expected)
    for key, value in expected.items():
        assert isinstance(readout[key], float), key
        assert readout[key] == pytest.approx(value, rel=1e-6, abs=1e-9), key
    layer.reset_gate_statistics()
    assert layer.gate_statistics() == {}


def test_a_train_forward_records_nothing_and_an_ungated_layer_offers_nothing():
    gated = _layer(read_gate="elementwise", output_gate="elementwise")
    x = _batch()
    gated(x)
    assert gated.gate_statistics() == {}
    ungated = _layer().eval()
    with torch.no_grad():
        ungated(x)
    assert ungated.gate_statistics() == {}


def test_a_compiled_eval_forward_still_records_the_gates():
    torch._dynamo.reset()
    layer = _gated(4, "headwise", "elementwise", "silu").eval()
    x = _batch()
    with torch.no_grad():
        eager_out = layer(x)
    eager = layer.gate_statistics()
    layer.reset_gate_statistics()
    with torch.no_grad():
        compiled_out = torch.compile(layer, backend=CPU_COMPILE_BACKEND)(x)
    torch.testing.assert_close(compiled_out, eager_out, rtol=1e-5, atol=1e-6)
    compiled = layer.gate_statistics()
    assert set(compiled) == set(eager)
    for key, value in eager.items():
        assert compiled[key] == pytest.approx(value, rel=1e-6), key


def _eval_stub(model, batches):
    """Trainer.eval on a model without building a Trainer, as in
    test_ame_gates.py: eval reads the model, the eval loader, the metric logger
    and calculate_loss, and the step counters."""
    from src.core.trainer import LossMetrics, Trainer

    class Logger:
        def __init__(self):
            self.logged = {}
            self.step = 0

        def set_step(self, step):
            self.step = step

        def log(self, name, value):
            self.logged[name] = value

        def flush_accumulated_metrics(self):
            pass

    class Stub:
        eval = Trainer.eval
        _should_log_eval_input = Trainer._should_log_eval_input
        _reset_gate_statistics = Trainer._reset_gate_statistics
        _log_gate_statistics = Trainer._log_gate_statistics

        def calculate_loss(self, batch):
            logits = self.model(batch[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
            return LossMetrics(total_loss=loss, reported_loss=loss)

    stub = Stub()
    stub.model = model
    stub.metric_logger = Logger()
    stub.eval_dataloader = batches
    stub.n_eval_steps = len(batches)
    stub.step = 10
    stub.eval_interval = 5
    stub.device = torch.device("cpu")
    return stub


def test_the_trainers_eval_logs_each_gated_dense_layers_readout():
    model = _h4_model(["+common.attention.gqa={read_gate: elementwise}"])
    generator = torch.Generator().manual_seed(0)
    batches = [torch.randint(0, 96, (2, 17), generator=generator) for _ in range(2)]
    stub = _eval_stub(model, batches)
    stub.eval()

    logged = stub.metric_logger.logged
    assert "eval/loss" in logged
    gates = {name: v for name, v in logged.items() if name != "eval/loss"}
    layers = [f"encoder.blocks.{i}.attention_layer.layer" for i in range(4)]
    keys = ["read_gate/mean", "read_gate/below_0.05"]
    assert set(gates) == {f"eval/{layer}/{key}" for layer in layers for key in keys}

    # The same numbers from the eval batches alone.
    model.eval()
    with torch.no_grad():
        for layer in _dense_layers(model):
            layer.reset_gate_statistics()
        for batch in batches:
            model(batch[:, :-1])
    for name in layers:
        expected = model.get_submodule(name).gate_statistics()
        for key, value in expected.items():
            assert gates[f"eval/{name}/{key}"] == pytest.approx(value, rel=1e-12), key


# ---------------------------------------------------------------------------
# Matching: the gated dense configs. One elementwise gate adds dmodel^2 per
# layer, exactly dmodel/3 of SwiGLU width (3 * dmodel * dmodel/3), so the FF
# gives that up: dff = 256H - dmodel/3 = 32 * (22H/3), rounded to a multiple of 32
# as AME v4's dff is (documents/notes/ame_attention_gate.md, "Matching"). Exact
# at h12; dmodel/3 is not an integer at h16 and h20, where the nearest multiple
# of 32 leaves the residual below.

GATED_CONFIGS = {
    "dense_h12_Aelem_sig": "dense_h12",
    "dense_h16_Aelem_sig": "dense_h16",
    "dense_h20_Aelem_sig": "dense_h20",
    "dense_h16_Aelem_sig_4gpu": "dense_h16_4gpu",
    "dense_h20_Aelem_sig_4gpu": "dense_h20_4gpu",
}
# H -> (dff, active parameters against the standard dense model of that H)
MATCHED = {12: (2816, 0), 16: (3744, -524_288), 20: (4704, 819_200)}


def _compose(directory, name):
    """A config composed from its own directory, as `--config-path
    configs/<directory>` composes it."""
    with initialize_config_dir(
        version_base=None, config_dir=os.path.join(REPO_ROOT, "configs", directory)
    ):
        return compose(config_name=name)


def _differences(a, b, path=""):
    """The dotted paths at which two plain containers differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        found = []
        for key in sorted(set(a) | set(b), key=str):
            where = f"{path}.{key}" if path else str(key)
            if key not in a or key not in b:
                found.append(where)
            else:
                found.extend(_differences(a[key], b[key], where))
        return found
    return [] if a == b else [path]


@pytest.mark.parametrize("gated, standard", GATED_CONFIGS.items())
def test_a_gated_dense_config_is_its_standard_config_but_for_the_gate_and_dff(
    gated, standard
):
    """Composed, unresolved: the model, the trainer, the data and the cluster are
    the standard's. Only the FF width, the gate and the run's names differ."""
    a = OmegaConf.to_container(_compose("ame_gate", gated), resolve=False)
    b = OmegaConf.to_container(_compose("standard", standard), resolve=False)
    assert set(_differences(a, b)) == {
        "common.dff",
        "common.attention.gqa",
        "infrastructure.slurm.job-name",
        "infrastructure.metric_logger.name",
        "infrastructure.metric_logger.tags",
    }
    assert a["common"]["attention"]["gqa"] == {
        "read_gate": "elementwise",
        "gate_activation": "sigmoid",
    }
    assert b["common"]["attention"]["gqa"] is None


def test_the_h12_4gpu_gated_config_is_the_1gpu_one_on_one_node():
    """dense_h12_Aelem_sig_4gpu has no standard twin (no standard dense h12 run
    has used 4 GPUs): it is dense_h12_Aelem_sig with the parallel settings of the
    standard 4-GPU twins, at the 1-GPU run's micro-batch, 32."""
    four = _compose("ame_gate", "dense_h12_Aelem_sig_4gpu")
    one = _compose("ame_gate", "dense_h12_Aelem_sig")
    a = OmegaConf.to_container(four, resolve=False)
    b = OmegaConf.to_container(one, resolve=False)
    assert set(_differences(a, b)) == {
        "trainer.gradient_accumulation_steps",
        "trainer.distributed",
        "trainer.autocast_bf16",
        "infrastructure.slurm.gres",
        "infrastructure.slurm.job-name",
        "infrastructure.slurm.time",
        "infrastructure.metric_logger.name",
        "infrastructure.metric_logger.tags",
    }
    twin = OmegaConf.to_container(_compose("standard", "dense_h16_4gpu"), resolve=False)
    assert a["trainer"]["distributed"] == twin["trainer"]["distributed"]
    assert a["trainer"]["autocast_bf16"] is twin["trainer"]["autocast_bf16"] is False
    assert (
        a["infrastructure"]["slurm"]["gres"] == twin["infrastructure"]["slurm"]["gres"]
    )
    for cfg, gpus in ((four, 4), (one, 1)):
        assert job_gpu_count(cfg) == gpus
        assert (
            cfg.common.batch_size == gpus * 32 * cfg.trainer.gradient_accumulation_steps
        )
        check_point(OmegaConf.to_container(cfg, resolve=False))  # run_exp's check
    assert four.trainer.train_dataloader.dataset.world_size_independent is True
    logger_4, logger_1 = (c["infrastructure"]["metric_logger"] for c in (a, b))
    assert logger_4["name"] == logger_1["name"] + "_4gpu"
    assert logger_4["tags"] == logger_1["tags"] + ["4gpu"]


@pytest.mark.parametrize("h", sorted(MATCHED))
def test_matched_gated_dense_has_the_standard_dense_models_active_parameters(h):
    dff, difference = MATCHED[h]
    dmodel = 64 * h
    gated_cfg = _compose("ame_gate", f"dense_h{h}_Aelem_sig")
    standard_cfg = _compose("standard", f"dense_h{h}")
    assert standard_cfg.common.dff == 256 * h
    assert gated_cfg.common.dff == dff == 32 * round((256 * h - dmodel / 3) / 32)
    # Per layer: the gate's dmodel^2 against the FF width it gives up.
    assert h * (dmodel**2 - 3 * dmodel * (256 * h - dff)) == difference
    with torch.device("meta"):
        gated = instantiate(gated_cfg.model, _convert_="all")
        standard = instantiate(standard_cfg.model, _convert_="all")
    layers = _dense_layers(gated)
    assert len(layers) == h
    for layer in layers:
        assert (layer.read_gate, layer.output_gate, layer.gate_activation) == (
            "elementwise",
            "none",
            "sigmoid",
        )
        assert layer.read_gate_proj.weight.shape == (dmodel, dmodel)
        assert layer.kv_heads == h // 2, "GQA, as the standard dense model"
    assert _dense_layers(standard)[0].read_gate == "none"

    def total(model):  # dense: every parameter is active
        return sum(p.numel() for p in model.parameters())

    assert total(gated) - total(standard) == difference
    assert abs(difference) / total(standard) < 0.0015
    # And the training FLOPs per token, by the same count.
    seq = gated_cfg.common.sequence_length - 1
    assert (
        model_flops_per_token(gated, seq) - model_flops_per_token(standard, seq)
        == 6 * difference
    )


# ---------------------------------------------------------------------------
# The LR checks (Maciej, 2026-12-02): the gated dense and the gated AME model one LR
# step either side of their LR. At h12 on LEM, one GPU each, around 2^-8: the gated
# AME config on LEM is configs/standard/ame_h12.yaml with the gate and dff 3072 (since
# recipe v5, 2026-12-07, that file itself but for its names), as the entropy screen's
# h12_Aelem_sig.yaml is there. At h16 on Helios, one node of 4
# GPUs each, around dense's 2^-9 and AME's 2^-8: the Helios bases are the LEM gated
# dense 4-GPU config and the entropy screen arm, on another cluster. Each LR variant is
# its base but for the LR; an edge-rule variant, one step past a grid edge, may also have
# a longer time limit.

# variant -> (base, the base's LR, the variant's LR), as n in 2^-n
LR_VARIANTS = {
    **{
        f"{model}_h12_Aelem_sig_lr{n}": (f"{model}_h12_Aelem_sig", 8, n)
        for model in ("dense", "ame")
        for n in (7, 9)
    },
    **{
        f"dense_h16_Aelem_sig_4gpu_helios_lr{n}": (
            "dense_h16_Aelem_sig_4gpu_helios",
            9,
            n,
        )
        for n in (8, 10)
    },
    **{
        f"ame_h16_Aelem_sig_4gpu_helios_lr{n}": ("ame_h16_Aelem_sig_4gpu_helios", 8, n)
        for n in (7, 9)
    },
    # The edge rule (Maciej, 2026-12-03): a grid whose best LR is on its edge gets one
    # more step past that edge. The gated dense h12 model did best at 2^-7, the top.
    "dense_h12_Aelem_sig_lr6": ("dense_h12_Aelem_sig", 8, 6),
}
# Edge-rule variants: one step past a grid edge, so two from the base. On LEM they get a
# 10 h limit instead of 7 h: on 12-03 its Lustre stalled the data loader for hours and
# two 7 h runs of the LR check ended TIMEOUT before their final_ce.
EDGE_VARIANTS = {"dense_h12_Aelem_sig_lr6"}
# A Helios base -> the config whose model, data and training it copies.
HELIOS_BASES = {
    "dense_h16_Aelem_sig_4gpu_helios": "dense_h16_Aelem_sig_4gpu",  # LEM
    "ame_h16_Aelem_sig_4gpu_helios": "h16_Aelem_sig",  # entropy, the screen arm
}


@pytest.mark.parametrize("helios, twin", HELIOS_BASES.items())
def test_a_helios_lr_check_base_is_its_twin_on_another_cluster(helios, twin):
    cfg = _compose("ame_gate", helios)
    a = OmegaConf.to_container(cfg, resolve=False)
    b = OmegaConf.to_container(_compose("ame_gate", twin), resolve=False)
    assert a["common"] == b["common"]
    assert a["model"] == b["model"]
    # The same training; only where the final checkpoint goes may differ.
    assert {**a["trainer"], "checkpoint": None} == {**b["trainer"], "checkpoint": None}
    assert a["trainer"]["checkpoint"]["save"]["path"] == "checkpoint"
    assert cfg.infrastructure.server == "helios"
    assert cfg.infrastructure.slurm.account == "plgllmefficont3-gpu-gh200"
    assert job_gpu_count(cfg) == 4
    check_point(OmegaConf.to_container(cfg, resolve=False))  # run_exp's check


def test_the_gated_ame_h12_config_on_lem_is_the_standard_v5_one_but_for_its_names():
    """Written as standard v4 plus the gate and dff 3072 (2026-12-02); recipe v5
    (2026-12-07) made that model the standard one, so only the names differ."""
    a = OmegaConf.to_container(_compose("ame_gate", "ame_h12_Aelem_sig"), resolve=False)
    b = OmegaConf.to_container(_compose("standard", "ame_h12"), resolve=False)
    assert set(_differences(a, b)) == {
        "infrastructure.slurm.job-name",
        "infrastructure.metric_logger.name",
        "infrastructure.metric_logger.tags",
    }
    # One elementwise gate takes the dmodel/3 of FF width that v4 added.
    assert a["common"]["dff"] == 3072 == 32 * round((26 - 2 * 1) * 12 / 3)
    assert a["common"]["attention"]["ame"]["read_gate"] == "elementwise"
    assert a["common"]["attention"]["ame"]["gate_activation"] == "sigmoid"
    # The entropy screen's arm is the same model and training recipe.
    screen = OmegaConf.to_container(
        _compose("ame_gate", "h12_Aelem_sig"), resolve=False
    )
    assert a["common"] == screen["common"]
    assert a["model"] == screen["model"]
    trainer = {**a["trainer"], "checkpoint": None}
    assert trainer == {**screen["trainer"], "checkpoint": None}


@pytest.mark.parametrize("variant, lrs", LR_VARIANTS.items())
def test_an_lr_check_config_is_its_base_but_for_the_lr(variant, lrs):
    base, base_n, n = lrs
    edge = variant in EDGE_VARIANTS
    assert abs(n - base_n) == (2 if edge else 1), "one LR step, or two past an edge"
    cfg, base_cfg = _compose("ame_gate", variant), _compose("ame_gate", base)
    a = OmegaConf.to_container(cfg, resolve=False)
    b = OmegaConf.to_container(base_cfg, resolve=False)
    assert set(_differences(a, b)) == {
        "trainer.learning_rate",
        "infrastructure.slurm.job-name",
        "infrastructure.metric_logger.name",
        "infrastructure.metric_logger.tags",
    } | ({"infrastructure.slurm.time"} if edge else set())
    if edge:
        times = (
            b["infrastructure"]["slurm"]["time"],
            a["infrastructure"]["slurm"]["time"],
        )
        assert times == ("0-07:00:00", "0-10:00:00")
    assert (b["trainer"]["learning_rate"], a["trainer"]["learning_rate"]) == (base_n, n)
    logger, base_logger = (c["infrastructure"]["metric_logger"] for c in (a, b))
    assert logger["name"] == base_logger["name"].replace(f"_lr{base_n}_", f"_lr{n}_")
    assert logger["tags"] == base_logger["tags"] + [f"lr{n}"]
    slurm, base_slurm = (c["infrastructure"]["slurm"] for c in (a, b))
    assert slurm["job-name"] == f"{base_slurm['job-name']}_lr{n}"
    h12 = "_h12_" in variant
    assert job_gpu_count(cfg) == job_gpu_count(base_cfg) == (1 if h12 else 4)
    assert cfg.infrastructure.server == ("lem" if h12 else "helios")
    check_point(OmegaConf.to_container(cfg, resolve=False))  # run_exp's check


def test_the_entropy_dense_h16_lr7_config_is_the_lem_one_but_for_the_lr_and_cluster():
    """The h16 LR check one step further up (Maciej, 2026-12-03): 2^-7 on entropy. Model,
    data and training are the gated dense 4-GPU LEM config's, but for the LR and where
    the final checkpoint goes."""
    cfg = _compose("ame_gate", "dense_h16_Aelem_sig_4gpu_entropy_lr7")
    a = OmegaConf.to_container(cfg, resolve=False)
    b = OmegaConf.to_container(
        _compose("ame_gate", "dense_h16_Aelem_sig_4gpu"), resolve=False
    )
    assert a["common"] == b["common"]
    assert a["model"] == b["model"]
    assert {**a["trainer"], "learning_rate": None, "checkpoint": None} == {
        **b["trainer"],
        "learning_rate": None,
        "checkpoint": None,
    }
    assert (a["trainer"]["learning_rate"], b["trainer"]["learning_rate"]) == (7, 9)
    assert a["trainer"]["checkpoint"]["save"]["path"].startswith("/storage_nvme_3/")
    assert cfg.infrastructure.server == "entropy"
    assert cfg.infrastructure.slurm.gres == "gpu:h100:4"
    assert job_gpu_count(cfg) == 4
    check_point(OmegaConf.to_container(cfg, resolve=False))  # run_exp's check


def test_the_entropy_dense_h16_lr6_config_is_the_lr7_one_but_for_the_lr():
    """The edge rule at h16 (Maciej, 2026-12-03): the gated dense model did best at 2^-7,
    the top of its grid, so 2^-6 follows on the 2^-7 run's cluster, GPUs and seed, with a
    checkpoint folder of its own."""
    cfg, base_cfg = (
        _compose("ame_gate", "dense_h16_Aelem_sig_4gpu_entropy_lr6"),
        _compose("ame_gate", "dense_h16_Aelem_sig_4gpu_entropy_lr7"),
    )
    a = OmegaConf.to_container(cfg, resolve=False)
    b = OmegaConf.to_container(base_cfg, resolve=False)
    assert set(_differences(a, b)) == {
        "trainer.learning_rate",
        "trainer.checkpoint.save.path",
        "infrastructure.slurm.job-name",
        "infrastructure.metric_logger.name",
        "infrastructure.metric_logger.tags",
    }
    assert (b["trainer"]["learning_rate"], a["trainer"]["learning_rate"]) == (7, 6)
    path, base_path = (c["trainer"]["checkpoint"]["save"]["path"] for c in (a, b))
    assert path.startswith("/storage_nvme_3/") and path != base_path
    logger, base_logger = (c["infrastructure"]["metric_logger"] for c in (a, b))
    assert logger["name"] == base_logger["name"].replace("_lr7_", "_lr6_")
    assert logger["tags"] == base_logger["tags"][:-1] + ["lr6"]
    slurm, base_slurm = (c["infrastructure"]["slurm"] for c in (a, b))
    assert slurm["job-name"] == base_slurm["job-name"].removesuffix("_lr7") + "_lr6"
    assert cfg.infrastructure.server == "entropy"
    assert cfg.infrastructure.slurm.gres == "gpu:h100:4"
    assert job_gpu_count(cfg) == job_gpu_count(base_cfg) == 4
    check_point(OmegaConf.to_container(cfg, resolve=False))  # run_exp's check


# The ungated dense model at the gated one's LRs (Maciej, 2026-12-05): the gated dense model
# did best one step (h12) or two (h16) above the ungated model's tuned LR, and at the same LR
# its gate ties the ungated model. On recipe v3 the ungated model ran only at its tuned LR.
# config -> (the standard config it copies, that config's LR, its LR), as n in 2^-n
UNGATED_LR_VARIANTS = {
    "std_dense_h12_lr7": ("dense_h12", 8, 7),  # LEM, 1 GPU, as the standard run
    "std_dense_h16_4gpu_entropy_lr8": ("dense_h16_4gpu", 9, 8),
    "std_dense_h16_4gpu_entropy_lr7": ("dense_h16_4gpu", 9, 7),
    # The edge rule (12-06): 2^-7 was the best of both ungated grids.
    "std_dense_h12_lr6": ("dense_h12", 8, 6),
    "std_dense_h16_4gpu_entropy_lr6": ("dense_h16_4gpu", 9, 6),
}


@pytest.mark.parametrize("variant, lrs", UNGATED_LR_VARIANTS.items())
def test_an_ungated_lr_config_is_the_standard_dense_one_but_for_the_lr(variant, lrs):
    base, base_n, n = lrs
    cfg, base_cfg = _compose("ame_gate", variant), _compose("standard", base)
    a = OmegaConf.to_container(cfg, resolve=False)
    b = OmegaConf.to_container(base_cfg, resolve=False)
    # The same model, data and training but for the LR and where the final checkpoint goes.
    assert a["common"] == b["common"]
    assert a["model"] == b["model"]
    assert {**a["trainer"], "learning_rate": None, "checkpoint": None} == {
        **b["trainer"],
        "learning_rate": None,
        "checkpoint": None,
    }
    assert (b["trainer"]["learning_rate"], a["trainer"]["learning_rate"]) == (base_n, n)
    logger, base_logger = (c["infrastructure"]["metric_logger"] for c in (a, b))
    assert logger["tags"][: len(base_logger["tags"])] == base_logger["tags"]
    assert logger["tags"][-1] == f"lr{n}"
    named = base_logger["name"].replace(f"_lr{base_n}_", f"_lr{n}_")
    if "_h12_" in variant:
        # On LEM as the standard run, with a 10 h limit for its Lustre stalls (12-03).
        assert set(_differences(a, b)) == {
            "trainer.learning_rate",
            "infrastructure.slurm.job-name",
            "infrastructure.slurm.time",
            "infrastructure.metric_logger.name",
            "infrastructure.metric_logger.tags",
        }
        assert a["infrastructure"]["slurm"]["time"] == "0-10:00:00"
        assert logger["name"] == named
        assert cfg.infrastructure.server == "lem"
    else:
        assert logger["name"] == named + "_entropy"
        path = a["trainer"]["checkpoint"]["save"]["path"]
        assert path.startswith("/storage_nvme_3/") and path.endswith(f"/lr{n}")
        assert cfg.infrastructure.server == "entropy"
        assert cfg.infrastructure.slurm.gres == "gpu:h100:4"
    assert job_gpu_count(cfg) == job_gpu_count(base_cfg)
    check_point(OmegaConf.to_container(cfg, resolve=False))  # run_exp's check


def test_the_entropy_ame_h16_lr7_config_is_the_screen_arm_but_for_the_lr():
    """The AME h16 LR check's 2^-7 point, moved from Helios to entropy (Maciej,
    2026-12-03): the screen arm h16_Aelem_sig (2^-8, entropy) one LR step up, with a
    checkpoint folder of its own. It trains as its Helios twin would have."""
    cfg, base_cfg = _compose("ame_gate", "h16_Aelem_sig_lr7"), _compose(
        "ame_gate", "h16_Aelem_sig"
    )
    a = OmegaConf.to_container(cfg, resolve=False)
    b = OmegaConf.to_container(base_cfg, resolve=False)
    assert set(_differences(a, b)) == {
        "trainer.learning_rate",
        "trainer.checkpoint.save.path",
        "infrastructure.slurm.job-name",
        "infrastructure.metric_logger.name",
        "infrastructure.metric_logger.tags",
    }
    assert (b["trainer"]["learning_rate"], a["trainer"]["learning_rate"]) == (8, 7)
    path, base_path = (c["trainer"]["checkpoint"]["save"]["path"] for c in (a, b))
    assert path.startswith("/storage_nvme_3/") and path != base_path
    logger, base_logger = (c["infrastructure"]["metric_logger"] for c in (a, b))
    assert logger["name"] == base_logger["name"].removesuffix("_lr8") + "_lr7"
    assert logger["tags"] == base_logger["tags"] + ["lr7"]
    slurm, base_slurm = (c["infrastructure"]["slurm"] for c in (a, b))
    assert slurm["job-name"] == f"{base_slurm['job-name']}_lr7"
    helios = OmegaConf.to_container(
        _compose("ame_gate", "ame_h16_Aelem_sig_4gpu_helios_lr7"), resolve=False
    )
    assert a["common"] == helios["common"]
    assert a["model"] == helios["model"]
    assert {**a["trainer"], "checkpoint": None} == {
        **helios["trainer"],
        "checkpoint": None,
    }
    assert cfg.infrastructure.server == "entropy"
    assert cfg.infrastructure.slurm.gres == "gpu:h100:4"
    assert job_gpu_count(cfg) == job_gpu_count(base_cfg) == 4
    check_point(OmegaConf.to_container(cfg, resolve=False))  # run_exp's check
