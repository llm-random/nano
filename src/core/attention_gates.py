"""The attention gates: A, the read gate, and B, the output gate.

documents/notes/ame_attention_gate.md specifies them. Two gates in the style of the
feed-forward's SwiGLU gate, `phi(W_g x) (.) (...)`, on an attention layer's output
side, each on or off on its own. `x` is the layer's normalized input, `r` the heads'
output (the attention kernel's, `[B, n, H*d]`, before W_O) and `phi` the one
`gate_activation`, sigmoid unless set to silu:

    read_gate    (A)  W_O (phi(W_A x) (.) r): before W_O mixes the heads, per
                      channel (elementwise, W_A is dmodel -> H*d) or per head
                      (headwise, dmodel -> H)
    output_gate  (B)  phi(W_B x) (.) W_O r: the attention's output, per residual
                      channel, before the residual add

Elementwise A under sigmoid is Qwen's gated attention (G1, arXiv 2505.06708): the
`Aelem_sig` arm, which won the AME screens. "none" for both is the layer without
gates, bit for bit: no parameter, no op. Neither gate enters the attention scores;
they decide from the context how much of the heads' output is used. Their values
are read out in eval forwards only (`gate_statistics`), so the training graph
carries no readout.

Two layers have them, through the `AttentionGates` mixin, with one implementation:
AME's (src.core.ame.AMEAttention, options in `attention.ame`) and the dense RoPE
attention (src.core.model.RoPEAttention, options in `attention.gqa`). The layer

1. checks its options with `resolve_gate_options` before it builds anything, and
   sets `read_gate`, `output_gate` and the `gate_activation` that call returns;
2. calls `_init_attention_gates` after every other parameter, so the gate weights
   follow them in the state dict; drawn from private generators
   (src.core.init_rng), they move no other init;
3. ends its forward with `_gated_projection(x, r)` in place of `o_proj(r)`.

It must have `dmodel`, `q_heads`, `dhead`, `v_proj` (whose device the gate weights
take) and `o_proj`. With H query heads of width d, a GQA layer gates its query
heads: A's head h is the output of query head h, whichever kv head it read.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.init_rng import private_generator

# The attention gates, one enum each. A, the read gate, scales a channel or a
# whole head; B, the output gate, multiplies the output after W_O has summed the
# heads, so it has no per-head form.
READ_GATES = ("none", "elementwise", "headwise")
OUTPUT_GATES = ("none", "elementwise")
# One activation for both gates. Unset means sigmoid, Qwen's gated attention
# (arXiv 2505.06708, the better of the two at A's position); silu is exactly
# SwiGLU's gate.
GATE_ACTIVATIONS = ("sigmoid", "silu")
# The eval readout counts a gate value below this as closed; sigmoid gets there
# only for a pre-activation below -2.94.
GATE_CLOSED_BELOW = 0.05


def resolve_gate_options(kind, read_gate, output_gate, gate_activation):
    """Check one layer's gate options; return the activation that runs: unset is
    sigmoid once a gate is on, and None while both gates are off.

    `kind` names the layer's options block in the messages: `ame`, `gqa`.
    """
    if read_gate not in READ_GATES:
        raise ValueError(
            f"unknown {kind} read_gate {read_gate!r}; expected one of "
            f"{', '.join(READ_GATES)}"
        )
    if output_gate == "headwise":
        raise ValueError(
            f"{kind} output_gate 'headwise' does not exist: B multiplies the output "
            "after W_O has summed the heads, so it has no heads to gate (the "
            "per-head gate is read_gate: headwise); expected one of "
            f"{', '.join(OUTPUT_GATES)}"
        )
    if output_gate not in OUTPUT_GATES:
        raise ValueError(
            f"unknown {kind} output_gate {output_gate!r}; expected one of "
            f"{', '.join(OUTPUT_GATES)}"
        )
    if gate_activation is not None and gate_activation not in GATE_ACTIVATIONS:
        raise ValueError(
            f"unknown {kind} gate_activation {gate_activation!r}; expected one of "
            f"{', '.join(GATE_ACTIVATIONS)}, or unset for sigmoid"
        )
    gated = read_gate != "none" or output_gate != "none"
    if gate_activation is not None and not gated:
        # Not silently ignored: a run that sets it believes it changed a gate.
        raise ValueError(
            f"{kind} gate_activation={gate_activation!r} applies only to an "
            "attention gate, and both are none: set read_gate "
            f"({', '.join(READ_GATES[1:])}) or output_gate "
            f"({', '.join(OUTPUT_GATES[1:])})"
        )
    return (gate_activation or "sigmoid") if gated else None


def rng_neutral_linear(in_features, out_features, bias, device):
    """An nn.Linear whose construction draws nothing from the global RNG.

    nn.Linear's own reset_parameters draws a Kaiming init; on the meta device it
    draws nothing, and `to_empty` then allocates on the real device. The caller
    fills the weights. Keeping the global stream untouched is what keeps every
    later parameter (this layer's v_proj, the next blocks) identical across the
    gate arms.
    """
    layer = nn.Linear(in_features, out_features, bias=bias, device="meta")
    return layer.to_empty(device=device)


class AttentionGates:
    """A and B for an attention layer: their weights, their forward and their
    eval readout. A mixin for an nn.Module; the module docstring lists what the
    layer must provide and do."""

    def _private_linear(self, width, tag, init_scale):
        """A bias-free `dmodel -> width` linear, drawn by the SwiGLU gate's rule
        (`llm_random_weight_init`) from the private generator `tag`.

        Drawn on the CPU, where the private generator lives, even when the model
        is built under a CUDA default device; then copied over. Nothing is drawn
        on the meta device.
        """
        # Imported here: src.core.model imports this module.
        from src.core.model import llm_random_weight_init

        device = self.v_proj.weight.device
        layer = rng_neutral_linear(self.dmodel, width, False, device)
        if not layer.weight.is_meta:
            draw = torch.empty(width, self.dmodel, device="cpu")
            llm_random_weight_init(self.dmodel, init_scale)(
                draw, generator=private_generator(tag)
            )
            with torch.no_grad():
                layer.weight.copy_(draw)
        return layer

    def _init_attention_gates(self, init_scale):
        """A's and B's weights, as ST's gate is built: `W_A` is `dmodel -> H*d`
        elementwise and `dmodel -> H` headwise, `W_B` is `dmodel -> dmodel`.
        Then the readout's running sums (_record_gate), empty."""
        if self.read_gate != "none":
            per_head = self.dhead if self.read_gate == "elementwise" else 1
            self.read_gate_proj = self._private_linear(
                self.q_heads * per_head, "read_gate", init_scale
            )
        if self.output_gate != "none":
            self.output_gate_proj = self._private_linear(
                self.dmodel, "output_gate", init_scale
            )
        self._gate_stats = {}

    def _gated_projection(self, x, read):
        """`o_proj(read)` with the gates around it: A on the heads' output
        `read`, `[B, n, H*d]`, before W_O; B on W_O's output. The gates act on the
        kernel's output and on W_O's, never inside the kernel. With both off these
        are Python constants dynamo folds away, and this is `o_proj(read)`."""
        if self.read_gate != "none":
            read = self._read_gated(x, read)
        out = self.o_proj(read)
        if self.output_gate != "none":
            gate = self._gate_values(self.output_gate_proj, x, out.dtype)
            if not self.training:
                self._record_gate("output_gate", gate)
            out = out * gate
        return out

    def _gate_values(self, linear, x, dtype):
        """`phi(W x)`, computed in the compute dtype -- the linear's output, as
        for the feed-forward's SiLU -- and cast to `dtype`."""
        z = linear(x)
        gate = torch.sigmoid(z) if self.gate_activation == "sigmoid" else F.silu(z)
        return gate.to(dtype)

    def _read_gated(self, x, out):
        """A on the heads' read `out`, `[B, n, H*d]`, before W_O: elementwise
        per channel, headwise each head's d channels times its one value."""
        gate = self._gate_values(self.read_gate_proj, x, out.dtype)
        if not self.training:
            self._record_gate("read_gate", gate)
        if self.read_gate == "elementwise":
            return out * gate
        heads = out.unflatten(-1, (self.q_heads, self.dhead))
        return (heads * gate.unsqueeze(-1)).flatten(-2)

    @torch.compiler.disable
    def _record_gate(self, which, gate):
        """Fold one eval batch's gate values into the running sums.

        Reached only from eval forwards, behind `if not self.training`: dynamo
        specializes the training graph on `training`, so that graph has neither
        this branch nor a break for it. In an eval forward under compile this is
        a graph break by design, run eagerly between two compiled pieces, as
        Residual's logging is. The sums stay tensors on the gate's device, so a
        batch costs no host sync; gate_statistics syncs once per eval.
        """
        with torch.no_grad():
            values = gate.detach().float()
            batch = {
                "sum": values.sum(dtype=torch.float64),
                "closed": (values < GATE_CLOSED_BELOW).sum(),
            }
            if self.gate_activation == "silu":
                batch["negative"] = (values < 0).sum()
            if which == "read_gate" and self.read_gate == "headwise":
                batch["head_sum"] = values.flatten(0, -2).sum(0, dtype=torch.float64)
            stats = self._gate_stats.setdefault(which, {"count": 0})
            stats["count"] += values.numel()
            for key, value in batch.items():
                stats[key] = stats[key] + value if key in stats else value

    def reset_gate_statistics(self):
        """Drop the gates' eval readout. Trainer.eval calls this first, so what
        it logs covers that eval's batches and nothing else."""
        self._gate_stats.clear()

    @torch.no_grad()
    def gate_statistics(self):
        """The attention gates' values over the eval forwards since the last
        reset, as plain floats per gate:

        - `mean`, the mean gate value;
        - `below_0.05`, the share of values below 0.05, i.e. closed;
        - for silu, `below_0`, the share below zero (a flipped channel);
        - for a headwise read gate, `head_mean_min`, the lowest per-head mean:
          a head the gate has switched off.

        Empty for a layer without gates and before any eval forward.
        `src.core.trainer` picks this up by name off any module, as it does
        `instrumentation`, and logs it at the end of every eval. Rank-local: on
        several GPUs each rank sees only its own eval batches.
        """
        readout = {}
        for which, stats in self._gate_stats.items():
            count = stats["count"]
            readout[f"{which}/mean"] = (stats["sum"] / count).item()
            readout[f"{which}/below_0.05"] = (stats["closed"].double() / count).item()
            if "negative" in stats:
                share = stats["negative"].double() / count
                readout[f"{which}/below_0"] = share.item()
            if "head_sum" in stats:
                per_head = stats["head_sum"] / (count // self.q_heads)
                readout[f"{which}/head_mean_min"] = per_head.min().item()
        return readout

    def _gate_repr(self):
        return (
            f"read_gate={self.read_gate}, output_gate={self.output_gate}, "
            f"gate_activation={self.gate_activation}"
        )
