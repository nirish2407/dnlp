"""Mixture-of-Experts layers for minBERT.

This module holds the two expert architectures compared in BONUS Task D.2.

The first, and the one the bonus task submits, is a *sparse* mixture in the
style of Mixtral 8x7B: :class:`SparseMoEBlock` replaces the dense feed-forward
network of a ``BertLayer`` with ``E`` independent experts and a learned router
that sends every *token* to its ``top_k`` experts. This is the token-level
formulation of Switch Transformer (Fedus et al., 2022), ST-MoE (Zoph et al.,
2022) and Mixtral 8x7B (Jiang et al., 2024).

The second, at the end of this file, is the *dense* example-level Multi-gate
Mixture-of-Experts of Ma et al. (2018): :class:`PostEncoderRouter` runs every
expert for every example above the pooled representation, with one gate per
task. It is the closest published alternative and serves as the control that
distinguishes sparse token routing from simply adding parameters.

For one token ``x`` the block computes

    p     = softmax(W_r x)                       router distribution over E experts
    T     = top_k(p)                             the k selected experts
    w_e   = p_e / sum_{e' in T} p_{e'}           renormalised gate weights
    y     = sum_{e in T} w_e * E_e(x)            sparse mixture

so the parameter count grows with ``E`` while the FLOPs per token grow only with
``top_k``. Two auxiliary objectives keep the router usable:

* a load-balancing loss (Switch Transformer eq. 4), which penalises the
  correlation between how often an expert is chosen and how much probability it
  receives, and
* an optional router z-loss (ST-MoE), which keeps the router logits small.

Because minBERT starts from pretrained weights, the default initialisation is
*sparse upcycling* (Komatsuzaki et al., 2023): every expert is a copy of the
pretrained feed-forward network, so the converted model starts as an exact
function-preserving re-parameterisation of dense BERT and the experts only
diverge as different tokens are routed to them. ``split`` initialisation instead
partitions the pretrained intermediate neurons across experts in the spirit of
MoEfication (Zhang et al., 2022), which keeps the total parameter count of the
dense model and therefore isolates the effect of routing from the effect of
added capacity.

References
----------
Fedus, Zoph and Shazeer (2022), "Switch Transformers", JMLR 23(120).
Zoph et al. (2022), "ST-MoE: Designing Stable and Transferable Sparse Expert Models".
Jiang et al. (2024), "Mixtral of Experts", arXiv:2401.04088.
Komatsuzaki et al. (2023), "Sparse Upcycling", ICLR 2023.
Zhang et al. (2022), "MoEfication", Findings of ACL 2022.
Ma et al. (2018), "Modeling Task Relationships with Multi-gate Mixture-of-Experts", KDD.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


EXPERT_ACTIVATIONS = ("gelu", "swiglu")
EXPERT_INITS = ("upcycle", "split", "random")


def parse_layer_spec(spec, num_layers):
    """Resolve a ``--moe_layers`` string into sorted encoder-layer indices.

    Accepted forms are ``all``, ``topN`` (the last N layers, which is where
    task-specific behaviour concentrates in BERT), ``everyN`` (every N-th layer
    counted from the top, as in the interleaved MoE stacks of ST-MoE), or an
    explicit comma-separated list of zero-based indices.
    """
    text = str(spec).strip().lower()
    if not text:
        raise ValueError("--moe_layers must not be empty")

    if text == "all":
        indices = list(range(num_layers))
    elif text.startswith("top"):
        count = int(text[3:])
        if not 1 <= count <= num_layers:
            raise ValueError(f"top{count} is out of range for {num_layers} layers")
        indices = list(range(num_layers - count, num_layers))
    elif text.startswith("every"):
        stride = int(text[5:])
        if stride < 1:
            raise ValueError("everyN requires N >= 1")
        indices = sorted(range(num_layers - 1, -1, -stride))
    else:
        indices = sorted({int(part) for part in text.split(",") if part.strip()})
        if not indices:
            raise ValueError(f"No layer index parsed from --moe_layers {spec!r}")
        if indices[0] < 0 or indices[-1] >= num_layers:
            raise ValueError(
                f"--moe_layers {spec!r} is out of range for {num_layers} layers"
            )
    return indices


class ExpertFFN(nn.Module):
    """One expert: either BERT's GELU feed-forward block or Mixtral's SwiGLU.

    ``gelu`` mirrors the dense ``BertLayer`` feed-forward exactly (including
    biases), which is what makes upcycled initialisation function-preserving.
    ``swiglu`` is the gated block used by Mixtral and LLaMA; it has three
    bias-free matrices and is therefore only available with random
    initialisation.
    """

    def __init__(self, hidden_size, intermediate_size, activation="gelu"):
        super().__init__()
        if activation not in EXPERT_ACTIVATIONS:
            raise ValueError(f"Unsupported expert activation: {activation!r}")
        self.activation = activation
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        if activation == "swiglu":
            self.w_gate = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.w_up = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.w_down = nn.Linear(intermediate_size, hidden_size, bias=False)
        else:
            self.dense_in = nn.Linear(hidden_size, intermediate_size)
            self.dense_out = nn.Linear(intermediate_size, hidden_size)

    def forward(self, tokens):
        if self.activation == "swiglu":
            return self.w_down(F.silu(self.w_gate(tokens)) * self.w_up(tokens))
        return self.dense_out(F.gelu(self.dense_in(tokens)))


class SparseMoEBlock(nn.Module):
    """Token-routed sparse mixture of feed-forward experts.

    The block returns only the mixture output; the auxiliary router losses and
    the routing statistics of the most recent forward passes are accumulated on
    the module so that the training loop can collect them from the whole encoder
    with :func:`collect_router_loss` after the model call.
    """

    def __init__(
        self,
        hidden_size,
        intermediate_size,
        num_experts,
        top_k=2,
        activation="gelu",
        jitter_eps=0.0,
    ):
        super().__init__()
        if num_experts < 2:
            raise ValueError("A sparse MoE block needs at least two experts")
        if not 1 <= top_k <= num_experts:
            raise ValueError(f"top_k must lie in [1, {num_experts}], got {top_k}")

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.jitter_eps = float(jitter_eps)

        # No bias, exactly as in Mixtral: an additive constant per expert would
        # only shift the softmax and is redundant with the expert biases.
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        self.experts = nn.ModuleList(
            ExpertFFN(hidden_size, intermediate_size, activation)
            for _ in range(num_experts)
        )

        # Router logit offsets used by the diagnostics to switch an expert off
        # without changing any learned parameter. Registered as a buffer so it
        # travels with the module but stays out of the optimizer.
        self.register_buffer(
            "expert_mask_bias", torch.zeros(num_experts), persistent=False
        )
        # Routing counters. They accumulate over millions of tokens per epoch,
        # so they are float64: float32 would start losing integer counts past
        # about 1.7e7 assignments.
        for name in ("usage_counts", "cls_usage_counts", "probability_sums"):
            self.register_buffer(
                name, torch.zeros(num_experts, dtype=torch.float64), persistent=False
            )
        self.reset_router_state()

    # -- auxiliary losses and statistics ---------------------------------
    def reset_router_state(self):
        """Drop the accumulated auxiliary losses and the routing counters."""
        self._aux_loss = None
        self._z_loss = None
        self._forward_passes = 0
        self.reset_statistics()

    def pop_router_loss(self, aux_weight, z_weight):
        """Return the accumulated router regularisation and reset it.

        Averaging over forward passes keeps the weight of the auxiliary term
        independent of how many times the encoder was called for one optimizer
        step (R-Drop, for instance, calls it twice).
        """
        if self._forward_passes == 0:
            return None
        loss = None
        if aux_weight > 0 and self._aux_loss is not None:
            loss = aux_weight * self._aux_loss / self._forward_passes
        if z_weight > 0 and self._z_loss is not None:
            term = z_weight * self._z_loss / self._forward_passes
            loss = term if loss is None else loss + term
        self._aux_loss = None
        self._z_loss = None
        self._forward_passes = 0
        return loss

    def routing_summary(self):
        """Load fractions, router probabilities, and entropy since the last reset."""
        tokens = max(self._routed_tokens, 1)
        assignments = tokens * self.top_k
        load = (self.usage_counts / assignments).detach().float().cpu()
        probability = (self.probability_sums / tokens).detach().float().cpu()
        entropy = -(load.clamp_min(1e-12) * load.clamp_min(1e-12).log()).sum()
        summary = {
            "routed_tokens": int(self._routed_tokens),
            "load_fraction": [float(value) for value in load],
            "mean_router_probability": [float(value) for value in probability],
            "load_entropy": float(entropy),
            "effective_experts": float(torch.exp(entropy)),
            "max_load_fraction": float(load.max()),
            "min_load_fraction": float(load.min()),
        }
        if self._routed_cls_tokens:
            cls_load = (
                self.cls_usage_counts / (self._routed_cls_tokens * self.top_k)
            ).detach().float().cpu()
            summary["cls_load_fraction"] = [float(value) for value in cls_load]
        return summary

    def reset_statistics(self):
        self.usage_counts.zero_()
        self.cls_usage_counts.zero_()
        self.probability_sums.zero_()
        self._routed_tokens = 0
        self._routed_cls_tokens = 0

    # -- forward ----------------------------------------------------------
    def forward(self, hidden_states, token_mask=None):
        """Route ``hidden_states`` [batch, seq, hidden] through the experts.

        ``token_mask`` is BERT's 0/1 attention mask. Padding positions are left
        out of routing entirely: they consume no expert capacity, they cannot
        distort the load-balancing statistics, and their output stays zero,
        which is harmless because padded positions never influence a real token
        through the masked attention.
        """
        batch_size, seq_length, hidden_size = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden_size)

        if token_mask is None:
            positions = torch.arange(flat.shape[0], device=flat.device)
        else:
            positions = token_mask.reshape(-1).nonzero(as_tuple=True)[0]
        tokens = flat.index_select(0, positions)
        if tokens.shape[0] == 0:
            return torch.zeros_like(hidden_states)

        router_input = tokens
        if self.training and self.jitter_eps > 0:
            # ST-MoE input jitter: multiplicative noise on the router input only.
            noise = torch.empty_like(router_input).uniform_(
                1.0 - self.jitter_eps, 1.0 + self.jitter_eps
            )
            router_input = router_input * noise

        logits = self.router(router_input).float() + self.expert_mask_bias
        probabilities = F.softmax(logits, dim=-1)
        top_probabilities, top_indices = probabilities.topk(self.top_k, dim=-1)
        top_probabilities = top_probabilities / top_probabilities.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-9)
        gates = top_probabilities.to(tokens.dtype)

        output = torch.zeros_like(tokens)
        # [experts, top_k, tokens]: for each expert, which tokens selected it and
        # in which of their top-k slots, so the gate weight can be looked up.
        expert_mask = F.one_hot(top_indices, self.num_experts).permute(2, 1, 0)
        for expert_index, expert in enumerate(self.experts):
            slots, token_indices = torch.where(expert_mask[expert_index])
            if token_indices.numel() == 0:
                continue
            expert_output = expert(tokens.index_select(0, token_indices))
            weights = gates[token_indices, slots].unsqueeze(-1)
            output.index_add_(0, token_indices, expert_output * weights)

        self._accumulate(logits, probabilities, top_indices, positions, seq_length)

        routed = torch.zeros_like(flat)
        routed.index_copy_(0, positions, output)
        return routed.view(batch_size, seq_length, hidden_size)

    def _accumulate(self, logits, probabilities, top_indices, positions, seq_length):
        """Update the auxiliary losses and the detached routing counters."""
        num_tokens, num_experts = probabilities.shape
        assignment_mask = F.one_hot(top_indices, num_experts).float().sum(dim=1)

        if self.training:
            # Switch Transformer eq. (4): E * sum_e f_e * P_e, minimised at the
            # uniform assignment where it equals 1. The assignment fractions f_e
            # are discrete, so the gradient flows through the router
            # probabilities P_e only.
            load = assignment_mask.mean(dim=0) / self.top_k
            aux = num_experts * torch.sum(load.detach() * probabilities.mean(dim=0))
            self._aux_loss = aux if self._aux_loss is None else self._aux_loss + aux
            # ST-MoE router z-loss: penalise large logits so the softmax stays
            # numerically well behaved in low precision.
            z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean()
            self._z_loss = z_loss if self._z_loss is None else self._z_loss + z_loss
            self._forward_passes += 1

        with torch.no_grad():
            self.usage_counts += assignment_mask.sum(dim=0)
            self.probability_sums += probabilities.sum(dim=0)
            self._routed_tokens += num_tokens
            is_cls = (positions % seq_length) == 0
            if bool(is_cls.any()):
                self.cls_usage_counts += assignment_mask[is_cls].sum(dim=0)
                self._routed_cls_tokens += int(is_cls.sum())


def convert_bert_to_moe(
    bert,
    layer_indices,
    num_experts,
    top_k=2,
    expert_intermediate=None,
    activation="gelu",
    init="upcycle",
    jitter_eps=0.0,
):
    """Replace the feed-forward sub-block of the given layers with sparse MoE.

    The dense projections of a converted layer are removed, so the parameter
    count reflects the experts alone and nothing untrained lingers in the
    checkpoint or the optimizer.
    """
    if init not in EXPERT_INITS:
        raise ValueError(f"Unsupported expert initialisation: {init!r}")
    if init != "random" and activation != "gelu":
        raise ValueError(
            "upcycle/split initialisation copies BERT's GELU feed-forward and is "
            "incompatible with --moe_expert_act swiglu"
        )

    dense_intermediate = bert.config.intermediate_size
    hidden_size = bert.config.hidden_size

    if init == "split":
        if dense_intermediate % num_experts:
            raise ValueError(
                f"split initialisation needs num_experts to divide "
                f"{dense_intermediate}, got {num_experts}"
            )
        width = dense_intermediate // num_experts
        if expert_intermediate not in (None, width):
            raise ValueError(
                f"split initialisation fixes the expert width to {width}"
            )
    elif init == "upcycle":
        width = dense_intermediate
        if expert_intermediate not in (None, width):
            raise ValueError(
                f"upcycle initialisation copies the pretrained feed-forward and "
                f"fixes the expert width to {width}"
            )
    else:
        width = expert_intermediate or dense_intermediate

    converted = []
    for index in layer_indices:
        layer = bert.bert_layers[index]
        block = SparseMoEBlock(
            hidden_size=hidden_size,
            intermediate_size=width,
            num_experts=num_experts,
            top_k=top_k,
            activation=activation,
            jitter_eps=jitter_eps,
        )
        if init != "random":
            _initialise_from_dense(block, layer, init, width)
        block = block.to(layer.interm_dense.weight.device)

        layer.moe = block
        # The dense feed-forward is now unreachable; dropping it keeps the
        # checkpoint honest about which parameters are actually trained.
        layer.interm_dense = None
        layer.out_dense = None
        converted.append(index)
    return converted


def _initialise_from_dense(block, layer, init, width):
    """Copy the pretrained feed-forward weights into the experts."""
    weight_in = layer.interm_dense.weight.data
    bias_in = layer.interm_dense.bias.data
    weight_out = layer.out_dense.weight.data
    bias_out = layer.out_dense.bias.data

    for expert_index, expert in enumerate(block.experts):
        if init == "upcycle":
            expert.dense_in.weight.data.copy_(weight_in)
            expert.dense_in.bias.data.copy_(bias_in)
            expert.dense_out.weight.data.copy_(weight_out)
            expert.dense_out.bias.data.copy_(bias_out)
        else:
            start = expert_index * width
            stop = start + width
            expert.dense_in.weight.data.copy_(weight_in[start:stop])
            expert.dense_in.bias.data.copy_(bias_in[start:stop])
            expert.dense_out.weight.data.copy_(weight_out[:, start:stop])
            # Each split expert reproduces its share of the output bias so that
            # the top_k active experts together restore it approximately.
            expert.dense_out.bias.data.copy_(bias_out / block.top_k)


def iter_moe_blocks(model):
    """Yield ``(name, SparseMoEBlock)`` for every converted layer of a model."""
    for name, module in model.named_modules():
        if isinstance(module, SparseMoEBlock):
            yield name, module


def collect_router_loss(model, aux_weight, z_weight):
    """Sum the pending router regularisation of every MoE block."""
    total = None
    for _, block in iter_moe_blocks(model):
        term = block.pop_router_loss(aux_weight, z_weight)
        if term is not None:
            total = term if total is None else total + term
    return total


def reset_router_statistics(model):
    for _, block in iter_moe_blocks(model):
        block.reset_statistics()


def routing_report(model):
    """Per-layer routing summary, ordered by encoder depth."""
    return {name: block.routing_summary() for name, block in iter_moe_blocks(model)}


def set_masked_expert(model, expert_index):
    """Force an expert out of the router (``None`` restores every expert)."""
    for _, block in iter_moe_blocks(model):
        block.expert_mask_bias.zero_()
        if expert_index is not None:
            if not 0 <= expert_index < block.num_experts:
                raise ValueError(f"Invalid expert index: {expert_index}")
            block.expert_mask_bias[expert_index] = float("-inf")


# ---------------------------------------------------------------------------
# Dense, example-level Mixture-of-Experts (Ma et al., 2018)
# ---------------------------------------------------------------------------
# The blocks below are the classical Multi-gate Mixture-of-Experts used as the
# comparison family for the sparse encoder above. They differ in three ways:
# they route whole *examples* rather than tokens, every expert runs for every
# example (the mixture is dense, not sparse), and they sit above the pooled
# representation rather than inside the encoder.


class ResidualBottleneckExpert(nn.Module):
    """A small ``hidden -> bottleneck -> hidden`` expert with GELU."""

    def __init__(self, hidden_size, bottleneck_size, dropout_prob):
        super().__init__()
        self.down = nn.Linear(hidden_size, bottleneck_size)
        self.up = nn.Linear(bottleneck_size, hidden_size)
        self.dropout = nn.Dropout(dropout_prob)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.normal_(self.up.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.up.bias)

    def forward(self, hidden):
        return self.dropout(self.up(F.gelu(self.down(hidden))))


class PostEncoderRouter(nn.Module):
    """Dense residual expert adapter above the shared minBERT representation.

    Supported architectures, all of them Bonus D.2 controls:

    ``expert1``
        a single residual expert, isolating the effect of extra depth.
    ``dense``
        one wide residual MLP whose matrix-weight count matches the experts,
        isolating the effect of extra parameters.
    ``omoe``
        several experts behind one shared input-dependent gate.
    ``mmoe``
        several experts behind one gate per task (Ma et al., 2018).
    """

    TASKS = ("sst", "qqp", "sts")

    def __init__(
        self,
        architecture,
        hidden_size,
        expert_hidden,
        num_experts,
        dense_hidden,
        dropout_prob,
    ):
        super().__init__()
        if architecture not in {"expert1", "dense", "omoe", "mmoe"}:
            raise ValueError(f"Unsupported routed architecture: {architecture}")
        if num_experts < 2 and architecture in {"omoe", "mmoe"}:
            raise ValueError("OMoE/MMoE require at least two experts")

        self.architecture = architecture
        self.num_experts = 1 if architecture == "expert1" else num_experts
        self.residual_scale = nn.Parameter(torch.tensor(0.1))
        self.disabled_expert = None

        if architecture == "dense":
            self.dense = nn.Sequential(
                nn.Linear(hidden_size, dense_hidden),
                nn.GELU(),
                nn.Dropout(dropout_prob),
                nn.Linear(dense_hidden, hidden_size),
                nn.Dropout(dropout_prob),
            )
            for module in self.dense:
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                    nn.init.zeros_(module.bias)
            self.experts = None
            self.shared_gate = None
            self.task_gates = None
            return

        self.dense = None
        self.experts = nn.ModuleList(
            [
                ResidualBottleneckExpert(hidden_size, expert_hidden, dropout_prob)
                for _ in range(self.num_experts)
            ]
        )
        self.shared_gate = None
        self.task_gates = None
        if architecture == "omoe":
            self.shared_gate = nn.Linear(hidden_size, self.num_experts)
            nn.init.zeros_(self.shared_gate.weight)
            nn.init.zeros_(self.shared_gate.bias)
        elif architecture == "mmoe":
            self.task_gates = nn.ModuleDict(
                {task: nn.Linear(hidden_size, self.num_experts) for task in self.TASKS}
            )
            for gate in self.task_gates.values():
                nn.init.zeros_(gate.weight)
                nn.init.zeros_(gate.bias)

    def gate_weights(self, hidden, task):
        if self.architecture == "omoe":
            weights = F.softmax(self.shared_gate(hidden), dim=-1)
        elif self.architecture == "mmoe":
            if task not in self.task_gates:
                raise ValueError(f"No MMoE gate for task {task!r}")
            weights = F.softmax(self.task_gates[task](hidden), dim=-1)
        else:
            return None

        if self.disabled_expert is not None:
            index = int(self.disabled_expert)
            if not 0 <= index < self.num_experts:
                raise ValueError(f"Invalid disabled expert index: {index}")
            keep = torch.ones_like(weights)
            keep[:, index] = 0.0
            weights = weights * keep
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return weights

    def forward(self, hidden, task):
        if self.architecture == "dense":
            update = self.dense(hidden)
        elif self.architecture == "expert1":
            update = self.experts[0](hidden)
        else:
            gates = self.gate_weights(hidden, task)
            expert_outputs = torch.stack([expert(hidden) for expert in self.experts], dim=1)
            update = torch.sum(gates.unsqueeze(-1) * expert_outputs, dim=1)
        return hidden + self.residual_scale * update
