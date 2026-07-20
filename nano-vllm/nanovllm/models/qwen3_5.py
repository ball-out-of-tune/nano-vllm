"""Qwen3.5 model — hybrid SSM (GatedDeltaNet) + Full Attention."""
import torch
import torch.nn.functional as F
from torch import nn
import torch.distributed as dist

# FLA (Flash Linear Attention) — CUDA/Triton kernels for SSM
try:
    from fla.ops import chunk_gated_delta_rule as _fla_chunk_gdr
    from fla.ops import fused_recurrent_gated_delta_rule as _fla_recurrent_gdr
    _HAS_FLA = True
except ImportError:
    _HAS_FLA = False

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import (
    ColumnParallelLinear, RowParallelLinear, ReplicatedLinear,
)
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from nanovllm.utils.loader import default_weight_loader


# ═══════════════════════════════════════════════════════════════════
# SSM helper functions (ported from HF modeling_qwen3_5.py)
# ═══════════════════════════════════════════════════════════════════

def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6):
    """Align with FLA library's l2norm implementation."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_causal_conv1d_update(
    hidden_states,
    conv_state,
    weight,
    bias=None,
    activation=None,
):
    """Single-step causal conv1d update for decode (HF fallback)."""
    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]

    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(hidden_states_new[:, :, -state_len:])
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
    out = F.silu(out[:, :, -seq_len:])
    out = out.to(hidden_states.dtype)
    return out


def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    """Chunked parallel scan for prefill (HF fallback)."""
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    # for each chunk
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def torch_recurrent_gated_delta_rule(
    query, key, value, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel=False
):
    """Sequential scan for single-token decode (HF fallback)."""
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(
        batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


# ═══════════════════════════════════════════════════════════════════
# Qwen3_5RMSNormGated — RMSNorm + SiLU gate (used in SSM output)
# ═══════════════════════════════════════════════════════════════════

class Qwen3_5RMSNormGated(nn.Module):
    """RMSNorm with SiLU gate applied after normalization (SSM output norm)."""
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        if gate is not None:
            hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        return hidden_states.to(input_dtype)


# ═══════════════════════════════════════════════════════════════════
# Full Attention
# ═══════════════════════════════════════════════════════════════════

class Qwen3_5FullAttention(nn.Module):
    """Standard GQA attention with separate Q/K/V projections + output gate."""

    def __init__(self, hidden_size, num_heads, num_kv_heads, head_dim,
                 max_position, rms_norm_eps, rope_theta, partial_rotary_factor=1.0):
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = head_dim
        self.q_dim = self.num_heads * head_dim
        self.kv_dim = self.num_kv_heads * head_dim
        self.scaling = head_dim ** -0.5

        # Separate Q/K/V projections; Q output is 2x for gate
        self.q_proj = ColumnParallelLinear(hidden_size, self.total_num_heads * head_dim * 2)
        self.k_proj = ColumnParallelLinear(hidden_size, self.total_num_kv_heads * head_dim)
        self.v_proj = ColumnParallelLinear(hidden_size, self.total_num_kv_heads * head_dim)
        self.o_proj = RowParallelLinear(self.total_num_heads * head_dim, hidden_size)

        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps, qwen3_5_style=True)
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps, qwen3_5_style=True)
        rotary_dim = int(head_dim * partial_rotary_factor)
        self.rotary_emb = get_rope(head_dim, rotary_dim=rotary_dim,
                                   max_position=max_position, base=rope_theta)
        self.attn = Attention(self.num_heads, head_dim, self.scaling, self.num_kv_heads)

    def forward(self, positions, hidden_states):
        # HF: q_proj.weight rows are interleaved per-head:
        #   [Q_h0(256), Gate_h0(256), Q_h1(256), Gate_h1(256), ...]
        # view(-1,8,512).chunk(2,-1) matches this; chunk(2,-1).view(-1,8,256) does NOT.
        q_gate = self.q_proj(hidden_states)                   # [N, 4096]
        q_gate = q_gate.view(-1, self.num_heads, 2 * self.head_dim)  # [N, 8, 512]
        q, q_gate = q_gate.chunk(2, dim=-1)                   # each [N, 8, 256]
        q_gate = q_gate.reshape(-1, self.num_heads * self.head_dim)  # [N, 2048]

        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        k = k.view(-1, self.num_kv_heads, self.head_dim)      # [N, 2, 256]
        v = v.view(-1, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.rotary_emb(positions, q, k)

        o = self.attn(q, k, v).flatten(1, -1)    # [N, 2048]
        o = o * torch.sigmoid(q_gate)
        o = self.o_proj(o)
        return o


# ═══════════════════════════════════════════════════════════════════
# Linear Attention — GatedDeltaNet SSM
# ═══════════════════════════════════════════════════════════════════

class Qwen3_5LinearAttention(nn.Module):
    """GatedDeltaNet SSM block — full PyTorch fallback implementation."""

    def __init__(self, hidden_size, linear_num_key_heads, linear_key_head_dim,
                 linear_num_value_heads, linear_value_head_dim, linear_conv_kernel_dim,
                 rms_norm_eps):
        super().__init__()
        tp_size = dist.get_world_size()
        self.num_k_heads = linear_num_key_heads // tp_size
        self.num_v_heads = linear_num_value_heads // tp_size
        self.k_head_dim = linear_key_head_dim
        self.v_head_dim = linear_value_head_dim
        self.hidden_size = hidden_size
        self.key_dim = self.num_k_heads * self.k_head_dim
        self.value_dim = self.num_v_heads * self.v_head_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = linear_conv_kernel_dim

        self.in_proj_qkv = ColumnParallelLinear(hidden_size, self.conv_dim)
        self.in_proj_z   = ColumnParallelLinear(hidden_size, self.value_dim)
        self.in_proj_a   = ReplicatedLinear(hidden_size, self.num_v_heads)
        self.in_proj_b   = ReplicatedLinear(hidden_size, self.num_v_heads)
        self.conv1d      = nn.Conv1d(self.conv_dim, self.conv_dim, self.conv_kernel_size,
                                      groups=self.conv_dim, padding=self.conv_kernel_size - 1,
                                      bias=False)
        self.out_proj    = RowParallelLinear(self.value_dim, hidden_size)

        # SSM state parameters (per-head, loaded from checkpoint)
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads))
        self.A_log.weight_loader = default_weight_loader
        self.dt_bias = nn.Parameter(torch.empty(self.num_v_heads))
        self.dt_bias.weight_loader = default_weight_loader

        self.norm = Qwen3_5RMSNormGated(self.v_head_dim, eps=rms_norm_eps)

        # Per-module state cache for continuous decode
        self.register_buffer("_conv_state", None, persistent=False)
        self._recurrent_state = None  # non-persistent, live on GPU

    def forward(self, positions, hidden_states):
        """Full SSM forward: conv1d → chunked/recurrent scan → norm+gate → out_proj.

        Args:
            positions: [N] token positions (used to detect new sequences).
            hidden_states: [N, hidden_size] flat token embeddings.
        Returns:
            [N, hidden_size]
        """
        # Detect new sequence start (position 0) and reset state
        if positions[0].item() == 0:
            self.reset_state()

        N, D = hidden_states.shape
        x = hidden_states.unsqueeze(0)  # [1, N, D]
        B, L, D = x.shape

        # ── Projections ──────────────────────────────────────────
        mixed_qkv = self.in_proj_qkv(x)           # [1, L, conv_dim]
        z = self.in_proj_z(x)                      # [1, L, value_dim]
        b = self.in_proj_b(x)                      # [1, L, num_v_heads]
        a = self.in_proj_a(x)                      # [1, L, num_v_heads]

        # ── Causal Conv1d ────────────────────────────────────────
        mixed_qkv_t = mixed_qkv.transpose(1, 2)   # [1, conv_dim, L]

        if (L == 1 and self._conv_state is not None
                and self._conv_state.shape[-1] >= self.conv_kernel_size):
            # Single-token decode with cached conv state.
            # HF stores kernel_size (4) raw inputs as conv_state.
            # torch_causal_conv1d_update: cat(conv_state[4], new[1])=[5],
            #   conv1d(k4,p0)→[2], take last→[1], update conv_state in-place.
            mixed_qkv_t = torch_causal_conv1d_update(
                mixed_qkv_t, self._conv_state,
                self.conv1d.weight.squeeze(1), self.conv1d.bias, "silu")
            # _conv_state already updated in-place by torch_causal_conv1d_update
        else:
            # Prefill (or first few tokens without enough cache)
            out = F.silu(self.conv1d(mixed_qkv_t))
            out = out[:, :, :L]                    # trim right-side padding outputs
            # Cache last kernel_size raw inputs for next decode step
            # F.pad(x, (k-L, 0)): truncates to last k if L>k, left-pads if L<k
            self._conv_state = F.pad(
                mixed_qkv_t,
                (self.conv_kernel_size - mixed_qkv_t.shape[-1], 0)
            ).detach().clone()
            mixed_qkv_t = out

        mixed_qkv = mixed_qkv_t.transpose(1, 2)    # [1, L, conv_dim]

        # ── Split Q, K, V ────────────────────────────────────────
        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)

        query = query.reshape(B, L, self.num_k_heads, self.k_head_dim)
        key   = key.reshape(B, L, self.num_k_heads, self.k_head_dim)
        value = value.reshape(B, L, self.num_v_heads, self.v_head_dim)

        # ── Gate / decay ─────────────────────────────────────────
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        # GQA: repeat KV heads if num_v_heads > num_k_heads
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key   = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        # ── SSM scan ─────────────────────────────────────────────
        if _HAS_FLA:
            if L == 1:
                core_attn_out, last_state = _fla_recurrent_gdr(
                    query, key, value, g=g, beta=beta,
                    initial_state=self._recurrent_state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True)
            else:
                core_attn_out, last_state = _fla_chunk_gdr(
                    query, key, value, g=g, beta=beta,
                    initial_state=self._recurrent_state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True)
        else:
            if L == 1:
                core_attn_out, last_state = torch_recurrent_gated_delta_rule(
                    query, key, value, g=g, beta=beta,
                    initial_state=self._recurrent_state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True)
            else:
                core_attn_out, last_state = torch_chunk_gated_delta_rule(
                    query, key, value, g=g, beta=beta,
                    initial_state=self._recurrent_state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True)

        if last_state is not None:
            self._recurrent_state = last_state

        # ── Output norm (Qwen3_5RMSNormGated) ────────────────────
        core_attn_out = core_attn_out.reshape(B * L, self.num_v_heads, self.v_head_dim)
        z = z.reshape(B * L, self.num_v_heads, self.v_head_dim)
        core_attn_out = core_attn_out.reshape(-1, self.v_head_dim)
        z = z.reshape(-1, self.v_head_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(B, L, -1)

        output = self.out_proj(core_attn_out)      # [1, L, hidden_size]
        return output.squeeze(0)                    # [N, hidden_size]

    def reset_state(self):
        """Clear cached conv/recurrent state (e.g., at start of new sequence)."""
        self._conv_state = None
        self._recurrent_state = None


# ═══════════════════════════════════════════════════════════════════
# MLP (reuse Qwen3MLP structure)
# ═══════════════════════════════════════════════════════════════════

class Qwen3_5MLP(nn.Module):
    """SwiGLU MLP with separate gate/up projections."""

    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = ColumnParallelLinear(hidden_size, intermediate_size)
        self.up_proj   = ColumnParallelLinear(hidden_size, intermediate_size)
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size)
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate = self.gate_proj(x)
        up   = self.up_proj(x)
        x = torch.cat([gate, up], dim=-1)
        x = self.act_fn(x)
        x = self.down_proj(x)
        return x


# ═══════════════════════════════════════════════════════════════════
# Decoder Layer
# ═══════════════════════════════════════════════════════════════════

class Qwen3_5DecoderLayer(nn.Module):
    """Hybrid layer: routes to self_attn or linear_attn based on block_type."""

    def __init__(self, config, layer_idx):
        super().__init__()
        block_type = config.layer_types[layer_idx]
        self.block_type = block_type
        self.hidden_size = config.hidden_size

        if block_type == "full_attention":
            partial_rotary = 1.0
            if hasattr(config, "rope_parameters") and config.rope_parameters:
                partial_rotary = config.rope_parameters.get("partial_rotary_factor", 1.0)
            self.self_attn = Qwen3_5FullAttention(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads,
                max_position=config.max_position_embeddings,
                rms_norm_eps=config.rms_norm_eps,
                rope_theta=config.rope_parameters.get("rope_theta", 10000000) if hasattr(config, "rope_parameters") else 10000000,
                partial_rotary_factor=partial_rotary,
            )
        elif block_type == "linear_attention":
            self.linear_attn = Qwen3_5LinearAttention(
                hidden_size=config.hidden_size,
                linear_num_key_heads=config.linear_num_key_heads,
                linear_key_head_dim=config.linear_key_head_dim,
                linear_num_value_heads=config.linear_num_value_heads,
                linear_value_head_dim=config.linear_value_head_dim,
                linear_conv_kernel_dim=config.linear_conv_kernel_dim,
                rms_norm_eps=config.rms_norm_eps,
            )

        self.mlp = Qwen3_5MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, qwen3_5_style=True)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, qwen3_5_style=True)

    def forward(self, positions, hidden_states, residual):
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        if self.block_type == "full_attention":
            hidden_states = self.self_attn(positions, hidden_states)
        else:
            hidden_states = self.linear_attn(positions, hidden_states)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


# ═══════════════════════════════════════════════════════════════════
# Text Model
# ═══════════════════════════════════════════════════════════════════

class Qwen3_5Model(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            Qwen3_5DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, qwen3_5_style=True)

    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


# ═══════════════════════════════════════════════════════════════════
# Causal LM
# ═══════════════════════════════════════════════════════════════════

class Qwen3_5ForCausalLM(nn.Module):
    weight_prefix_map = {"model.language_model.": "model."}
    packed_modules_mapping = {}  # Qwen3.5 weights already separate; no packing needed

    def __init__(self, config):
        super().__init__()
        self.model = Qwen3_5Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states)
