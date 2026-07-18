"""Qwen3.5 model — hybrid SSM (GatedDeltaNet) + Full Attention."""
import torch
from torch import nn
import torch.distributed as dist

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import (
    ColumnParallelLinear, RowParallelLinear, ReplicatedLinear,
)
from nanovllm.layers.rotary_embedding import get_rope, apply_rotary_emb
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from nanovllm.utils.loader import default_weight_loader


# ── Full Attention ────────────────────────────────────────────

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


# ── Linear Attention (SSM stub) ───────────────────────────────

class Qwen3_5LinearAttention(nn.Module):
    """GatedDeltaNet SSM stub — full recompute, identity pass-through for now."""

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
        self.qkv_dim = (linear_num_key_heads * 2 + linear_num_value_heads) * linear_key_head_dim

        self.in_proj_qkv = ColumnParallelLinear(hidden_size, self.qkv_dim)
        self.in_proj_z   = ColumnParallelLinear(hidden_size, linear_num_value_heads * linear_value_head_dim)
        self.in_proj_a   = ReplicatedLinear(hidden_size, linear_num_value_heads)
        self.in_proj_b   = ReplicatedLinear(hidden_size, linear_num_value_heads)
        self.conv1d      = nn.Conv1d(self.qkv_dim, self.qkv_dim, linear_conv_kernel_dim,
                                      groups=self.qkv_dim, padding=linear_conv_kernel_dim - 1)
        self.out_proj    = RowParallelLinear(linear_num_value_heads * linear_value_head_dim, hidden_size)

        # SSM state parameters (per-head)
        self.A_log = nn.Parameter(torch.empty(linear_num_value_heads))
        self.A_log.weight_loader = default_weight_loader
        self.dt_bias = nn.Parameter(torch.empty(linear_num_value_heads))
        self.dt_bias.weight_loader = default_weight_loader

        self.norm = RMSNorm(linear_value_head_dim, eps=rms_norm_eps, qwen3_5_style=True)

    def forward(self, positions, hidden_states):
        # STUB: identity pass-through (will implement SSM in Phase 3)
        return hidden_states


# ── MLP (reuse Qwen3MLP structure) ─────────────────────────────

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


# ── Decoder Layer ──────────────────────────────────────────────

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


# ── Text Model ─────────────────────────────────────────────────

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


# ── Causal LM ──────────────────────────────────────────────────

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
