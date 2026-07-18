"""Isolate: compare our vs HF Full Attention using SAME eager attention."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch
import torch.distributed as dist
import torch.nn.functional as F

import torch._dynamo
torch._dynamo.config.suppress_errors = True

if not dist.is_initialized():
    dist.init_process_group("nccl", "tcp://localhost:2332", world_size=1, rank=0)
torch.cuda.set_device(0)

MODEL_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B"
))

print("Loading HF model (CPU)...")
from transformers import AutoModelForCausalLM
hf_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=torch.bfloat16, attn_implementation="eager"
).cpu()
hf_config = hf_model.config
hf_layer = hf_model.model.layers[3]  # Layer 3, first Full Attention
hf_attn = hf_layer.self_attn
hf_sd = hf_attn.state_dict()

hidden_size = hf_config.hidden_size
num_heads = hf_config.num_attention_heads
num_kv_heads = hf_config.num_key_value_heads
head_dim = hf_config.head_dim
partial_rotary_factor = hf_config.rope_parameters.get("partial_rotary_factor", 1.0)
rotary_dim = int(head_dim * partial_rotary_factor)
print(f"heads={num_heads}, kv_heads={num_kv_heads}, head_dim={head_dim}, rotary_dim={rotary_dim}")

# ── Shared input ──────────────────────────────────────────
torch.manual_seed(42)
seq_len = 8
hidden_states = torch.randn(1, seq_len, hidden_size, dtype=torch.bfloat16)
positions = torch.arange(seq_len)

# Weights (bf16, shared)
qw = hf_sd["q_proj.weight"].to(torch.bfloat16).cuda()
kw = hf_sd["k_proj.weight"].to(torch.bfloat16).cuda()
vw = hf_sd["v_proj.weight"].to(torch.bfloat16).cuda()
ow = hf_sd["o_proj.weight"].to(torch.bfloat16).cuda()
qnw = hf_sd["q_norm.weight"].to(torch.bfloat16).cuda()
knw = hf_sd["k_norm.weight"].to(torch.bfloat16).cuda()

# ── Shared Q/K/V projection + Reshape (both sides use same code) ──
def project_and_reshape(hs):
    """Common QKV projection used by both sides."""
    # hs: [1, seq_len, hidden_size]
    # Q proj: output [4096] = Q[2048] + gate[2048]
    q_full = F.linear(hs, qw)  # [1, seq_len, 4096]
    q, q_gate = q_full.chunk(2, dim=-1)  # each [1, seq_len, 2048]
    q = q.view(1, seq_len, num_heads, head_dim)  # [1, seq_len, 8, 256]
    k = F.linear(hs, kw).view(1, seq_len, num_kv_heads, head_dim)  # [1, seq_len, 2, 256]
    v = F.linear(hs, vw).view(1, seq_len, num_kv_heads, head_dim)

    # QK Norm: RMSNorm(head_dim) — x * weight / rms(x)
    def rms_norm(x, w):
        rms = (x.float().pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()
        return (x.float() * rms * w.float()).to(x.dtype)

    q = rms_norm(q, qnw)
    k = rms_norm(k, knw)
    return q, k, v, q_gate

q, k, v, q_gate = project_and_reshape(hidden_states.cuda())

# ── RoPE (use SAME cos/sin for BOTH sides, from our RoPE) ──
from nanovllm.layers.rotary_embedding import get_rope
rope = get_rope(head_dim, rotary_dim, hf_config.max_position_embeddings,
                hf_config.rope_parameters.get("rope_theta", 10000000))
rope.cos_sin_cache = rope.cos_sin_cache.cuda()

with torch.no_grad():
    q_rope, k_rope = rope(positions.cuda(),
                          q.squeeze(0),  # [seq_len, 8, 256]
                          k.squeeze(0))  # [seq_len, 2, 256]
q_rope = q_rope.unsqueeze(0)  # [1, seq_len, 8, 256]
k_rope = k_rope.unsqueeze(0)  # [1, seq_len, 2, 256]

# ── BOTH sides use EAGER attention ─────────────────────────
def eager_attention(q, k, v):
    """Same scaled_dot_product_attention for both."""
    # q: [1, seq_len, 8, 256]
    # k,v: [1, seq_len, 2, 256]
    # Expand KV heads for GQA: repeat k,v from 2 → 8 heads
    q = q.transpose(1, 2)  # [1, 8, seq_len, 256]
    k = k.transpose(1, 2)  # [1, 2, seq_len, 256]
    v = v.transpose(1, 2)  # [1, 2, seq_len, 256]

    # Repeat KV to match Q heads (GQA)
    ratio = q.size(1) // k.size(1)  # 8/2 = 4
    k = k.repeat_interleave(ratio, dim=1)  # [1, 8, seq_len, 256]
    v = v.repeat_interleave(ratio, dim=1)

    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0/(head_dim**0.5))
    o = o.transpose(1, 2)  # [1, seq_len, 8, 256]
    return o

attn_out = eager_attention(q_rope, k_rope, v)  # [1, seq_len, 8, 256]
attn_out_flat = attn_out.flatten(2)  # [1, seq_len, 2048]

# ── Output gate + O projection ─────────────────────────────
out_gated = attn_out_flat * torch.sigmoid(q_gate.to(attn_out_flat.device))
our_out = F.linear(out_gated, ow)  # [1, seq_len, hidden_size]

# ── HF side: run the full attention with SAME position_embeddings ──
hf_attn_cuda = hf_attn.cuda()
# Get RoPE cos/sin
hf_rope = hf_model.model.rotary_emb
hf_cos, hf_sin = hf_rope(positions.unsqueeze(0), positions.unsqueeze(0))
hf_pos_emb = (hf_cos.cuda(), hf_sin.cuda())

with torch.no_grad():
    hf_out, _ = hf_attn_cuda(hidden_states.cuda(),
                             position_embeddings=hf_pos_emb,
                             attention_mask=torch.ones(1, seq_len, device="cuda"))

# ── Compare ─────────────────────────────────────────────────
diff = (our_out.float() - hf_out.float()).abs().max().item()
cos_sim = F.cosine_similarity(our_out.float().flatten().unsqueeze(0),
                               hf_out.float().flatten().unsqueeze(0)).item()

print(f"\nMax diff:   {diff:.6f}  {'✓ PASS' if diff < 1e-3 else '✗ FAIL'}")
print(f"Cosine sim: {cos_sim:.6f}  {'✓ PASS' if cos_sim > 0.999 else '✗ FAIL'}")

if diff < 1e-3:
    print("\n*** Both sides match! flash_attn is NOT the issue. ***")
else:
    print("\nDifferences remain even with same eager attention.")
    print("Next: compare pre-RoPE Q/K/V to see if projection/norm matches.")

# ── Also compare pre-RoPE Q/K/V ────────────────────────────
hf_attn_cpu = hf_attn.cpu()
hf_q_full_cpu = F.linear(hidden_states, hf_sd["q_proj.weight"])
hf_q_cpu, hf_q_gate_cpu = hf_q_full_cpu.chunk(2, dim=-1)
hf_q_cpu = hf_q_cpu.view(1, seq_len, num_heads, head_dim)

with torch.no_grad():
    q_pre_rope = q.cpu()

q_pre_diff = (q_pre_rope.float() - hf_q_cpu.float()).abs().max().item()
print(f"\nPre-RoPE Q diff (CPU): {q_pre_diff:.6f}  {'✓' if q_pre_diff < 1e-3 else '✗ projection/norm differs!'}")
