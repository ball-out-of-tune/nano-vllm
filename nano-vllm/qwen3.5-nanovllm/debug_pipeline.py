"""One-shot debug: QKV → QK Norm → RoPE → Attention — find where diff comes from."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.distributed as dist, torch.nn.functional as F
dist.init_process_group("gloo", "tcp://localhost:2328", world_size=1, rank=0)

MODEL_PATH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B"))
from transformers import AutoModelForCausalLM
print("Loading HF once...")
hf = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32, attn_implementation="eager").cpu()
cfg = hf.config; sd = hf.model.layers[3].self_attn.state_dict()
hd, nh, nkh = cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
prf = cfg.rope_parameters.get("partial_rotary_factor", 1.0)
rd = int(hd * prf); base = cfg.rope_parameters.get("rope_theta", 10000000)

torch.manual_seed(99)
x = torch.randn(1, 4, 1024)  # float32 to avoid dtype issues
pos = torch.arange(4)

# Step 1: QKV projection
print("\n1. QKV projection...")
qw, kw, vw = sd["q_proj.weight"], sd["k_proj.weight"], sd["v_proj.weight"]
q_full = F.linear(x, qw); q_raw, q_gate = q_full.chunk(2, -1)
q_raw = q_raw.view(1, 4, nh, hd)  # [1, 4, 8, 256]
k_raw = F.linear(x, kw).view(1, 4, nkh, hd)
v_raw = F.linear(x, vw).view(1, 4, nkh, hd)
print(f"   q shape={q_raw.shape}, k shape={k_raw.shape}")

# Step 2: QK Norm
print("2. QK Norm...")
def rms_norm(t, w, eps=1e-6):
    return (t.float() * (t.float().pow(2).mean(-1, keepdim=True) + eps).rsqrt() * w.float()).to(t.dtype)
q = rms_norm(q_raw, sd["q_norm.weight"])
k = rms_norm(k_raw, sd["k_norm.weight"])
print("   done")

# Step 3: RoPE — compare OUR cos/sin vs HF cos/sin
print("3. RoPE comparison...")
hf_rope = hf.model.rotary_emb  # shared across all layers
hf_cos, hf_sin = hf_rope(pos.unsqueeze(0), pos.unsqueeze(0))
hf_cos = hf_cos.squeeze(0).float()  # [4, 64]
hf_sin = hf_sin.squeeze(0).float()

from nanovllm.layers.rotary_embedding import get_rope
our_rope = get_rope(hd, rd, cfg.max_position_embeddings, base)
our_cs = our_rope.cos_sin_cache[pos]  # [4, 1, 64]
our_cos = our_cs[..., :32].squeeze(1)  # [4, 32]
our_sin = our_cs[..., 32:].squeeze(1)  # [4, 32]

# HF cos are [4, 64] with duplicated first half
cos_ok = torch.allclose(hf_cos[:, :32], our_cos, atol=1e-5)
sin_ok = torch.allclose(hf_sin[:, :32], our_sin, atol=1e-5)
print(f"   cos match: {cos_ok}")
print(f"   sin match: {sin_ok}")
print(f"   HF  cos[2,:5]:  {hf_cos[2,:5].tolist()}")
print(f"   Our cos[2,:5]:  {our_cos[2,:5].tolist()}")

# Step 4: Apply RoPE to Q,K using BOTH implementations and compare
print("4. RoPE application comparison...")

# Our RoPE
q_our = q.squeeze(0); k_our = k.squeeze(0)
with torch.no_grad():
    q_our_rope, k_our_rope = our_rope(pos, q_our, k_our)

# HF RoPE (manually using their formula with their cos/sin)
def hf_apply_rope(x, cos, sin):
    """HF apply_rotary_pos_emb: x*cos + rotate_half(x)*sin"""
    rotary_dim = cos.shape[-1]
    x_rot = x.float()[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]
    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    x_embed = x_rot * cos + rotate_half(x_rot) * sin
    return torch.cat((x_embed.to(x.dtype), x_pass), dim=-1)

q_hf_rope = hf_apply_rope(q_our, hf_cos.unsqueeze(0), hf_sin.unsqueeze(0))
k_hf_rope = hf_apply_rope(k_our, hf_cos.unsqueeze(0), hf_sin.unsqueeze(0))

q_rope_diff = (q_our_rope - q_hf_rope).abs().max().item()
k_rope_diff = (k_our_rope - k_hf_rope).abs().max().item()
print(f"   Q after RoPE diff: {q_rope_diff:.6f}")
print(f"   K after RoPE diff: {k_rope_diff:.6f}")

# Step 5: Full HF attention vs our manual attention
print("5. Full pipeline comparison...")
attn_mask = torch.ones(1, 4)
hf_pos = (hf_cos.unsqueeze(0), hf_sin.unsqueeze(0))
with torch.no_grad():
    hf_out, _ = hf.model.layers[3].self_attn(x, position_embeddings=hf_pos, attention_mask=attn_mask)

# Our manual: attention + gate + o_proj
def eager_attn(q, k, v, scale):
    q, k, v = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
    ratio = q.size(1) // k.size(1)
    k, v = k.repeat_interleave(ratio, 1), v.repeat_interleave(ratio, 1)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale).transpose(1, 2).squeeze(0)

attn_out = eager_attn(q_our_rope, k_our_rope, k_our_rope, scale=1.0/(hd**0.5))
gated = attn_out.flatten(1) * torch.sigmoid(q_gate.squeeze(0))
our_out = F.linear(gated, sd["o_proj.weight"]).unsqueeze(0)

final_diff = (our_out.float() - hf_out.float()).abs().max().item()
print(f"   Final diff: {final_diff:.6f}")
print(f"   {'✓ PASS' if final_diff < 1e-3 else '✗ FAIL — diff persists even with manual RoPE'}")
