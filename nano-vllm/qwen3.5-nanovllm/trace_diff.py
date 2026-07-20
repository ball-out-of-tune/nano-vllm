"""Trace: replicate HF's Qwen3_5Attention.forward step by step, compare with ours."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.nn.functional as F

# Load HF weights and config once
from transformers import AutoModelForCausalLM
MODEL = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B"))
hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager").cpu()
sd = hf.model.layers[3].self_attn.state_dict()
cfg = hf.config
hd, nh, nkh, hs = cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size
prf = cfg.rope_parameters.get("partial_rotary_factor", 1.0); rd = int(hd * prf)
rt = cfg.rope_parameters.get("rope_theta", 10000000)

# Shared input
torch.manual_seed(42)
x = torch.randn(1, 4, hs)  # [batch=1, seq_len=4, hidden=1024]
pos = torch.arange(4)
am = torch.ones(1, 4)
input_shape = x.shape[:-1]  # (1, 4)
hidden_shape = (*input_shape, -1, hd)  # (1, 4, -1, 256)

# Shared cos/sin (our RoPE, NeoX format, duplicated for HF)
from nanovllm.layers.rotary_embedding import get_rope
rope = get_rope(hd, rd, cfg.max_position_embeddings, rt)
cs = rope.cos_sin_cache[pos]  # [4, 1, 64]
oc = cs[:, 0, :32].float(); os_ = cs[:, 0, 32:].float()
cos_hf = torch.cat([oc, oc], -1).unsqueeze(0)  # [1, 4, 64]
sin_hf = torch.cat([os_, os_], -1).unsqueeze(0)

# Shared weights
qw = sd["q_proj.weight"]; kw = sd["k_proj.weight"]; vw = sd["v_proj.weight"]
ow = sd["o_proj.weight"]; qnw = sd["q_norm.weight"].float(); knw = sd["k_norm.weight"].float()

def test(name, ours, hf_ref):
    d = (ours.float() - hf_ref.float()).abs().max().item()
    ok = d < 1e-5
    marker = "✓" if ok else "✗ DIFF FOUND HERE"
    print(f"  {name:50s} diff={d:.2e}  {marker}")
    return ok

# ── HF code replicated exactly from modeling_qwen3_5.py:680-720 ──

print("=== Step 1: QKV projection (matmul) ===")
q_full_hf = F.linear(x, qw)   # [1,4,4096]
k_hf = F.linear(x, kw)          # [1,4,512]
v_hf = F.linear(x, vw)          # [1,4,512]

# Our equivalent
q_full_ours = F.linear(x, qw)
k_ours = F.linear(x, kw)
v_ours = F.linear(x, vw)
test("Q proj", q_full_ours, q_full_hf)
test("K proj", k_ours, k_hf)
test("V proj", v_ours, v_hf)

print("\n=== Step 2: Q/gate split + reshape (HF pattern) ===")
# HF: q = self.q_proj(x).view(*input_shape, -1, self.head_dim * 2)
#     q, gate = torch.chunk(q, 2, dim=-1)
q_4d = q_full_hf.view(*input_shape, -1, hd * 2)  # [1,4,8,512]
q_hf_raw, gate_hf = torch.chunk(q_4d, 2, dim=-1)  # each [1,4,8,256]
gate_hf = gate_hf.reshape(*input_shape, -1)         # → [1,4,2048]

# Our (FIXED): view then chunk — matches HF interleaved layout
# q.view(-1, num_heads, 2*head_dim).chunk(2, -1)
q_gate_ours = q_full_ours.view(1, 4, nh, 2 * hd)   # [1,4,8,512]
q_ours_raw, gate_ours = q_gate_ours.chunk(2, dim=-1)  # each [1,4,8,256]
gate_ours = gate_ours.reshape(1, 4, -1)                # [1,4,2048]

test("Q (content part)", q_ours_raw, q_hf_raw)
test("Gate", gate_ours, gate_hf)

print("\n=== Step 3: K/V reshape (HF pattern) ===")
k_hf_r = k_hf.view(*input_shape, -1, hd)  # [1,4,2,256]
v_hf_r = v_hf.view(*input_shape, -1, hd)  # [1,4,2,256]

k_ours_r = k_ours.view(1, 4, nkh, hd)  # [1,4,2,256]
v_ours_r = v_ours.view(1, 4, nkh, hd)  # [1,4,2,256]
test("K reshape", k_ours_r, k_hf_r)
test("V reshape", v_ours_r, v_hf_r)

print("\n=== Step 4: QK Norm (Qwen3.5: x*(1+w)/rms, w init=0) ===")
def hf_qwen35_norm(t, w, eps=1e-6):
    return (t.float() * torch.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).to(t.dtype)

# HF: q_norm on [B,S,heads,dim], then transpose(1,2)
q_hf_n = hf_qwen35_norm(q_hf_raw, qnw)  # [1,4,8,256]
q_hf_n = q_hf_n.transpose(1, 2)           # → [1,8,4,256]
k_hf_n = hf_qwen35_norm(k_hf_r, knw).transpose(1, 2)
v_hf_t = v_hf_r.transpose(1, 2)           # [1,2,4,256]

# Our: q_norm on [N, heads, dim] (3D), same formula
q_ours_n = hf_qwen35_norm(q_ours_raw, qnw)  # [1,4,8,256]
q_ours_n = q_ours_n.transpose(1, 2)          # → [1,8,4,256]
k_ours_n = hf_qwen35_norm(k_ours_r, knw).transpose(1, 2)
v_ours_t = v_ours_r.transpose(1, 2)

test("Q after norm", q_ours_n, q_hf_n)
test("K after norm", k_ours_n, k_hf_n)
test("V transpose", v_ours_t, v_hf_t)

print("\n=== Step 5: RoPE (HF apply_rotary_pos_emb) ===")
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
q_hf_rp, k_hf_rp = apply_rotary_pos_emb(q_hf_n, k_hf_n, cos_hf, sin_hf)

# Our RoPE
qf = q_ours_n.squeeze(0)  # [8,4,256] — wait, that's wrong. q_ours_n is [1,8,4,256]
# Actually q_ours_n is [1,8,4,256]. Our rope expects [N, heads, dim] = [4,8,256]
# We need to reshape for our 3D format
q_ours_rp_flat = q_ours_n.squeeze(0).transpose(0, 1)  # [4,8,256]
k_ours_rp_flat = k_ours_n.squeeze(0).transpose(0, 1)  # [4,2,256]
with torch.no_grad():
    q_ours_rp_2d, k_ours_rp_2d = rope(pos, q_ours_rp_flat, k_ours_rp_flat)
# Back to HF format: [N, heads, dim] → [heads, N, dim] → [1, heads, N, dim]
q_ours_rp = q_ours_rp_2d.transpose(0, 1).unsqueeze(0)  # [1,8,4,256]
k_ours_rp = k_ours_rp_2d.transpose(0, 1).unsqueeze(0)  # [1,2,4,256]

test("Q after RoPE", q_ours_rp, q_hf_rp)
test("K after RoPE", k_ours_rp, k_hf_rp)

print("\n=== Step 6: Attention (HF eager_attention_forward vs our SDPA) ===")
# HF: eager_attention_forward(module, q, k, v, attention_mask, scaling=..., ...)
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
attn_mask_converter = AttentionMaskConverter(is_causal=True)
causal_mask = attn_mask_converter.to_causal_4d(
    1, 4, 4, x.dtype, x.device)

def hf_eager_attn(q, k, v, mask, scale):
    """Replicate HF eager_attention_forward exactly."""
    # GQA: repeat KV to match Q heads
    n_rep = q.size(1) // k.size(1)  # 8/2 = 4
    if n_rep > 1:
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)
    attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
    if mask is not None:
        attn_weights = attn_weights + mask
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(attn_weights, v)

scale = 1.0 / (hd ** 0.5)
attn_hf = hf_eager_attn(q_hf_rp, k_hf_rp, v_hf_t, causal_mask, scale)  # [1,8,4,256]

# Our SDPA
q4 = q_ours_rp; k4 = k_ours_rp; v4 = v_ours_t
r = q4.size(1) // k4.size(1); k4 = k4.repeat_interleave(r, 1); v4 = v4.repeat_interleave(r, 1)
attn_ours = F.scaled_dot_product_attention(q4, k4, v4, is_causal=True, scale=scale)

test("Attention output", attn_ours, attn_hf)

print("\n=== Step 7: Reshape + gate + o_proj ===")
# HF: output.reshape(*input_shape, -1).contiguous() then gate then o_proj
attn_hf_flat = attn_hf.reshape(*input_shape, -1).contiguous()  # [1,4,2048]
hf_final = F.linear(attn_hf_flat * torch.sigmoid(gate_hf), ow)

attn_ours_flat = attn_ours.reshape(*input_shape, -1).contiguous()
ours_final = F.linear(attn_ours_flat * torch.sigmoid(gate_ours), ow)

test("After gate", attn_ours_flat * torch.sigmoid(gate_ours), attn_hf_flat * torch.sigmoid(gate_hf))
test("Final output", ours_final, hf_final)
