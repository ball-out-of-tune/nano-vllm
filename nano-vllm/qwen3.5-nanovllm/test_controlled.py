"""Meaningful test: compare our FullAttn vs HF attn — SAME weights, SAME cos/sin."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.distributed as dist, torch.nn.functional as F
import torch._dynamo; torch._dynamo.config.suppress_errors = True
dist.init_process_group("nccl", "tcp://localhost:2298", world_size=1, rank=0)
torch.cuda.set_device(0)

MODEL = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B"))
print("Loading HF (float32 for exact comparison)...")
from transformers import AutoModelForCausalLM
hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager").cpu()
sd = hf.model.layers[3].self_attn.state_dict()
cfg = hf.config
hd, nh, nkh, hs = cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size
prf = cfg.rope_parameters.get("partial_rotary_factor", 1.0)
rd = int(hd * prf)  # 64

# ── Shared inputs ────────────────────────────────────────────
torch.manual_seed(42)
x = torch.randn(1, 8, hs)        # float32 input
pos = torch.arange(8)             # positions 0..7
am = torch.ones(1, 8)             # attention mask

# ── Shared weights ───────────────────────────────────────────
qw=sd["q_proj.weight"]; kw=sd["k_proj.weight"]; vw=sd["v_proj.weight"]
ow=sd["o_proj.weight"]; qnw=sd["q_norm.weight"]; knw=sd["k_norm.weight"]

# ── Shared cos/sin (from OUR RoPE) ───────────────────────────
from nanovllm.layers.rotary_embedding import get_rope
rope = get_rope(hd, rd, cfg.max_position_embeddings, cfg.rope_parameters.get("rope_theta", 10000000))
cs = rope.cos_sin_cache[pos]  # [8, 1, 64]
our_cos = cs[:, 0, :32]       # [8, 32]  — NeoX format
our_sin = cs[:, 0, 32:]       # [8, 32]
# HF expect cos/sin [batch, seq_len, rotary_dim] = [1, 8, 64], duplicated NeoX
cos_hf = torch.cat([our_cos, our_cos], dim=-1).unsqueeze(0)  # [1, 8, 64]
sin_hf = torch.cat([our_sin, our_sin], dim=-1).unsqueeze(0)

print(f"Our RoPE cos[3,:5]: {our_cos[3,:5].tolist()}")

# Compare: our cos vs HF's own RoPE cos
hf_rope = hf.model.rotary_emb
hf_cos_raw, hf_sin_raw = hf_rope(pos.float().unsqueeze(0), pos.unsqueeze(0))
print(f"HF RoPE cos shape: {hf_cos_raw.shape}")  # Should be [3, 1, 8, 64] or [1, 8, 64]?
print(f"HF cos[0,3,:5]: {hf_cos_raw[0, 3, :5].tolist() if hf_cos_raw.ndim>=3 else hf_cos_raw[3,:5].tolist()}")

# ── Our manual pipeline ─────────────────────────────────────
def rms_norm(x, w):
    # Qwen3.5: (1+w) formula with zero-init weights
    return (x.float() * (x.float().pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt() * (1.0 + w.float())).to(x.dtype)

# Proj + reshape
q_full = F.linear(x, qw)          # [1, 8, 4096]
q_raw, q_gate = q_full.chunk(2, -1)  # [1,8,2048], [1,8,2048]
q = q_raw.view(1, 8, nh, hd)      # [1, 8, 8, 256]
k = F.linear(x, kw).view(1, 8, nkh, hd)  # [1, 8, 2, 256]
v = F.linear(x, vw).view(1, 8, nkh, hd)

# QK Norm + RoPE
q = rms_norm(q, qnw); k = rms_norm(k, knw)
qf = q.squeeze(0); kf = k.squeeze(0)
with torch.no_grad():
    q, k = rope(pos, qf, kf)
q = q.unsqueeze(0); k = k.unsqueeze(0)

# SDPA (same as HF eager)
q_t = q.transpose(1,2); k_t = k.transpose(1,2); v_t = v.transpose(1,2)
r = q_t.size(1)//k_t.size(1); k_t=k_t.repeat_interleave(r,1); v_t=v_t.repeat_interleave(r,1)
attn_out = F.scaled_dot_product_attention(q_t,k_t,v_t, is_causal=True, scale=1.0/(hd**0.5))
attn_out = attn_out.transpose(1,2).flatten(2)  # [1, 8, 2048]

# Gate + O proj
our_final = F.linear(attn_out * torch.sigmoid(q_gate), ow)

# ── HF reference ─────────────────────────────────────────────
hf_attn = hf.model.layers[3].self_attn
with torch.no_grad():
    hf_final, _ = hf_attn(x, position_embeddings=(cos_hf, sin_hf), attention_mask=am)

# ── Compare ──────────────────────────────────────────────────
d = (our_final - hf_final).abs().max().item()
print(f"\nOur vs HF (shared cos/sin): max_diff={d:.6f}")

# Also compare: our manual vs our Qwen3_5FullAttention module
from nanovllm.models.qwen3_5 import Qwen3_5FullAttention
old_dt = torch.get_default_dtype(); torch.set_default_dtype(torch.float32)
our_mod = Qwen3_5FullAttention(hs,nh,nkh,hd, cfg.max_position_embeddings, cfg.rms_norm_eps,
                                cfg.rope_parameters.get("rope_theta",10000000), prf)
torch.set_default_dtype(old_dt)
for a,b in [("q_proj","q_proj"),("k_proj","k_proj"),("v_proj","v_proj"),
            ("o_proj","o_proj"),("q_norm","q_norm"),("k_norm","k_norm")]:
    getattr(our_mod, a).weight.data.copy_(sd[f"{b}.weight"])

from nanovllm.utils.context import set_context, reset_context
cu = torch.tensor([0, 8], dtype=torch.int32)
set_context(is_prefill=True, cu_seqlens_q=cu, cu_seqlens_k=cu,
            max_seqlen_q=8, max_seqlen_k=8,
            slot_mapping=torch.zeros(8, dtype=torch.int32))
with torch.no_grad():
    mod_out = our_mod(pos, x.squeeze(0)).unsqueeze(0)
reset_context()

d_mod = (mod_out.float() - our_final.float()).abs().max().item()
print(f"Our manual vs Our module (same RoPE): max_diff={d_mod:.6f}  {'MATCH' if d_mod<1e-5 else 'DIFF'}")

print(f"\nNote: Our module uses flash_attn internally (bf16). Manual uses SDPA (float32).")
print(f"If manual==module, Full Attention implementation is verified.")
