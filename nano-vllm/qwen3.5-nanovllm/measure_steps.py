"""Compare bf16 vs float32 precision in Full Attention pipeline."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.nn.functional as F

from transformers import AutoModelForCausalLM
MODEL = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B"))
hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager").cpu()
sd = hf.model.layers[3].self_attn.state_dict()
cfg = hf.config; nh, nkh, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
rd = int(hd * 0.25)

qw=sd["q_proj.weight"]; kw=sd["k_proj.weight"]; vw=sd["v_proj.weight"]; ow=sd["o_proj.weight"]
qnw=sd["q_norm.weight"].float(); knw=sd["k_norm.weight"].float()

torch.manual_seed(42); x_f32 = torch.randn(128, 1024); x_bf16 = x_f32.to(torch.bfloat16)

def qwen35_norm(t, w):
    return (t.float()*torch.rsqrt(t.float().pow(2).mean(-1,keepdim=True)+1e-6)*(1.0+w.float())).to(t.dtype)

def run_pipeline(x, qw, kw, vw, ow, qnw, knw):
    q_full = F.linear(x, qw).view(1, x.size(0), nh, 2*hd)
    q, gate = q_full.chunk(2, -1); gate = gate.reshape(1, x.size(0), -1)
    q = qwen35_norm(q, qnw).transpose(1,2)
    k = qwen35_norm(F.linear(x,kw).view(1,x.size(0),nkh,hd), knw).transpose(1,2)
    v = F.linear(x,vw).view(1,x.size(0),nkh,hd).transpose(1,2)
    # RoPE — use our module directly
    pos = torch.arange(x.size(0))
    from nanovllm.layers.rotary_embedding import get_rope
    rope = get_rope(hd, rd, cfg.max_position_embeddings, cfg.rope_parameters.get("rope_theta",10000000))
    q2d = q.squeeze(0)  # [8, seq, 256] → our module expects [N, heads, dim] = [seq, 8, 256]
    k2d = k.squeeze(0)  # [2, seq, 256] → [seq, 2, 256]
    q2d = q2d.transpose(0, 1)  # → [seq, 8, 256]
    k2d = k2d.transpose(0, 1)  # → [seq, 2, 256]
    with torch.no_grad():
        q2d, k2d = rope(pos, q2d, k2d)
    q = q2d.transpose(0, 1).unsqueeze(0).to(x.dtype)  # → [1, 8, seq, 256]
    k = k2d.transpose(0, 1).unsqueeze(0).to(x.dtype)
    # SDPA
    r = q.size(1)//k.size(1); ke=k.repeat_interleave(r,1); ve=v.repeat_interleave(r,1)
    attn = F.scaled_dot_product_attention(q, ke, ve, is_causal=True, scale=1.0/(hd**0.5))
    attn = attn.transpose(1,2).reshape(1, x.size(0), -1) * torch.sigmoid(gate)
    return F.linear(attn, ow)

out_f32 = run_pipeline(x_f32, qw, kw, vw, ow, qnw, knw)
out_bf16 = run_pipeline(x_bf16, qw.to(torch.bfloat16), kw.to(torch.bfloat16),
                         vw.to(torch.bfloat16), ow.to(torch.bfloat16),
                         qnw.to(torch.bfloat16), knw.to(torch.bfloat16))

# Also run both in float32 to get the "golden" baseline
out_f32_b = run_pipeline(x_f32, qw, kw, vw, ow, qnw, knw)  # same, deterministic
fp32_self_diff = (out_f32 - out_f32_b).abs().max().item()    # should be 0
fp32_vs_bf16 = (out_f32.float() - out_bf16.float()).abs().max().item()

# SDPA vs eager in both precisions
x4d = out_f32.view(1, 128, nh, hd).transpose(1,2)  # dummy for attention test
qa = torch.randn(1, 8, 128, 256)
ka = torch.randn(1, 8, 128, 256); va = torch.randn(1, 8, 128, 256)
scale = 1.0/(hd**0.5)
s32 = F.scaled_dot_product_attention(qa, ka, va, is_causal=True, scale=scale)
aw32 = torch.matmul(qa, ka.transpose(-2,-1)) * scale
aw32 = aw32 + torch.triu(torch.full_like(aw32, -1e9), diagonal=1)
e32 = torch.matmul(F.softmax(aw32, -1), va)
sdpa_vs_eager_fp32 = (s32-e32).abs().max().item()

qa16 = qa.to(torch.bfloat16); ka16=ka.to(torch.bfloat16); va16=va.to(torch.bfloat16)
s16 = F.scaled_dot_product_attention(qa16, ka16, va16, is_causal=True, scale=scale)
aw16 = torch.matmul(qa16.float(), ka16.float().transpose(-2,-1)) * scale
aw16 = aw16 + torch.triu(torch.full_like(aw16, -1e9), diagonal=1)
e16 = torch.matmul(F.softmax(aw16,-1).to(torch.bfloat16), va16.float()).to(torch.bfloat16)
sdpa_vs_eager_bf16 = (s16.float()-e16.float()).abs().max().item()

print("Precision comparison:")
print(f"  float32 self-consistency:  {fp32_self_diff:.2e}  (should be 0)")
print(f"  float32 pipeline diff:     {fp32_vs_bf16:.6f}  (should be tiny)")
print(f"  SDPA vs Eager (float32):   {sdpa_vs_eager_fp32:.2e}")
print(f"  SDPA vs Eager (bf16):      {sdpa_vs_eager_bf16:.6f}")
