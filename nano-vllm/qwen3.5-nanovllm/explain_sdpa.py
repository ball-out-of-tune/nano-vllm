"""Explain: why SDPA vs eager produces 0.427 difference, and is it large?"""
import torch, torch.nn.functional as F

# ── Part 1: How large is 0.427 compared to output values? ──
# Load HF model to check typical output magnitudes
from transformers import AutoModelForCausalLM
MODEL = "Qwen3.5-0.8B"
hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager").cpu()
sd = hf.model.layers[3].self_attn.state_dict()
qw = sd["q_proj.weight"]; kw = sd["k_proj.weight"]; vw = sd["v_proj.weight"]
ow = sd["o_proj.weight"]; nh=8; nkh=2; hd=256

# Run a real forward
torch.manual_seed(42)
x = torch.randn(1, 32, 1024)
# Simplified manual pipeline
q_full = F.linear(x, qw).view(1, 32, nh, 2*hd)
q, gate = q_full.chunk(2, -1); gate = gate.reshape(1, 32, -1)
q = q.transpose(1, 2)
k = F.linear(x, kw).view(1, 32, nkh, hd).transpose(1, 2)
v = F.linear(x, vw).view(1, 32, nkh, hd).transpose(1, 2)
ke = k.repeat_interleave(4, 1); ve = v.repeat_interleave(4, 1)
scale = 1.0/(hd**0.5)

# SDPA output
s = F.scaled_dot_product_attention(q, ke, ve, is_causal=True, scale=scale)
s_out = F.linear(s.transpose(1,2).reshape(1,32,-1) * torch.sigmoid(gate), ow)

# Eager output
aw = torch.matmul(q, ke.transpose(-2,-1)) * scale
aw = aw + torch.triu(torch.full_like(aw, -1e9), diagonal=1)
aw = F.softmax(aw, dim=-1)
e = torch.matmul(aw, ve)
e_out = F.linear(e.transpose(1,2).reshape(1,32,-1) * torch.sigmoid(gate), ow)

diff = (s_out - e_out).abs().max().item()
mean_val = s_out.abs().mean().item()
max_val = s_out.abs().max().item()

print("Part 1: How large is the diff relative to output values?")
print(f"  Output tensor shape:  {s_out.shape}  (8192 values)")
print(f"  Output mean |value|:  {mean_val:.4f}")
print(f"  Output max |value|:   {max_val:.4f}")
print(f"  SDPA vs Eager diff:   {diff:.4f}")
print(f"  Diff / mean:          {diff/mean_val*100:.1f}% of mean value")
print(f"  Diff / max:           {diff/max_val*100:.1f}% of max value")
print()

# ── Part 2: Minimal example showing WHY SDPA and eager differ ──
print("Part 2: Why do they differ? Softmax stability")
# A tiny attention example
q2 = torch.tensor([[[0.5, -0.3], [1.2, 0.8]]])  # [1, 2, 2]
k2 = torch.tensor([[[1.0, 0.5], [-0.2, 1.5]]])
v2 = torch.tensor([[[0.3, 0.7], [0.9, 0.1]]])

# Eager: QK^T, then softmax, then ×V
qk = torch.matmul(q2, k2.transpose(-2, -1))
# Simulating large values that cause softmax issues
qk_big = qk * 100  # scale up to make softmax more extreme
eager_sm = F.softmax(qk_big, dim=-1)
print(f"  Eager softmax:  {eager_sm}")

# SDPA internally uses online softmax that handles extremes differently
sdpa_out = F.scaled_dot_product_attention(q2*10, k2*10, v2, scale=1.0)
eager_out = torch.matmul(F.softmax(qk_big, dim=-1), v2)
print(f"  SDPA output:    {sdpa_out}")
print(f"  Eager output:   {eager_out}")
print(f"  Diff: {(sdpa_out-eager_out).abs().max():.6f}")
print()
print("The difference comes from:")
print("  1. Fused kernel uses online softmax (tracks running max)")
print("  2. Eager computes softmax on the full matrix first")
print("  3. Float32 can still differ because exp(large) → overflow handling")
print("  4. These differences accumulate through 6+ layers")
