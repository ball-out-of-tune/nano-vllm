"""Directly compare our cos/sin cache vs HF's, no forward() call."""
import sys; sys.path.insert(0, "nano-vllm")
import torch
from transformers import AutoModelForCausalLM
from nanovllm.layers.rotary_embedding import get_rope

MODEL_PATH = "Qwen3.5-0.8B"
hf = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=torch.float32, attn_implementation="eager").cpu()
cfg = hf.config

# Our RoPE
hd = cfg.head_dim  # 256
prf = cfg.rope_parameters.get("partial_rotary_factor", 1.0)
rd = int(hd * prf)  # 64
base = cfg.rope_parameters.get("rope_theta", 10000000)
our = get_rope(hd, rd, cfg.max_position_embeddings, base)

# HF RoPE cache
hf_rope = hf.model.rotary_emb
hf_cache = hf_rope.cos_sin_cache  # [max_pos, rotary_dim * 2]? or [max_pos, rotary_dim]?

# Our cache
our_cache = our.cos_sin_cache  # [max_pos, 1, rotary_dim]

print(f"HF  cache shape: {hf_cache.shape}")
print(f"Our cache shape: {our_cache.shape}")

# HF stores: cat((cos, sin), dim=-1)?
hf_half = hf_cache.shape[-1] // 2
hf_cos = hf_cache[:, :hf_half].float()
hf_sin = hf_cache[:, hf_half:].float()

# Our cache: [max_pos, 1, rotary_dim], cos=[0:half], sin=[half:]
our_half = our_cache.shape[-1] // 2
our_cos = our_cache[:, 0, :our_half].float()
our_sin = our_cache[:, 0, our_half:].float()

print(f"HF  cos shape: {hf_cos.shape}")
print(f"Our cos shape: {our_cos.shape}")

# Compare at position 3
p = 3
print(f"\nPosition {p}:")
print(f"  HF  cos[:5]:  {hf_cos[p,:5].tolist()}")
print(f"  Our cos[:5]:  {our_cos[p,:5].tolist()}")

cos_match = torch.allclose(hf_cos, our_cos, atol=1e-5)
sin_match = torch.allclose(hf_sin, our_sin, atol=1e-5)
print(f"\nCos match: {cos_match}")
print(f"Sin match: {sin_match}")
