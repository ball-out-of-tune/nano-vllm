import torch
from transformers import AutoModelForCausalLM
hf = AutoModelForCausalLM.from_pretrained("Qwen3.5-0.8B", dtype=torch.float32, attn_implementation="eager").cpu()
r = hf.model.rotary_emb
print("inv_freq[:5]:", r.inv_freq[:5].tolist())
print("attention_scaling:", getattr(r, "attention_scaling", "NOT FOUND"))
print("mrope_section:", r.mrope_section)
print()

# Manual cos for position 3
pos_val = torch.tensor([3.0])
freqs = r.inv_freq.float() * pos_val.unsqueeze(1)  # [1, 32]
freqs_3d = freqs.unsqueeze(0).expand(3, 1, 32)
freqs_t = r.apply_interleaved_mrope(freqs_3d, r.mrope_section)  # [1, 32]
emb = torch.cat((freqs_t, freqs_t), dim=-1)  # [1, 64]
cos_manual = (emb.cos() * r.attention_scaling).float()
print("Manual cos[3,:5]:", cos_manual[0,:5].tolist())

# Forward call
pos = torch.arange(8).unsqueeze(0)  # [1, 8]
cos_fwd, sin_fwd = r(pos, pos)
print("Forward cos shape:", cos_fwd.shape)
print("Forward cos[0,3,:5]:", cos_fwd[0,3,:5].tolist())
