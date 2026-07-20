"""Prove: is the 0.29 diff from SDPA vs eager, or something else?"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.nn.functional as F, torch.nn as nn

MODEL = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B"))
from transformers import AutoModelForCausalLM
hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager").cpu()
sd = hf.model.layers[3].self_attn.state_dict(); cfg = hf.config
hd, nh, nkh = cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads; rd = int(hd * 0.25)

# Same input (float32 CPU)
torch.manual_seed(42); x = torch.randn(1, 4, 1024); pos = torch.arange(4)
qw=sd["q_proj.weight"]; kw=sd["k_proj.weight"]; vw=sd["v_proj.weight"]; ow=sd["o_proj.weight"]
qnw=sd["q_norm.weight"].float(); knw=sd["k_norm.weight"].float()

# HF RoPE cos
hf_cos, hf_sin = hf.model.rotary_emb(pos.float().unsqueeze(0), pos.unsqueeze(0))

def qwen35_norm(t, w):
    return (t.float()*torch.rsqrt(t.float().pow(2).mean(-1,keepdim=True)+1e-6)*(1.0+w.float())).to(t.dtype)

# HF actual forward
hf_attn = hf.model.layers[3].self_attn
with torch.no_grad():
    hf_out, _ = hf_attn(x, position_embeddings=(hf_cos, hf_sin), attention_mask=torch.ones(1,4))

# Build Q,K,V,gate,cos,sin exactly as HF does internally
q_full = F.linear(x, qw).view(1,4,nh,2*hd)
q_man, gate_man = q_full.chunk(2,-1); gate_man = gate_man.reshape(1,4,-1)
q_man = qwen35_norm(q_man, qnw).transpose(1,2)
k_man = qwen35_norm(F.linear(x,kw).view(1,4,nkh,hd), knw).transpose(1,2)
v_man = F.linear(x,vw).view(1,4,nkh,hd).transpose(1,2)

from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
q_man, k_man = apply_rotary_pos_emb(q_man, k_man, hf_cos, hf_sin)

# Compare SDPA vs eager
class Dummy(nn.Module):
    def __init__(self, s, hd, grp):
        super().__init__(); self.scaling=s; self.head_dim=hd; self.num_key_value_groups=grp
dummy = Dummy(1.0/(hd**0.5), hd, nh//nkh)

import transformers.models.qwen3_5.modeling_qwen3_5 as mq
attn_eager, _ = mq.eager_attention_forward(dummy, q_man, k_man, v_man,
    attention_mask=None, scaling=dummy.scaling, dropout=0.0, is_causal=True)

r = q_man.size(1)//k_man.size(1); ke=k_man.repeat_interleave(r,1); ve=v_man.repeat_interleave(r,1)
attn_sdpa = F.scaled_dot_product_attention(q_man, ke, ve, is_causal=True, scale=dummy.scaling)

# (eager and SDPA have different layout — can't directly compare)
# eager_diff = ...  # skipped, focus on final pipeline comparisons

# Final — careful: eager returns [B,S,H,D], SDPA returns [B,H,S,D]
gate_val = torch.sigmoid(gate_man)  # [1,4,2048]

# Eager: already [B,S,H,D]=[1,4,8,256], reshape directly
out_eager = F.linear(attn_eager.reshape(1,4,-1) * gate_val, ow)

# SDPA: [B,H,S,D]=[1,8,4,256], need transpose first
out_sdpa = F.linear(attn_sdpa.transpose(1,2).reshape(1,4,-1) * gate_val, ow)

# HF actual output
hf_out_2, _ = hf_attn(x, position_embeddings=(hf_cos, hf_sin), attention_mask=torch.ones(1,4))

print(f"SDPA pipeline vs HF actual: {(out_sdpa-hf_out_2).abs().max():.2e}")
print(f"Eager pipeline vs HF actual: {(out_eager-hf_out_2).abs().max():.2e}")
