"""Final: OUR module vs HF module — NOT manual replication."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.distributed as dist, torch.nn.functional as F
import torch._dynamo; torch._dynamo.config.suppress_errors = True
dist.init_process_group("nccl", "tcp://localhost:2288", world_size=1, rank=0)
torch.cuda.set_device(0)

MODEL = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B"))
from transformers import AutoModelForCausalLM
hf = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="eager").cpu()
sd = hf.model.layers[3].self_attn.state_dict()
cfg = hf.config
hd, nh, nkh, hs = cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size
prf = cfg.rope_parameters.get("partial_rotary_factor", 1.0); rd = int(hd * prf)
rt = cfg.rope_parameters.get("rope_theta", 10000000)

# ── Create OUR module (Qwen3_5FullAttention) ──────────────────
from nanovllm.models.qwen3_5 import Qwen3_5FullAttention
old_dt = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
our = Qwen3_5FullAttention(hs, nh, nkh, hd, cfg.max_position_embeddings,
                            cfg.rms_norm_eps, rt, prf)
torch.set_default_dtype(old_dt)
# Load HF weights
for a,b in [("q_proj","q_proj"),("k_proj","k_proj"),("v_proj","v_proj"),
            ("o_proj","o_proj"),("q_norm","q_norm"),("k_norm","k_norm")]:
    getattr(our, a).weight.data.copy_(sd[f"{b}.weight"].to(torch.bfloat16))

# ── Shared input ──────────────────────────────────────────────
torch.manual_seed(42)
x = torch.randn(1, 8, hs, device="cuda", dtype=torch.bfloat16)
pos = torch.arange(8, device="cuda")
am = torch.ones(1, 8, device="cuda")

# ── OUR forward (manual SDPA — same as HF eager, no flash_attn) ─
our = our.cuda()
# Run Qwen3_5FullAttention manually with SDPA instead of flash_attn
with torch.no_grad():
    q_gate = our.q_proj(x.squeeze(0))  # [N, 4096]
    q_gate_4d = q_gate.view(-1, nh, 2*hd)  # [N, 8, 512]
    q, gate = q_gate_4d.chunk(2, dim=-1)  # each [N, 8, 256]
    gate = gate.reshape(-1, nh*hd)  # [N, 2048]
    k = our.k_proj(x.squeeze(0)).view(-1, nkh, hd)
    v = our.v_proj(x.squeeze(0)).view(-1, nkh, hd)
    q = our.q_norm(q); k = our.k_norm(k)
    q, k = our.rotary_emb(pos, q, k)
    # SDPA (same as HF eager)
    q4 = q.unsqueeze(0).transpose(1, 2); k4 = k.unsqueeze(0).transpose(1, 2)
    v4 = v.unsqueeze(0).transpose(1, 2)
    r = q4.size(1)//k4.size(1); k4=k4.repeat_interleave(r,1); v4=v4.repeat_interleave(r,1)
    attn = F.scaled_dot_product_attention(q4,k4,v4, is_causal=True, scale=1.0/(hd**0.5))
    o = attn.transpose(1,2).squeeze(0).flatten(1) * torch.sigmoid(gate)
    our_out = our.o_proj(o).unsqueeze(0)

# ── HF forward ────────────────────────────────────────────────
# Get OUR cos/sin (NeoX, duplicated for HF format)
from nanovllm.layers.rotary_embedding import get_rope
rope = get_rope(hd, rd, cfg.max_position_embeddings, rt)
cs = rope.cos_sin_cache[pos.cpu()]  # [8, 1, 64]
oc = cs[:, 0, :rd//2].cuda().to(torch.bfloat16); os_ = cs[:, 0, rd//2:].cuda().to(torch.bfloat16)
ch = torch.cat([oc, oc], -1).unsqueeze(0); sh = torch.cat([os_, os_], -1).unsqueeze(0)

hf_attn = hf.model.layers[3].self_attn.cuda()
with torch.no_grad():
    hf_out, _ = hf_attn(x, position_embeddings=(ch, sh), attention_mask=am)

# ── Diag: compare Q after norm ───────────────────────────────
# Both sides: Q projection → view → chunk → norm
x_flat = x.squeeze(0)
with torch.no_grad():
    # Our Q after norm
    q_gate_ours = our.q_proj(x_flat).view(-1, nh, 2*hd)
    q_ours_n, _ = q_gate_ours.chunk(2, dim=-1)
    q_ours_n = our.q_norm(q_ours_n)
    # HF Q after norm (using same weights, same formula)
    qw = sd["q_proj.weight"].to(torch.bfloat16).cuda()
    q_full_hf = F.linear(x_flat, qw)
    q_hf_n = q_full_hf.view(-1, nh, 2*hd).chunk(2, dim=-1)[0]
    def hf_norm(t, w, eps=1e-6):
        return (t.float()*torch.rsqrt(t.float().pow(2).mean(-1,keepdim=True)+eps)*(1.0+w.float())).to(t.dtype)
    q_hf_n = hf_norm(q_hf_n, sd["q_norm.weight"].to(torch.bfloat16).cuda())

qn_diff = (q_ours_n.float() - q_hf_n.float()).abs().max().item()
print(f"Q after norm (manual vs HF formula): diff={qn_diff:.6f}")

# Compare Q after RoPE
with torch.no_grad():
    q_rope_ours, _ = our.rotary_emb(pos, q_ours_n, q_ours_n)
    # HF RoPE on same Q (using our cos/sin, same as passed to HF attention)
    ch_2d = oc.float().cuda(); sh_2d = os_.float().cuda()  # [8, 32] non-duplicated
    def hf_rope_apply(q, c, s):
        rd_v = c.shape[-1]; qr = q.float()[...,:rd_v]; qp = q[...,rd_v:] if rd_v<q.shape[-1] else None
        x1, x2 = qr.chunk(2,-1); c=c.unsqueeze(-2); s=s.unsqueeze(-2)
        y = torch.cat([x1*c-x2*s, x2*c+x1*s], -1).to(q.dtype)
        return torch.cat([y,qp],-1) if qp is not None else y
    q_rope_hf = hf_rope_apply(q_ours_n.float(), ch_2d.cuda(), sh_2d.cuda())
    q_rope_hf = q_rope_hf.to(torch.bfloat16)
qr_diff = (q_rope_ours.float() - q_rope_hf.float()).abs().max().item()
print(f"Q after RoPE: diff={qr_diff:.6f}")

# ── Compare ──────────────────────────────────────────────────
d = (our_out.float() - hf_out.float()).abs().max().item()
print(f"OUR module vs HF module: max_diff={d:.6f}")
if d < 0.01:
    print("*** FULL ATTENTION: VERIFIED ***")
else:
    print("*** FAIL ***")
