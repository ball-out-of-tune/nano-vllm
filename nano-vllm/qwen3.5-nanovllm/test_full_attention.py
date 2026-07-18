"""Phase 3: verify Full Attention — debug output gate."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.distributed as dist, torch.nn.functional as F
import torch._dynamo; torch._dynamo.config.suppress_errors = True
dist.init_process_group("nccl", "tcp://localhost:2332", world_size=1, rank=0)
torch.cuda.set_device(0)

MODEL_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B"))

print("Loading HF reference...")
from transformers import AutoModelForCausalLM
hf = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, attn_implementation="eager").cpu()
cfg = hf.config; hf_layer3 = hf.model.layers[3]; hf_attn = hf_layer3.self_attn

from nanovllm.models.qwen3_5 import Qwen3_5FullAttention
hs=1024; nh=8; nkh=2; hd=256; prf=0.25; seq_len=32

old_dt=torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
our = Qwen3_5FullAttention(hs,nh,nkh,hd,262144,1e-6,10000000,prf)
torch.set_default_dtype(old_dt)
sd=hf_attn.state_dict()
for a,b in [("q_proj","q_proj"),("k_proj","k_proj"),("v_proj","v_proj"),
            ("o_proj","o_proj"),("q_norm","q_norm"),("k_norm","k_norm")]:
    getattr(our,a).weight.data.copy_(sd[f"{b}.weight"].to(torch.bfloat16))

torch.manual_seed(123)
x=torch.randn(1,seq_len,hs,device="cuda",dtype=torch.bfloat16); pos=torch.arange(seq_len,device="cuda")
our=our.cuda(); hf_attn=hf_attn.cuda()
rd=int(hd*prf)
cs=our.rotary_emb.cos_sin_cache[pos]; half=rd//2
oc=cs[:,0,:half].cuda().to(torch.bfloat16); os_=cs[:,0,half:].cuda().to(torch.bfloat16)
ch=torch.cat([oc,oc],-1).unsqueeze(0); sh=torch.cat([os_,os_],-1).unsqueeze(0)
mask=torch.ones(1,seq_len,device="cuda")

# ── Manual pipeline (no gate) ──────────────────────
with torch.no_grad():
    qf=our.q_proj(x.squeeze(0)); qr,qg=qf.chunk(2,-1)
    qr=qr.view(-1,nh,hd); k=our.k_proj(x.squeeze(0)).view(-1,nkh,hd)
    v=our.v_proj(x.squeeze(0)).view(-1,nkh,hd)
    qr=our.q_norm(qr); k=our.k_norm(k); qr,k=our.rotary_emb(pos,qr,k)
    q4=qr.unsqueeze(0).transpose(1,2); k4=k.unsqueeze(0).transpose(1,2)
    v4=v.unsqueeze(0).transpose(1,2)
    k4=k4.repeat_interleave(4,1); v4=v4.repeat_interleave(4,1)
    o=F.scaled_dot_product_attention(q4,k4,v4,is_causal=True,scale=1.0/(hd**0.5))
    o=o.transpose(1,2).squeeze(0).flatten(1)
    our_no_gate=our.o_proj(o).unsqueeze(0)
    o_gated=o*torch.sigmoid(qg); our_out=our.o_proj(o_gated).unsqueeze(0)
    # HF self_attn forward (no gate?)
    hf_attn_out,_=hf_attn(x,position_embeddings=(ch,sh),attention_mask=mask)
    # HF full decoder forward (gate applied at decoder level?)
    hf_full_layer = hf.model.layers[3].cuda()
    with torch.no_grad():
        hf_full_out = hf_full_layer(x, position_embeddings=(ch,sh), attention_mask=mask)[0]

    d_attn=(our_out.float()-hf_attn_out.float()).abs().max().item()
    d_full=(our_out.float()-hf_full_out.float()).abs().max().item()
    print(f"vs self_attn: max_diff={d_attn:.6f}")
    print(f"vs full_layer: max_diff={d_full:.6f}  {'PASS' if d_full<1e-3 else 'FAIL'}")
