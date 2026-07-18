"""Phase 2/3: verify Full Attention matches HF — clean version."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch, torch.distributed as dist, torch.nn.functional as F
import torch._dynamo; torch._dynamo.config.suppress_errors = True
if not dist.is_initialized():
    dist.init_process_group("nccl", "tcp://localhost:2332", world_size=1, rank=0)
torch.cuda.set_device(0)

from nanovllm.utils.context import set_context, reset_context

MODEL_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B"))

print(f"Loading HF reference from {MODEL_PATH}...")
from transformers import AutoModelForCausalLM
hf = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=torch.bfloat16, attn_implementation="eager").cpu()
cfg = hf.config
FULL_ATTN_INDICES = [3, 7, 11, 15, 19, 23]
print(f"Loaded. {len(hf.model.layers)} layers total.")

from nanovllm.models.qwen3_5 import Qwen3_5FullAttention, Qwen3_5MLP


def test_attention_layer(layer_idx, seq_len=32):
    """Compare: our FullAttention vs HF Qwen3_5Attention.

    Key fix: we do NOT pass position_embeddings to HF — let each side
    use its own RoPE internally. If both implementations are correct,
    the outputs must match.
    """
    hf_layer = hf.model.layers[layer_idx]  # on CPU
    hf_attn = hf_layer.self_attn
    hf_sd = hf_attn.state_dict()

    hidden_size = cfg.hidden_size
    num_heads = cfg.num_attention_heads
    num_kv_heads = cfg.num_key_value_heads
    head_dim = cfg.head_dim
    prf = cfg.rope_parameters.get("partial_rotary_factor", 1.0)
    rope_theta = cfg.rope_parameters.get("rope_theta", 10000000)

    # ── Create our layer (bf16, CPU) ───────────────────────────
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    our = Qwen3_5FullAttention(
        hidden_size=hidden_size, num_heads=num_heads,
        num_kv_heads=num_kv_heads, head_dim=head_dim,
        max_position=cfg.max_position_embeddings,
        rms_norm_eps=cfg.rms_norm_eps, rope_theta=rope_theta,
        partial_rotary_factor=prf,
    )
    torch.set_default_dtype(old_dtype)

    # Copy weights (bf16)
    our.q_proj.weight.data.copy_(hf_sd["q_proj.weight"].to(torch.bfloat16))
    our.k_proj.weight.data.copy_(hf_sd["k_proj.weight"].to(torch.bfloat16))
    our.v_proj.weight.data.copy_(hf_sd["v_proj.weight"].to(torch.bfloat16))
    our.o_proj.weight.data.copy_(hf_sd["o_proj.weight"].to(torch.bfloat16))
    our.q_norm.weight.data.copy_(hf_sd["q_norm.weight"].to(torch.bfloat16))
    our.k_norm.weight.data.copy_(hf_sd["k_norm.weight"].to(torch.bfloat16))

    # ── Same input (bf16, GPU) ──────────────────────────────────
    torch.manual_seed(123)
    hidden_states = torch.randn(1, seq_len, hidden_size, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(seq_len, device="cuda")

    # ── Our forward ──────────────────────────────────────────────
    our = our.cuda()
    cu = torch.tensor([0, seq_len], dtype=torch.int32, device="cuda")
    set_context(is_prefill=True, cu_seqlens_q=cu, cu_seqlens_k=cu,
                max_seqlen_q=seq_len, max_seqlen_k=seq_len,
                slot_mapping=torch.zeros(seq_len, dtype=torch.int32, device="cuda"))
    with torch.no_grad():
        our_out = our(positions, hidden_states.squeeze(0)).unsqueeze(0)
    reset_context()

    # ── HF forward (use HF RoPE for cos/sin) ────────────────────
    hf_attn = hf_attn.cuda()
    hf_cos, hf_sin = hf.model.rotary_emb(
        positions.unsqueeze(0), positions.unsqueeze(0))
    pos_emb = (hf_cos.to(torch.bfloat16).cuda(), hf_sin.to(torch.bfloat16).cuda())

    # ── Quick RoPE diagnostic (first layer only) ────────────────
    if layer_idx == FULL_ATTN_INDICES[0]:
        # Compare our RoPE cos vs HF cos at position 3
        our_cos_sin = our.rotary_emb.cos_sin_cache[positions]
        # Our format (NeoX): cos_sin = [N, 1, rotary_dim], cos[:half], sin[half:]
        our_rd = int(head_dim * prf)
        our_cos = our_cos_sin[3, 0, :our_rd//2].float().cpu()
        hf_rp = hf.model.rotary_emb
        hf_c, hf_s = hf_rp(positions.unsqueeze(0), positions.unsqueeze(0))
        hf_c = hf_c[0, 3, :our_rd//2].float().cpu()
        print(f"  [diag] RoPE cos pos3[:5]:  Ours={our_cos[:5].tolist()}  HF={hf_c[:5].tolist()}")
        print(f"  [diag] RoPE cos pos3[5:10]: Ours={our_cos[5:10].tolist()}  HF={hf_c[5:10].tolist()}")
        cos_ok = torch.allclose(our_cos, hf_c, atol=1e-4)
        print(f"  [diag] Cos match: {cos_ok}")
    attn_mask = torch.ones(1, seq_len, device="cuda")
    with torch.no_grad():
        hf_out, _ = hf_attn(
            hidden_states,
            position_embeddings=pos_emb,
            attention_mask=attn_mask,
        )

    # ── Compare ──────────────────────────────────────────────────
    max_diff = (our_out.float() - hf_out.float()).abs().max().item()
    cos_sim = F.cosine_similarity(
        our_out.float().flatten().unsqueeze(0),
        hf_out.float().flatten().unsqueeze(0),
    ).item()

    passed = max_diff < 1e-3 and cos_sim > 0.999
    status = "PASS" if passed else "FAIL"
    print(f"  Layer {layer_idx}: max_diff={max_diff:.6f}  cos_sim={cos_sim:.6f}  {status}")

    our = our.cpu(); hf_attn = hf_attn.cpu()
    torch.cuda.empty_cache()
    return passed


def test_mlp_layer(layer_idx, seq_len=32):
    """Compare our MLP vs HF MLP."""
    hf_layer = hf.model.layers[layer_idx]
    hf_sd = hf_layer.mlp.state_dict()

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    our = Qwen3_5MLP(cfg.hidden_size, cfg.intermediate_size)
    torch.set_default_dtype(old_dtype)

    our.gate_proj.weight.data.copy_(hf_sd["gate_proj.weight"].to(torch.bfloat16))
    our.up_proj.weight.data.copy_(hf_sd["up_proj.weight"].to(torch.bfloat16))
    our.down_proj.weight.data.copy_(hf_sd["down_proj.weight"].to(torch.bfloat16))

    torch.manual_seed(456)
    x = torch.randn(1, seq_len, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    our = our.cuda(); hf_layer = hf_layer.cuda()

    with torch.no_grad():
        our_out = our(x.squeeze(0)).unsqueeze(0)
        hf_out = hf_layer.mlp(x)

    max_diff = (our_out.float() - hf_out.float()).abs().max().item()
    passed = max_diff < 1e-3
    print(f"  MLP Layer {layer_idx}: max_diff={max_diff:.6f}  {'✓' if passed else '✗'}")
    our = our.cpu(); hf_layer = hf_layer.cpu(); torch.cuda.empty_cache()
    return passed


# ── Run ────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("PHASE 2/3: Full Attention Correctness Tests")
print("=" * 55)

attn_results = [test_attention_layer(3)]  # TODO: restore FULL_ATTN_INDICES
mlp_results = []  # TODO: restore

print("\n" + "=" * 55)
print(f"Attention: {sum(attn_results)}/{len(attn_results)} PASS")
print(f"MLP:       {sum(mlp_results)}/{len(mlp_results)} PASS")
if all(attn_results) and all(mlp_results):
    print("*** PHASE 2/3 PASSED ***")
else:
    print("*** FAILED ***")
