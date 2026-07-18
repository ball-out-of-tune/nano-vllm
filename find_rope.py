import torch
from transformers import AutoModelForCausalLM
hf = AutoModelForCausalLM.from_pretrained("Qwen3.5-0.8B", dtype=torch.float32, attn_implementation="eager").cpu()
m = hf.model
print("type:", type(m).__name__)
for n, c in m.named_children():
    print(f"  child: {n} ({type(c).__name__})")
print()
print("rotary_emb on model:", getattr(m, "rotary_emb", "NOT FOUND"))
# Check if there's a rotary_emb somewhere deeper
for name, mod in m.named_modules():
    if hasattr(mod, "rotary_emb"):
        print(f"FOUND rotary_emb at: {name}")
        break
else:
    print("rotary_emb NOT FOUND anywhere")
