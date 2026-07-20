"""Phase 1 test: verify Qwen3.5-0.8B weights load without errors."""
import os
import sys
import torch._dynamo
torch._dynamo.config.suppress_errors = True

# Add nano-vllm root to path so "from nanovllm import ..." works
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nanovllm import LLM

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B")
path = os.path.normpath(path)
print(f"Loading model from: {path}")
print(f"Model dir exists: {os.path.isdir(path)}")

try:
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)
    print("SUCCESS: Model loaded without errors!")
    print(f"Model type: {type(llm.model_runner.model).__name__}")
    # Count layers by type
    full_attn = sum(1 for layer in llm.model_runner.model.model.layers
                    if layer.block_type == "full_attention")
    linear_attn = sum(1 for layer in llm.model_runner.model.model.layers
                      if layer.block_type == "linear_attention")
    print(f"Layers: {full_attn} full_attention + {linear_attn} linear_attention")
    print(f"KV cache blocks: {llm.model_runner.config.num_kvcache_blocks}")
    print(f"Vocab size: {llm.model_runner.config.hf_config.vocab_size}")
    print(f"Hidden size: {llm.model_runner.config.hf_config.hidden_size}")
except Exception as e:
    print(f"FAILED: {e}")
    import traceback
    traceback.print_exc()
