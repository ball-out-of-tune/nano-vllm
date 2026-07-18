"""Phase 3 e2e test: does MRoPE RoPE fix the hellohello problem?"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch._dynamo; torch._dynamo.config.suppress_errors = True

from nanovllm import LLM, SamplingParams

MODEL_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B"))

llm = LLM(MODEL_PATH, max_num_batched_tokens=256, enforce_eager=True, tensor_parallel_size=1)

prompts = ["hello", "What is the capital of France?"]
for p in prompts:
    out = llm.generate([p], SamplingParams(temperature=0.6, max_tokens=50))
    text = out[0]['text']
    repeated = text.count('hello') if p == 'hello' else text.count('What')
    print(f"\nPrompt: {p!r}")
    print(f"Output: {text!r}")
    print(f"Repeats: {'YES (hellohello problem)' if repeated > 3 else 'NO (looks coherent)'}")
