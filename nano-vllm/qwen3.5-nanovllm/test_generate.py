"""Phase 1 curiosity test: what does output look like with stub layers?"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch._dynamo
torch._dynamo.config.suppress_errors = True

from nanovllm import LLM, SamplingParams

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B")
path = os.path.normpath(path)
print(f"Loading Qwen3.5-0.8B from {path}...")
print("Expect: garbled output (18/24 layers are stub identity)\n")

llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)
out = llm.generate(["hello"], SamplingParams(temperature=0.6, max_tokens=20))
print(f"Output: {out[0]['text']!r}")
