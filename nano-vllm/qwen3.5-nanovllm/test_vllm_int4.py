"""Test vLLM with bitsandbytes INT4 quantization — can it load on 4GB?"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch
from vllm import LLM, SamplingParams

path = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B"))

print(f"Trying vLLM + bitsandbytes INT4...")
print(f"Model: {path}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

try:
    llm = LLM(
        model=path,
        quantization="bitsandbytes",
        load_format="bitsandbytes",
        max_model_len=256,
        max_num_batched_tokens=512,
        max_num_seqs=1,
        enforce_eager=True,
        gpu_memory_utilization=0.80,
    )
    print("\nModel loaded successfully with INT4!")

    # Quick test
    out = llm.generate(["Hello"], SamplingParams(max_tokens=5))
    print(f"Output: {out[0].outputs[0].text!r}")
    print("\nvLLM INT4 ✅")
except Exception as e:
    print(f"\nINT4 failed: {e}")

    # Try FP8 as fallback
    print("\nTrying FP8 instead...")
    try:
        llm = LLM(
            model=path,
            quantization="fbgemm_fp8",  # or just "fp8"
            max_model_len=256,
            max_num_batched_tokens=512,
            max_num_seqs=1,
            enforce_eager=True,
            gpu_memory_utilization=0.80,
        )
        print("\nModel loaded successfully with FP8!")
        out = llm.generate(["Hello"], SamplingParams(max_tokens=5))
        print(f"Output: {out[0].outputs[0].text!r}")
        print("\nvLLM FP8 ✅")
    except Exception as e2:
        print(f"FP8 also failed: {e2}")
