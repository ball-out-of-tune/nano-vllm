"""End-to-end test: "Introduce yourself" with Qwen3.5-0.8B.
Reference: nano-vllm/example.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch._dynamo
torch._dynamo.config.suppress_errors = True

from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B")
    path = os.path.normpath(path)
    print(f"Loading model from: {path}")

    tokenizer = AutoTokenizer.from_pretrained(path)

    # Tight limits for 4GB RTX 3050 Ti
    llm = LLM(
        path,
        enforce_eager=True,
        tensor_parallel_size=1,
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=1,
        gpu_memory_utilization=0.85,
    )

    prompt = "Introduce yourself"
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )

    print(f"\nPrompt: {prompt!r}")
    print(f"Formatted: {formatted!r}")
    print(f"\nGenerating...\n")

    sampling_params = SamplingParams(temperature=0.8, max_tokens=128)
    outputs = llm.generate([formatted], sampling_params)

    for output in outputs:
        print(f"Tokens generated: {len(output['token_ids'])}")
        print(f"Completion:\n{output['text']}")

    llm.exit()
    print("\nDone!")


if __name__ == "__main__":
    main()
