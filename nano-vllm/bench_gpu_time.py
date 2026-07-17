"""Compare GPU time: single seq vs batched."""
import os
import torch._dynamo
torch._dynamo.config.suppress_errors = True

from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def run_test(label, raw_prompts, llm, tokenizer, sampling_params):
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        )
        for p in raw_prompts
    ]

    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    outputs = llm.generate(prompts, sampling_params)

    for prompt, output in zip(raw_prompts, outputs):
        print(f"Prompt: {prompt!r}")
        print(f"Completion ({len(output['token_ids'])} tokens): {output['text'][:120]!r}...")


def main():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Qwen3-0.6B")
    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)

    # Load once
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    # Test 1: seq0 alone
    run_test("Test 1: Single — 'introduce yourself' (11 tokens)",
             ["introduce yourself"], llm, tokenizer, sampling_params)

    # Test 2: seq1 alone
    run_test("Test 2: Single — 'list all prime numbers within 100' (17 tokens)",
             ["list all prime numbers within 100"], llm, tokenizer, sampling_params)

    # Test 3: both together
    run_test("Test 3: Batch — both prompts together",
             ["introduce yourself", "list all prime numbers within 100"],
             llm, tokenizer, sampling_params)


if __name__ == "__main__":
    main()
