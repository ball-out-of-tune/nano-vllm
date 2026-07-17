"""Compare GPU time: single seq vs batched, with warmup and averaging."""
import os
import torch._dynamo
torch._dynamo.config.suppress_errors = True

from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer

NUM_RUNS = 3


def warmup(llm, tokenizer, sampling_params):
    """Run a dummy request first to JIT-compile all kernels."""
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}],
        tokenize=False, add_generation_prompt=True,
    )
    _ = llm.generate([prompt], SamplingParams(temperature=0.6, max_tokens=4))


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
    print(f"  ({NUM_RUNS} runs, results below are from the last run)")
    print(f"{'='*60}")

    for run in range(NUM_RUNS):
        outputs = llm.generate(prompts, sampling_params)
        if run < NUM_RUNS - 1:
            print(f"  (run {run+1}/{NUM_RUNS} done)")

    print(f"\n  --- Final run completions ---")
    for prompt, output in zip(raw_prompts, outputs):
        print(f"  Prompt: {prompt!r}")
        print(f"  Tokens: {len(output['token_ids'])}")


def main():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Qwen3-0.6B")
    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)

    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    # Warmup
    print("Warming up (JIT compile + CUDA init)...")
    warmup(llm, tokenizer, sampling_params)
    print("Warmup done.\n")

    # Test 1: seq0 alone (11 tokens prompt)
    run_test("Test 1: Single — 'introduce yourself' (11 tokens)",
             ["introduce yourself"], llm, tokenizer, sampling_params)

    # Test 2: seq1 alone (17 tokens prompt)
    run_test("Test 2: Single — 'list all prime numbers within 100' (17 tokens)",
             ["list all prime numbers within 100"], llm, tokenizer, sampling_params)

    # Test 3: both together
    run_test("Test 3: Batch — both prompts together",
             ["introduce yourself", "list all prime numbers within 100"],
             llm, tokenizer, sampling_params)


if __name__ == "__main__":
    main()
