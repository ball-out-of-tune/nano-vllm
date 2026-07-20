"""Benchmark vLLM with Qwen3.5-0.8B — matches bench.py methodology.
Run in vllm-bench-venv.
"""
import os, sys, time
from random import randint, seed
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch
from vllm import LLM, SamplingParams

NUM_RUNS = 5


def main():
    seed(0)

    # INT4 quantization frees ~0.8 GiB => more seqs
    num_seqs = 64
    max_input_len = 128
    max_output_len = 64

    path = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "Qwen3.5-0.8B"))

    print(f"Engine:     vLLM")
    print(f"Model:      {path}")
    print(f"Config:     {num_seqs} seqs, input=50~{max_input_len}, output=50~{max_output_len}")
    print(f"Runs:       {NUM_RUNS} (after warmup)")
    print()

    print("Loading model...")
    llm = LLM(
        model=path,
        quantization="bitsandbytes",
        load_format="bitsandbytes",
        enforce_eager=True,
        max_model_len=256,
        max_num_batched_tokens=8192,
        max_num_seqs=64,
        gpu_memory_utilization=0.80,
    )

    prompt_token_ids = [
        [randint(0, 10000) for _ in range(randint(50, max_input_len))]
        for _ in range(num_seqs)
    ]
    sampling_params = [
        SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(50, max_output_len))
        for _ in range(num_seqs)
    ]
    total_tokens = sum(sp.max_tokens for sp in sampling_params)

    # Warmup (discarded — triggers JIT/CUDA compilation)
    print("Warmup...")
    llm.generate(["Benchmark warmup"], SamplingParams(max_tokens=1))
    torch.cuda.synchronize()
    print("Warmup done.\n")

    # Benchmark runs
    times = []
    for run in range(NUM_RUNS):
        t = time.time()
        llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
        torch.cuda.synchronize()
        elapsed = time.time() - t
        tps = total_tokens / elapsed
        times.append(elapsed)
        print(f"  Run {run+1}/{NUM_RUNS}: {elapsed:.2f}s → {tps:.2f} tok/s")

    avg_time = sum(times) / len(times)
    min_tps = total_tokens / max(times)
    max_tps = total_tokens / min(times)
    avg_tps = total_tokens / avg_time

    print(f"\n{'='*50}")
    print(f"  vLLM Results ({NUM_RUNS} runs):")
    print(f"  Sequences:     {num_seqs}")
    print(f"  Total tokens:  {total_tokens}")
    print(f"  Avg time:      {avg_time:.2f}s")
    print(f"  Throughput:    {avg_tps:.2f} tok/s  (range: {min_tps:.1f} ~ {max_tps:.1f})")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
