# Nano-vLLM for Qwen3.5

A lightweight LLM inference engine supporting **Qwen3.5-0.8B** with hybrid architecture (GatedDeltaNet SSM + Full Attention), built on top of [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm).

> **Credits**: This project is based on [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm), a clean ~1,200-line vLLM reimplementation. We extend it with Qwen3.5 support, FLA (Flash Linear Attention) Triton kernel integration, and comprehensive benchmarking against vLLM.

## What We Added

| Feature | Description |
|---|---|
| **Qwen3.5 Hybrid Architecture** | 18× GatedDeltaNet SSM + 6× Full Attention with Q/gate interleaved layout, MRoPE, output gate |
| **FLA Triton Kernel Integration** | Replaced Python SSM fallback with `flash-linear-attention` Triton kernels → **3.2× SSM speedup** |
| **INT4 Quantization Exploration** | Evaluated bitsandbytes INT4 for vLLM (47% memory saved) |
| **Scaling Benchmark Suite** | 4→64 seqs comparison on 4GB VRAM with scientific methodology |

## Key Results (RTX 3050 Ti 4GB, Qwen3.5-0.8B)

| seqs | nano-vllm (fp16) | vLLM | nano/vLLM |
|------|------------------|------|-----------|
| 4 | 65 tok/s | 74 tok/s (fp16) | 0.89× |
| 24 | 321 tok/s | 327 tok/s (INT4) | 0.98× |
| 32 | ~420 tok/s | ~441 tok/s (INT4) | 0.95× |
| 48 | ~629 tok/s | ~364 tok/s (INT4) | **1.73×** |
| 64 | ~758 tok/s | OOM | — |

**nano-vllm fp16 outperforms vLLM+INT4 at 48+ seqs on memory-constrained hardware.**

## Lines of Code

| Component | Lines |
|---|---|
| nanovllm core library | ~2,100 |
| Qwen3.5 model (`qwen3_5.py`) | ~550 |
| Benchmark & test scripts | ~1,600 |
| **Total** | **~4,300** |

Achieves comparable performance to vLLM (hundreds of thousands of lines) in ~2,700 lines of core engine + model code.

## Installation

```bash
# Create venv
python3.12 -m venv nano-vllm-venv312
source nano-vllm-venv312/bin/activate

# Install dependencies
pip install torch==2.5.1 transformers==4.51.0
pip install flash-attn --no-build-isolation
pip install "flash-linear-attention<0.4"  # FLA Triton kernels for SSM
```

## Quick Start

```python
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer

path = "Qwen3.5-0.8B"
tokenizer = AutoTokenizer.from_pretrained(path)

llm = LLM(path, enforce_eager=True, tensor_parallel_size=1,
          max_model_len=512, gpu_memory_utilization=0.85)

prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Introduce yourself"}],
    tokenize=False, add_generation_prompt=True,
)

outputs = llm.generate([prompt], SamplingParams(temperature=0.8, max_tokens=128))
print(outputs[0]["text"])
```

## Benchmark

See `qwen3.5-nanovllm/bench_nano.py` and `qwen3.5-nanovllm/bench_vllm.py`.

**Methodology** (aligned with original bench.py):
- `seed(0)` for reproducibility; random token IDs with `ignore_eos=True`
- Throughput = `sum(max_tokens) / time`
- Warmup + multi-run averaging (excluding first run for JIT compilation)
- Both engines with same configs for fair comparison

## Project Structure

```
nano-vllm/
├── nanovllm/                  # Core inference engine
│   ├── engine/                # Scheduler, block manager, model runner
│   ├── layers/                # Attention, linear, norm, RoPE
│   ├── models/
│   │   ├── qwen3.py           # Original Qwen3 model
│   │   └── qwen3_5.py         # ★ Qwen3.5 hybrid SSM + FLA
│   └── utils/                 # Weight loader, context
├── qwen3.5-nanovllm/          # Qwen3.5-specific scripts
│   ├── bench_nano.py          # nano-vllm benchmark
│   ├── bench_vllm.py          # vLLM benchmark (fair comparison)
│   └── test_e2e_introduce.py  # End-to-end generation test
├── example.py                 # Original nano-vllm example
└── bench.py                   # Original benchmark script
```

## Acknowledgments

- [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) — the original lightweight vLLM implementation
- [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) — Triton kernels for GatedDeltaNet SSM
- [vllm-project/vllm](https://github.com/vllm-project/vllm) — reference implementation and benchmark baseline
