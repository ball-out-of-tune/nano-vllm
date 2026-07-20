# nano-vllm for Qwen3.5

基于 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) 扩展的 Qwen3.5 推理实现，支持 hybrid 架构（GatedDeltaNet SSM + Full Attention），集成 FLA Triton kernel 加速。

> 本项目核心框架借鉴了 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)。

## 性能对比（RTX 3050 Ti 4GB, Qwen3.5-0.8B）

| seqs | nano-vllm (fp16) | vLLM | nano/vLLM |
|------|------------------|------|-----------|
| 4 | 65 tok/s | 74 tok/s (fp16) | 0.89× |
| 24 | 321 tok/s | 327 tok/s (INT4) | 0.98× |
| 32 | ~420 tok/s | ~441 tok/s (INT4) | 0.95× |
| 48 | ~629 tok/s | ~364 tok/s (INT4) | 1.73× |
| 64 | ~758 tok/s | OOM | — |

## 快速开始

```python
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen3.5-0.8B")
llm = LLM("Qwen3.5-0.8B", enforce_eager=True, max_model_len=512)

prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Introduce yourself"}],
    tokenize=False, add_generation_prompt=True,
)
outputs = llm.generate([prompt], SamplingParams(temperature=0.8, max_tokens=128))
print(outputs[0]["text"])
```

## 安装

```bash
pip install torch==2.5.1 transformers==4.51.0 flash-attn
pip install "flash-linear-attention<0.4"  # FLA Triton kernel（SSM 加速）
```

## Benchmark

```bash
# nano-vllm
python qwen3.5-nanovllm/bench_nano.py

# vLLM（需独立 venv）
python qwen3.5-nanovllm/bench_vllm.py
```

评测方法：`seed(0)`、随机 token ID、`ignore_eos=True`、`sum(max_tokens)/time`、预热 + 多轮平均。
