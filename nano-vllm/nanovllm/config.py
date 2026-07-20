import os, json
from dataclasses import dataclass

import torch
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8

        # Try AutoConfig first; fall back to raw JSON for new model types
        try:
            raw = AutoConfig.from_pretrained(self.model)
        except (ValueError, KeyError, ImportError):
            raw = self._load_config_json(self.model)

        # Qwen3.5 nests text config under "text_config"; extract it for uniform access
        if hasattr(raw, "text_config"):
            self.hf_config = raw.text_config
        else:
            self.hf_config = raw
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)

    @staticmethod
    def _load_config_json(model_path):
        """Fallback: load config.json directly when transformers doesn't recognize the model."""
        cfg_path = os.path.join(model_path, "config.json")
        with open(cfg_path, "r") as f:
            cfg_dict = json.load(f)

        # Qwen3.5 multimodal: text config is nested
        if "text_config" in cfg_dict:
            tc = cfg_dict["text_config"]
            # Build a synthetic config object with required fields
            class _SyntheticConfig:
                model_type = tc.get("model_type", cfg_dict.get("model_type", ""))
                hidden_size = tc["hidden_size"]
                num_hidden_layers = tc["num_hidden_layers"]
                num_attention_heads = tc["num_attention_heads"]
                num_key_value_heads = tc["num_key_value_heads"]
                head_dim = tc.get("head_dim", tc["hidden_size"] // tc["num_attention_heads"])
                intermediate_size = tc["intermediate_size"]
                vocab_size = tc.get("vocab_size", cfg_dict.get("vocab_size", 151936))
                max_position_embeddings = tc["max_position_embeddings"]
                rms_norm_eps = tc["rms_norm_eps"]
                rope_parameters = tc.get("rope_parameters", {})
                layer_types = tc["layer_types"]
                linear_num_key_heads = tc["linear_num_key_heads"]
                linear_key_head_dim = tc["linear_key_head_dim"]
                linear_num_value_heads = tc["linear_num_value_heads"]
                linear_value_head_dim = tc["linear_value_head_dim"]
                linear_conv_kernel_dim = tc["linear_conv_kernel_dim"]
                dtype = getattr(torch, tc.get("torch_dtype", "bfloat16"), torch.bfloat16)
                tie_word_embeddings = tc.get("tie_word_embeddings", False)

                @property
                def text_config(self):
                    return self

            return _SyntheticConfig()
        else:
            # Non-nested: use the dict directly
            tc = cfg_dict
            class _SyntheticConfig:
                model_type = tc.get("model_type", "")
                hidden_size = tc["hidden_size"]
                num_hidden_layers = tc["num_hidden_layers"]
                num_attention_heads = tc["num_attention_heads"]
                num_key_value_heads = tc["num_key_value_heads"]
                head_dim = tc.get("head_dim", tc["hidden_size"] // tc["num_attention_heads"])
                intermediate_size = tc["intermediate_size"]
                vocab_size = tc.get("vocab_size", 151936)
                max_position_embeddings = tc["max_position_embeddings"]
                rms_norm_eps = tc["rms_norm_eps"]
                rope_parameters = tc.get("rope_parameters", {})
                layer_types = tc.get("layer_types", ["full_attention"] * tc["num_hidden_layers"])
                linear_num_key_heads = tc.get("linear_num_key_heads", tc["num_attention_heads"])
                linear_key_head_dim = tc.get("linear_key_head_dim", head_dim)
                linear_num_value_heads = tc.get("linear_num_value_heads", tc["num_attention_heads"])
                linear_value_head_dim = tc.get("linear_value_head_dim", head_dim)
                linear_conv_kernel_dim = tc.get("linear_conv_kernel_dim", 4)
                dtype = getattr(torch, tc.get("torch_dtype", "bfloat16"), torch.bfloat16)
                tie_word_embeddings = tc.get("tie_word_embeddings", False)

                @property
                def text_config(self):
                    return self

            return _SyntheticConfig()
