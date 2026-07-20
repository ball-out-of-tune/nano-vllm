import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    weight_prefix_map = getattr(model, "weight_prefix_map", {})
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                # Apply prefix mapping (e.g. model.language_model. → model.)
                mapped_name = weight_name
                for old_prefix, new_prefix in weight_prefix_map.items():
                    if mapped_name.startswith(old_prefix):
                        mapped_name = new_prefix + mapped_name[len(old_prefix):]
                        break
                for k in packed_modules_mapping:
                    if k in mapped_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = mapped_name.replace(k, v)
                        try:
                            param = model.get_parameter(param_name)
                        except AttributeError:
                            break
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    try:
                        param = model.get_parameter(mapped_name)
                    except AttributeError:
                        continue  # skip weights not in model (e.g. MTP)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
