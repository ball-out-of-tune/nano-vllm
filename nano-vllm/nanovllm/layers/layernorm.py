import torch
from torch import nn


class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        qwen3_5_style: bool = False,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.qwen3_5_style = qwen3_5_style
        # Qwen3.5: weight init=0, formula=(1+w).  Standard: init=1, formula=w.
        init_val = torch.zeros if qwen3_5_style else torch.ones
        self.weight = nn.Parameter(init_val(hidden_size))

    @torch.compile
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        w = 1.0 + self.weight.float() if self.qwen3_5_style else self.weight.float()
        return (x * w).to(orig_dtype)

    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = x.dtype
        x = x.float() + residual.float()
        residual = x.to(orig_dtype)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        w = 1.0 + self.weight.float() if self.qwen3_5_style else self.weight.float()
        return (x * w).to(orig_dtype), residual

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)
