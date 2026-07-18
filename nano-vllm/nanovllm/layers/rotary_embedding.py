from functools import lru_cache
import torch
from torch import nn


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = False,
) -> torch.Tensor:
    """Rotate the FIRST rotary_dim dims of x; pass-through the rest (partial rotary).

    interleaved=True: pairs are (i, i+rotary_dim/2) — Qwen3.5 HF format
    interleaved=False: pairs are (2i, 2i+1) — standard RoPE
    """
    x_rot = x.float()
    full_dim = x.size(-1)
    if not interleaved:
        rotary_dim = cos.size(-1) * 2
    else:
        rotary_dim = cos.size(-1)  # cos shape[-1] == rotary_dim (interleaved stores full)

    if rotary_dim < full_dim:
        x_rot = x_rot[..., :rotary_dim]
        x_pass = x[..., rotary_dim:]
    else:
        x_pass = None

    if interleaved:
        # HF interleaved: cos/sin are [..., rotary_dim], pair (i, i+rotary_dim/2)
        half = rotary_dim // 2
        x1 = x_rot[..., :half]       # first half
        x2 = x_rot[..., half:]        # second half
        y1 = x1 * cos[..., :half] - x2 * sin[..., :half]
        y2 = x2 * cos[..., half:] + x1 * sin[..., half:]
        y = torch.cat((y1, y2), dim=-1).to(x.dtype)
    else:
        # Standard: pair (2i, 2i+1), cos/sin are [..., rotary_dim/2]
        x1, x2 = torch.chunk(x_rot, 2, dim=-1)
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
        y = torch.cat((y1, y2), dim=-1).to(x.dtype)

    if x_pass is not None:
        y = torch.cat((y, x_pass), dim=-1)
    return y


class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        interleaved: bool = False,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        self.rotary_dim = rotary_dim
        self.interleaved = interleaved
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)  # [max_pos, rotary_dim/2]

        if interleaved:
            # Qwen3.5 HF format: duplicate each freq to pair dims (i, i+rotary_dim/2)
            freqs = torch.cat((freqs, freqs), dim=-1)  # [max_pos, rotary_dim]
            cos = freqs.cos()  # [max_pos, rotary_dim]
            sin = freqs.sin()
        else:
            cos = freqs.cos()  # [max_pos, rotary_dim/2]
            sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache[positions]
        if self.interleaved:
            # cos_sin: [N, 1, 2*rotary_dim], cos/sin each [N, 1, rotary_dim]
            cos, sin = cos_sin.chunk(2, dim=-1)
        else:
            # cos_sin: [N, 1, rotary_dim], cos/sin each [N, 1, rotary_dim/2]
            cos, sin = cos_sin.chunk(2, dim=-1)
        query = apply_rotary_emb(query, cos, sin, interleaved=self.interleaved)
        key = apply_rotary_emb(key, cos, sin, interleaved=self.interleaved)
        return query, key


@lru_cache(8)
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    interleaved: bool = False,
):
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base, interleaved)
    return rotary_emb
