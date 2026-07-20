from functools import lru_cache
import torch
from torch import nn


def _mrope_interleave_indices(rotary_dim: int, mrope_section: list[int]):
    """Build index permutation for MRoPE interleaved frequency ordering.

    mrope_section e.g. [11, 11, 10] means:
      11 temporal (T), 11 height (H), 10 width (W) frequency pairs.
    Total = 32 = rotary_dim / 2 for rotary_dim=64.

    Standard order: [T0..T10, H0..H10, W0..W9]
    Interleaved:    [T0, H0, W0, T1, H1, W1, ..., T9, H9, W9, T10, H10]
    Returns indices that reorder standard → interleaved.
    """
    T, H, W = mrope_section
    indices = []
    max_len = max(T, H, W)
    for i in range(max_len):
        if i < T: indices.append(i)
        if i < H: indices.append(T + i)
        if i < W: indices.append(T + H + i)
    return indices


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Standard NeoX-style RoPE: pair (2i, 2i+1), cos/sin are [..., rotary_dim/2].

    For partial rotary: rotate only first rotary_dim dims, pass-through the rest.
    """
    x_rot = x.float()
    full_dim = x.size(-1)
    rotary_dim = cos.size(-1) * 2  # cos has rotary_dim/2 values

    if rotary_dim < full_dim:
        x_rot = x_rot[..., :rotary_dim]
        x_pass = x[..., rotary_dim:]
    else:
        x_pass = None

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
        mrope_section: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        self.rotary_dim = rotary_dim
        self.mrope_section = mrope_section
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)  # [max_pos, rotary_dim/2]

        if mrope_section is not None:
            # Reorder frequencies per MRoPE interleaving
            indices = _mrope_interleave_indices(rotary_dim, mrope_section)
            freqs = freqs[:, indices]  # reorder columns
            # Duplicate: HF uses cat((freqs, freqs), dim=-1) before cos/sin
            cos = freqs.cos()  # [max_pos, rotary_dim/2]
            sin = freqs.sin()
        else:
            cos = freqs.cos()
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
        # cos_sin: [N, 1, rotary_dim]
        # cos: [N, 1, rotary_dim/2], sin: [N, 1, rotary_dim/2]
        cos, sin = cos_sin.chunk(2, dim=-1)
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key


@lru_cache(8)
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    mrope_section: tuple[int, ...] | None = None,
):
    return RotaryEmbedding(head_size, rotary_dim, max_position, base, list(mrope_section) if mrope_section else None)
