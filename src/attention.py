import torch
from torch import nn


class SpatialSelfAttention(nn.Module):
    """Multi-head self-attention over flattened spatial feature maps (H*W tokens)."""

    def __init__(self, channels: int, num_heads: int = 4, groups: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads, batch_first=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = self.norm(x).view(b, c, h * w).transpose(1, 2)  # (B, H*W, C)
        attn_out, _ = self.attn(query=tokens, key=tokens, value=tokens, need_weights=False)
        out = attn_out.transpose(1, 2).view(b, c, h, w)
        return x + out


class CrossAttentionBlock(nn.Module):
    """Cross-attention + FFN: spatial latent queries (Q) attend to text embeddings (K, V)."""

    def __init__(self, channels: int, context_dim: int, num_heads: int = 4, groups: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)
        # bias=False keeps all-zero unconditional context vectors strictly zero
        self.context_proj = nn.Linear(context_dim, channels, bias=False)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_flat = x.view(b, c, h * w).transpose(1, 2)  # (B, H*W, C)
        q = self.norm(x).view(b, c, h * w).transpose(1, 2)  # (B, H*W, C)
        kv = self.context_proj(context)  # (B, SeqLen, C)
        attn_out, _ = self.attn(query=q, key=kv, value=kv, need_weights=False)
        tokens = x_flat + attn_out
        tokens = tokens + self.ffn(tokens)
        return tokens.transpose(1, 2).view(b, c, h, w)