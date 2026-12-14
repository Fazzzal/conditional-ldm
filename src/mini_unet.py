import torch
import torch.nn.functional as F
from torch import nn

from src.attention import CrossAttentionBlock, SpatialSelfAttention
from src.blocks import ResBlock
from src.embeddings import SinusoidalTimeEmbedding


class MiniConditionalUNet(nn.Module):
    """Compact text-conditioned Latent Diffusion U-Net."""

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 32,
        context_dim: int = 512,
        num_heads: int = 4,
    ):
        super().__init__()
        self.context_dim = context_dim
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        time_dim = c1 * 2

        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.in_conv = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)

        # Down path
        self.down1_res = ResBlock(c1, c1, time_dim)
        self.down1_sample = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)

        self.down2_res = ResBlock(c2, c2, time_dim)
        self.down2_cross = CrossAttentionBlock(c2, context_dim, num_heads=num_heads)
        self.down2_sample = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)

        # Bottleneck (Mid block)
        self.mid_res1 = ResBlock(c3, c3, time_dim)
        self.mid_self = SpatialSelfAttention(c3, num_heads=num_heads)
        self.mid_cross = CrossAttentionBlock(c3, context_dim, num_heads=num_heads)
        self.mid_res2 = ResBlock(c3, c3, time_dim)

        # Up path (with skip concatenations)
        self.up2_sample = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.up2_res = ResBlock(c2 * 2, c2, time_dim)
        self.up2_cross = CrossAttentionBlock(c2, context_dim, num_heads=num_heads)

        self.up1_sample = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.up1_res = ResBlock(c1 * 2, c1, time_dim)

        self.out_norm = nn.GroupNorm(8, c1)
        self.out_conv = nn.Conv2d(c1, in_channels, kernel_size=3, padding=1)

    @staticmethod
    def apply_conditioning_dropout(
        text_context: torch.Tensor, drop_prob: float = 0.1
    ) -> torch.Tensor:
        """Randomly zeroes out text embeddings per batch item for CFG training."""
        if drop_prob <= 0.0:
            return text_context
        keep_mask = (
            torch.rand(text_context.size(0), 1, 1, device=text_context.device) >= drop_prob
        ).to(text_context.dtype)
        return text_context * keep_mask

    def forward(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        text_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if text_context is None:
            # Unconditional fallback: single zeroed context token
            text_context = torch.zeros(
                (noisy_latents.size(0), 1, self.context_dim),
                device=noisy_latents.device,
                dtype=noisy_latents.dtype,
            )

        t_emb = self.time_emb(timesteps)

        # Encoder
        h0 = self.in_conv(noisy_latents)
        h1 = self.down1_res(h0, t_emb)
        h = self.down1_sample(h1)

        h2 = self.down2_cross(self.down2_res(h, t_emb), text_context)
        h = self.down2_sample(h2)

        # Bottleneck
        h = self.mid_res1(h, t_emb)
        h = self.mid_self(h)
        h = self.mid_cross(h, text_context)
        h = self.mid_res2(h, t_emb)

        # Decoder
        h = self.up2_sample(h)
        h = self.up2_res(torch.cat([h, h2], dim=1), t_emb)
        h = self.up2_cross(h, text_context)

        h = self.up1_sample(h)
        h = self.up1_res(torch.cat([h, h1], dim=1), t_emb)

        return self.out_conv(F.silu(self.out_norm(h)))