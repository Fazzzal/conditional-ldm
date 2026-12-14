import pytest
import torch
import torch.nn.functional as F

from src.mini_unet import MiniConditionalUNet
from src.scheduler import LinearNoiseScheduler


@pytest.fixture
def model():
    torch.manual_seed(42)
    return MiniConditionalUNet(in_channels=4, base_channels=32, context_dim=512, num_heads=4)


@pytest.mark.parametrize("seq_len", [1, 8, 77])
def test_cross_attention_sequence_length_invariance(model, seq_len):
    """Output latent shape must remain identical regardless of prompt token length."""
    latents = torch.randn(2, 4, 16, 16)
    timesteps = torch.randint(0, 1000, (2,))
    context = torch.randn(2, seq_len, 512)

    out = model(latents, timesteps, context)
    assert out.shape == latents.shape


def test_unconditional_and_cfg_conditioning_separation(model):
    """Non-zero text context must alter predicted noise relative to null context."""
    latents = torch.randn(2, 4, 16, 16)
    timesteps = torch.tensor([100, 500])
    context = torch.randn(2, 16, 512)

    out_uncond = model(latents, timesteps, text_context=None)
    out_cond = model(latents, timesteps, text_context=context)

    assert out_uncond.shape == latents.shape
    assert not torch.allclose(out_uncond, out_cond, atol=1e-5)


def test_conditioning_dropout_fraction():
    """Verify dropout zeroes out whole batch items cleanly."""
    torch.manual_seed(0)
    context = torch.ones(100, 10, 512)
    dropped = MiniConditionalUNet.apply_conditioning_dropout(context, drop_prob=0.2)

    zero_rows = (dropped.abs().sum(dim=(1, 2)) == 0).sum().item()
    assert 5 <= zero_rows <= 35


def test_single_batch_overfit_convergence(model):
    """Proves gradients flow through ResBlocks, self-attention, and cross-attention."""
    torch.manual_seed(42)
    scheduler = LinearNoiseScheduler(num_timesteps=1000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    clean_latents = torch.randn(2, 4, 16, 16)
    target_noise = torch.randn_like(clean_latents)
    timesteps = torch.tensor([250, 750])
    text_context = torch.randn(2, 12, 512)

    noisy_latents = scheduler.add_noise(clean_latents, target_noise, timesteps)

    initial_loss = None
    final_loss = None
    for step in range(50):
        optimizer.zero_grad()
        pred_noise = model(noisy_latents, timesteps, text_context)
        loss = F.mse_loss(pred_noise, target_noise)
        loss.backward()
        optimizer.step()

        if step == 0:
            initial_loss = loss.item()
        final_loss = loss.item()

    assert final_loss < initial_loss * 0.15, (
        f"Model failed to overfit single batch: {initial_loss:.4f} -> {final_loss:.4f}"
    )


def test_cfg_sampling_runs_end_to_end(model):
    """Smoke test for reverse CFG sampling loop with a short 5-step schedule."""
    scheduler = LinearNoiseScheduler(num_timesteps=5)
    context = torch.randn(1, 8, 512)
    sample = scheduler.sample_cfg(model, shape=(1, 4, 16, 16), text_context=context, guidance_scale=5.0)
    assert sample.shape == (1, 4, 16, 16)
    assert torch.isfinite(sample).all()