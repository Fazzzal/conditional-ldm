import torch


class LinearNoiseScheduler:
    """Scaled-linear latent diffusion schedule with CFG reverse sampling."""

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 0.00085,
        beta_end: float = 0.012,
    ):
        self.num_timesteps = num_timesteps
        self.betas = torch.linspace(beta_start**0.5, beta_end**0.5, num_timesteps) ** 2
        self.alphas = 1.0 - self.betas
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)

    def add_noise(
        self, original: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        alpha_bar = self.alpha_cumprod.to(original.device)[timesteps][:, None, None, None]
        return torch.sqrt(alpha_bar) * original + torch.sqrt(1.0 - alpha_bar) * noise

    @torch.no_grad()
    def sample_cfg(
        self,
        model: torch.nn.Module,
        shape: tuple[int, int, int, int],
        text_context: torch.Tensor,
        guidance_scale: float = 7.5,
        device: str = "cpu",
    ) -> torch.Tensor:
        model.eval()
        latents = torch.randn(shape, device=device)
        uncond_context = torch.zeros_like(text_context)

        betas = self.betas.to(device)
        alphas = self.alphas.to(device)
        alpha_cumprod = self.alpha_cumprod.to(device)

        for t_idx in reversed(range(self.num_timesteps)):
            t = torch.full((shape[0],), t_idx, device=device, dtype=torch.long)

            eps_uncond = model(latents, t, uncond_context)
            eps_cond = model(latents, t, text_context)
            eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

            beta_t = betas[t_idx]
            alpha_t = alphas[t_idx]
            alpha_bar_t = alpha_cumprod[t_idx]

            mean = (1.0 / torch.sqrt(alpha_t)) * (
                latents - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * eps
            )
            if t_idx > 0:
                latents = mean + torch.sqrt(beta_t) * torch.randn_like(latents)
            else:
                latents = mean

        return latents