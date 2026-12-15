import argparse

import torch
from diffusers import AutoencoderKL
from torchvision.utils import save_image
from transformers import CLIPTextModel, CLIPTokenizer

from src.mini_unet import MiniConditionalUNet
from src.scheduler import LinearNoiseScheduler


@torch.no_grad()
def encode_text(prompts: list[str], tokenizer, text_encoder, device: str) -> torch.Tensor:
    tokens = tokenizer(
        prompts,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(device)
    return text_encoder(tokens).last_hidden_state.float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="e.g. runs/flowers/best.pt")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--cfg-scale", type=float, default=3.5)
    parser.add_argument("--num-images", type=int, default=4)
    parser.add_argument("--out", default="generated.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    model = MiniConditionalUNet(
        in_channels=4, base_channels=ckpt["base_channels"], context_dim=512, num_heads=4
    ).to(device)
    weights = ckpt.get("ema_model", ckpt["model"])
    model.load_state_dict(weights)
    model.eval()

    dtype = torch.float16 if device == "cuda" else torch.float32
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained(
        "openai/clip-vit-base-patch32", torch_dtype=dtype , use_safetensors=True
).to(device).eval()

    latent_size = ckpt.get("image_size", 128) // 8
    scheduler = LinearNoiseScheduler(num_timesteps=1000)
    context = encode_text([args.prompt] * args.num_images, tokenizer, text_encoder, device)

    latents = scheduler.sample_cfg(
        model,
        shape=(args.num_images, 4, latent_size, latent_size),
        text_context=context,
        guidance_scale=args.cfg_scale,
        device=device,
    )
    with torch.no_grad():
        images = vae.decode((latents / vae.config.scaling_factor).to(dtype)).sample
        images = (images / 2.0 + 0.5).clamp(0.0, 1.0)

    save_image(images, args.out, nrow=2)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()