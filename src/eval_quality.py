import argparse
import os

import torch
from diffusers import AutoencoderKL
from torchvision.utils import save_image
from transformers import CLIPTextModel, CLIPTokenizer

from src.mini_unet import MiniConditionalUNet
from src.scheduler import LinearNoiseScheduler

# (filename_tag, prompt_text, cfg_scale)
TEST_CASES = [
    # 1. Unconditional baseline (tests U-Net + scheduler without text)
    ("01_uncond", "none", 0.0),
    # 2. Core in-distribution prompts (color + center binding)
    ("02_sunflower", "a bright yellow flower with a dark brown center", 3.0),
    ("03_red_rose", "a single red rose with layered petals and green leaves", 3.0),
    ("04_white_daisy", "a white flower with wide petals and a yellow center", 3.0),
    # 3. Shape & composition (structural control)
    ("05_purple_cluster", "a cluster of small purple flowers on a green stem", 3.0),
    ("06_orange_pointed", "a large orange flower with pointed petals", 3.0),
    ("07_pink_bell", "a delicate pink bell-shaped flower hanging from a stem", 3.0),
    # 4. Fine detail & contrast (sharpness ceiling)
    ("08_striped", "a purple flower with white stripes on the petals", 3.0),
    ("09_spotted", "a yellow flower with dark red spots near the center", 3.0),
    # 5. Compositional stress tests (generalization vs. memorization)
    ("10_blue_rose", "a deep blue rose with green leaves", 3.5),
    ("11_purple_sunflower", "a purple sunflower with a bright yellow center", 3.5),
    # 6. CFG scale sweep on the same prompt & seed (guidance sensitivity)
    ("12_cfg_1.0", "a bright yellow flower with a dark brown center", 1.0),
    ("13_cfg_3.0", "a bright yellow flower with a dark brown center", 3.0),
    ("14_cfg_5.0", "a bright yellow flower with a dark brown center", 5.0),
    ("15_cfg_7.5", "a bright yellow flower with a dark brown center", 7.5),
]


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
    parser.add_argument("--checkpoint", default="runs/flowers/latest.pt")
    parser.add_argument("--out-dir", default="eval_outputs")
    parser.add_argument("--num-images", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Running quality evaluation on {device} using {args.checkpoint}...")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = MiniConditionalUNet(
        in_channels=4,
        base_channels=ckpt["base_channels"],
        context_dim=512,
        num_heads=4,
    ).to(device)
    model.load_state_dict(ckpt.get("ema_model", ckpt["model"]))
    model.eval()

    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse", torch_dtype=dtype
    ).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained(
        "openai/clip-vit-base-patch32", torch_dtype=dtype
    ).to(device).eval()

    latent_size = ckpt.get("image_size", 128) // 8
    scheduler = LinearNoiseScheduler(num_timesteps=1000)

    summary_images = []
    cfg_sweep_images = []

    for tag, prompt, cfg_scale in TEST_CASES:
        torch.manual_seed(args.seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(args.seed)

        context = encode_text([prompt] * args.num_images, tokenizer, text_encoder, device)
        latents = scheduler.sample_cfg(
            model,
            shape=(args.num_images, 4, latent_size, latent_size),
            text_context=context,
            guidance_scale=cfg_scale,
            device=device,
        )

        with torch.no_grad():
            images = vae.decode((latents / vae.config.scaling_factor).to(dtype)).sample
            images = (images / 2.0 + 0.5).clamp(0.0, 1.0).cpu()

        out_path = os.path.join(args.out_dir, f"{tag}.png")
        nrow = 2 if args.num_images > 1 else 1
        save_image(images, out_path, nrow=nrow)
        print(f"Saved {out_path} | cfg={cfg_scale} | prompt='{prompt}'")

        if tag.startswith(("12_", "13_", "14_", "15_")):
            cfg_sweep_images.append(images[0])
        else:
            summary_images.append(images[0])

    # Save combined comparison strips for quick visual inspection / README
    save_image(summary_images, os.path.join(args.out_dir, "summary_prompts.png"), nrow=4)
    save_image(cfg_sweep_images, os.path.join(args.out_dir, "summary_cfg_sweep.png"), nrow=4)
    print(f"Done. Combined grids saved in {args.out_dir}/")


if __name__ == "__main__":
    main()