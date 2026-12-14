import argparse
import copy
import os
import random
import time

import torch
import torch.nn.functional as F
from datasets import concatenate_datasets, load_dataset
from diffusers import AutoencoderKL
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.utils import save_image
from transformers import CLIPTextModel, CLIPTokenizer

from src.mini_unet import MiniConditionalUNet
from src.scheduler import LinearNoiseScheduler

DATASET_CONFIGS = {
    "pokemon": {
        "hf_id": "diffusers/pokemon-gpt4-captions",
        "epochs": 600,
        "batch_size": 32,
        "lr": 2e-4,
        "sample_prompts": [
            "a yellow electric mouse creature with red cheeks",
            "a blue water turtle pokemon on a white background",
            "a fiery orange dragon with wings",
            "a green plant dinosaur with a bulb on its back",
        ],
    },
    "flowers": {
        "hf_id": "kaiyuyue/oxford-flowers-102-captions",
        "epochs": 250,
        "batch_size": 64,
        "lr": 2e-4,
        "sample_prompts": [
            "a bright yellow sunflower with dark brown center",
            "a single red rose with green leaves",
            "a cluster of purple lavender flowers",
            "a white daisy with a yellow stamen",
        ],
    },
}


def extract_caption(row: dict) -> str:
    for key in ("text", "en_text", "caption", "captions"):
        if row.get(key):
            val = row[key]
            return random.choice(val) if isinstance(val, list) else str(val)
    raise KeyError(f"No caption column found in keys: {list(row.keys())}")


@torch.no_grad()
def build_or_load_cache(dataset_name: str, image_size: int, cache_path: str, device: str):
    if os.path.exists(cache_path):
        print(f"Loading pre-computed cache from {cache_path}...")
        data = torch.load(cache_path, map_location="cpu", weights_only=True)
        return data["latents"], data["text_embeds"]

    print(f"Building {image_size}x{image_size} latent + CLIP cache for '{dataset_name}' (runs once)...")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    cfg = DATASET_CONFIGS[dataset_name]

    # Load and merge all available splits (e.g., train + validation + test)
    ds_dict = load_dataset(cfg["hf_id"])
    raw_ds = concatenate_datasets(list(ds_dict.values()))
    print(f"Loaded splits {list(ds_dict.keys())} -> {len(raw_ds)} total samples")

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    dtype = torch.float16 if device == "cuda" else torch.float32
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained(
        "openai/clip-vit-base-patch32", torch_dtype=dtype
    ).to(device).eval()

    all_latents, all_embeds = [], []
    batch_imgs, batch_caps = [], []
    batch_size = 32

    for idx in range(len(raw_ds)):
        row = raw_ds[idx]
        batch_imgs.append(transform(row["image"].convert("RGB")))
        batch_caps.append(extract_caption(row))

        if len(batch_imgs) == batch_size or idx == len(raw_ds) - 1:
            imgs = torch.stack(batch_imgs).to(device, dtype=dtype)
            latents = vae.encode(imgs).latent_dist.mean * vae.config.scaling_factor

            tokens = tokenizer(
                batch_caps, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
            ).input_ids.to(device)
            embeds = text_encoder(tokens).last_hidden_state

            all_latents.append(latents.half().cpu())
            all_embeds.append(embeds.half().cpu())
            batch_imgs.clear()
            batch_caps.clear()

    latents_tensor = torch.cat(all_latents, dim=0)
    embeds_tensor = torch.cat(all_embeds, dim=0)

    tmp_path = cache_path + ".tmp"
    torch.save({"latents": latents_tensor, "text_embeds": embeds_tensor}, tmp_path)
    os.replace(tmp_path, cache_path)

    del vae, text_encoder
    if device == "cuda":
        torch.cuda.empty_cache()

    print(f"Saved cache ({latents_tensor.shape[0]} samples, latent={tuple(latents_tensor.shape[1:])}) to {cache_path}")
    return latents_tensor, embeds_tensor


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float):
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.mul_(decay).add_(p, alpha=1.0 - decay)


@torch.no_grad()
def save_samples(ema_model, scheduler, prompts, out_path, device, image_size=128, cfg_scale=3.5):
    dtype = torch.float16 if device == "cuda" else torch.float32
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained(
        "openai/clip-vit-base-patch32", torch_dtype=dtype
    ).to(device).eval()

    tokens = tokenizer(
        prompts, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
    ).input_ids.to(device)
    context = text_encoder(tokens).last_hidden_state.float()

    latent_size = image_size // 8
    latents = scheduler.sample_cfg(
        ema_model,
        shape=(len(prompts), 4, latent_size, latent_size),
        text_context=context,
        guidance_scale=cfg_scale,
        device=device,
    )
    images = vae.decode((latents / vae.config.scaling_factor).to(dtype)).sample
    images = (images / 2.0 + 0.5).clamp(0.0, 1.0)
    save_image(images, out_path, nrow=2)

    del vae, text_encoder
    if device == "cuda":
        torch.cuda.empty_cache()


def save_checkpoint(path: str, payload: dict):
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def train(args):
    start_time = time.time()
    cfg = DATASET_CONFIGS[args.dataset]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    out_dir = os.path.join(args.output_dir, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    cache_path = args.cache_path or os.path.join(
        args.output_dir, "cache", f"{args.dataset}_{args.image_size}.pt"
    )

    latents_all, embeds_all = build_or_load_cache(
        args.dataset, args.image_size, cache_path, device
    )
    loader = DataLoader(
        TensorDataset(latents_all, embeds_all),
        batch_size=args.batch_size or cfg["batch_size"],
        shuffle=True,
        drop_last=True,
        pin_memory=use_amp,
    )

    total_epochs = args.epochs or cfg["epochs"]
    model = MiniConditionalUNet(
        in_channels=4, base_channels=args.base_channels, context_dim=512, num_heads=4
    ).to(device)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)

    scheduler = LinearNoiseScheduler(num_timesteps=1000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-2)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_epochs, eta_min=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    global_step = 0
    best_loss = float("inf")

    if args.resume and os.path.exists(args.resume):
        print(f"Resuming full training state from {args.resume}...")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        best_loss = ckpt.get("best_loss", float("inf"))
        print(f"Resumed at epoch {start_epoch} (global_step={global_step}, best_loss={best_loss:.4f})")

    latest_path = os.path.join(out_dir, "latest.pt")
    best_path = os.path.join(out_dir, "best.pt")

    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        running_loss = 0.0

        for latents, text_context in loader:
            latents = latents.to(device, dtype=torch.float32)
            text_context = text_context.to(device, dtype=torch.float32)

            if random.random() < 0.5:
                latents = torch.flip(latents, dims=[-1])

            text_context = MiniConditionalUNet.apply_conditioning_dropout(text_context, drop_prob=0.1)
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, scheduler.num_timesteps, (latents.size(0),), device=device)
            noisy_latents = scheduler.add_noise(latents, noise, timesteps)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_noise = model(noisy_latents, timesteps, text_context)
                loss = F.mse_loss(pred_noise, noise)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            ema_decay = min(args.ema_decay, (1 + global_step) / (10 + global_step))
            update_ema(ema_model, model, ema_decay)
            running_loss += loss.item()

        lr_scheduler.step()
        avg_loss = running_loss / len(loader)
        elapsed_hrs = (time.time() - start_time) / 3600.0
        print(
            f"[{args.dataset}] Epoch {epoch:03d}/{total_epochs} | "
            f"Loss: {avg_loss:.4f} | LR: {lr_scheduler.get_last_lr()[0]:.2e} | "
            f"Elapsed: {elapsed_hrs:.2f}h"
        )

        state = {
            "epoch": epoch,
            "global_step": global_step,
            "best_loss": min(best_loss, avg_loss),
            "base_channels": args.base_channels,
            "image_size": args.image_size,
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "scaler": scaler.state_dict(),
        }

        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(best_path, state)

        time_up = elapsed_hrs >= args.max_hours
        if epoch % args.save_every == 0 or epoch == total_epochs or time_up:
            save_checkpoint(latest_path, state)
            save_samples(
                ema_model,
                scheduler,
                cfg["sample_prompts"],
                os.path.join(out_dir, f"samples_epoch_{epoch:03d}.png"),
                device,
                image_size=args.image_size,
            )

        if time_up:
            print(f"Reached --max-hours ({args.max_hours}h). Saved latest.pt cleanly for next Kaggle session.")
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["pokemon", "flowers"], required=True)
    parser.add_argument("--image-size", type=int, choices=[128, 256], default=128)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--base-channels", type=int, default=96)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--max-hours", type=float, default=11.0)
    parser.add_argument("--output-dir", default="/kaggle/working/runs")
    parser.add_argument("--cache-path", default=None)
    parser.add_argument("--resume", default=None)
    train(parser.parse_args())