import torch
from diffusers import AutoencoderKL
from torchvision.utils import save_image
from transformers import CLIPTextModel, CLIPTokenizer

from src.mini_unet import MiniConditionalUNet
from src.sample import encode_text
from src.scheduler import LinearNoiseScheduler

PROMPTS = [
    ("uncond", "", 1.5),
    ("yellow_ctr", "a bright yellow flower with a dark brown center", 3.0),
    ("red_rose", "a single red rose with layered petals", 3.0),
    ("purple_cl", "a cluster of small purple flowers", 3.0),
    ("striped", "a purple flower with white stripes on petals", 3.0),
]

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load("runs/flowers/best.pt", map_location=device, weights_only=False)

model = MiniConditionalUNet(
    in_channels=4, base_channels=ckpt["base_channels"], context_dim=512, num_heads=4
).to(device)
model.load_state_dict(ckpt.get("ema_model", ckpt["model"]))
model.eval()

dtype = torch.float16 if device == "cuda" else torch.float32
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype).to(device).eval()
tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
text_encoder = CLIPTextModel.from_pretrained(
    "openai/clip-vit-base-patch32", torch_dtype=dtype
).to(device).eval()

latent_size = ckpt.get("image_size", 128) // 8
scheduler = LinearNoiseScheduler(num_timesteps=1000)

with torch.no_grad():
    for name, prompt, cfg in PROMPTS:
        context = encode_text([prompt], tokenizer, text_encoder, device)
        latents = scheduler.sample_cfg(
            model,
            shape=(1, 4, latent_size, latent_size),
            text_context=context,
            guidance_scale=cfg,
            device=device,
        )
        images = vae.decode((latents / vae.config.scaling_factor).to(dtype)).sample
        images = (images / 2.0 + 0.5).clamp(0.0, 1.0)
        out_path = f"eval_{name}.png"
        save_image(images, out_path, nrow=1)
        print(f"Saved {out_path}")