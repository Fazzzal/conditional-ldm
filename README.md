# Conditional Latent Diffusion Model (From Scratch in PyTorch)

A text-conditioned Latent Diffusion Model (`MiniConditionalUNet`, ~12M parameters) implemented from scratch in PyTorch without high-level diffusion training wrappers. The model operates in the frozen latent space of `stabilityai/sd-vae-ft-mse` conditioned on `openai/clip-vit-base-patch32` text embeddings, and is trained end-to-end on free-tier Kaggle GPUs.

## Architecture & Training Pipeline

* **Latent Space:** Encodes RGB images ($128 \times 128$ or $256 \times 256$) into $4$-channel latents ($16 \times 16$ or $32 \times 32$) via a frozen Stable Diffusion VAE.
* **Custom U-Net (`src/mini_unet.py`):**
  * Sinusoidal timestep embeddings (`src/embeddings.py`) injected into residual blocks (`src/blocks.py`).
  * Spatial self-attention and multi-head cross-attention paired with a Transformer Feed-Forward Network (`src/attention.py`).
  * Skip connections across encoder/decoder stages with `base_channels=96` (~12M parameters).
* **Diffusion Schedule & Conditioning (`src/scheduler.py`):**
  * Stable Diffusion scaled-linear noise schedule ($\beta_{\text{start}} = 0.00085$, $\beta_{\text{end}} = 0.012$, $T = 1000$).
  * Classifier-Free Guidance (CFG) with 10% null-context conditioning dropout during training.
* **Training Engine (`src/train_kaggle.py`):**
  * Pre-cached latent and CLIP text embeddings for fast single-GPU iteration.
  * Mixed-precision (`torch.amp`), gradient clipping, cosine learning-rate annealing, Exponential Moving Average (EMA) weights, and session-resumable checkpointing.

---

## Results: Oxford Flowers 102 (8,189 Images)

Trained from scratch on the full `kaiyuyue/oxford-flowers-102-captions` dataset (all splits combined, 8,189 image-caption pairs) at $128 \times 128$ resolution for 300 epochs.

### Diagnostic Prompt Grid (`src/eval_quality.py`)

![Oxford Flowers Diagnostic Prompt Grid](assets/summary_prompts.png)

* **Row 1 (Baseline & Core Binding):** Unconditional (`CFG=0.0`), yellow flower with dark brown center, red rose with layered petals, white flower with yellow center.
* **Row 2 (Structure & Fine Detail):** Purple flower cluster, orange flower with pointed petals, hanging pink bell-shaped flower, purple flower with white stripes.
* **Row 3 (Detail & OOD Stress Tests):** Yellow flower with red spots, deep blue rose (OOD), purple sunflower (OOD).

**Key Takeaway:** In-distribution color, petal shape, and center-color binding converge cleanly, while unseen species-color combinations (e.g., *deep blue rose*, *purple sunflower*) mark the expected generalization boundary of a 12M-parameter model trained from scratch on 8,189 images.

### Classifier-Free Guidance (CFG) Sweep

Same random seed (`42`) evaluated at `CFG = 1.0, 3.0, 5.0, 7.5`:

![Oxford Flowers CFG Sweep](assets/summary_cfg_sweep.png)

---

## Engineering & Failure Analysis

1. **Data-Scaling & Mode Collapse (Pokemon 833 vs. Flowers 8,189):**
   Initial training on `diffusers/pokemon-gpt4-captions` (833 images, ~1 sample per unique creature) learned color palettes and centered compositions, but collapsed to repeated silhouettes at high CFG (`5.0–8.0`). Scaling 10× to Oxford Flowers 102 (40–258 samples per species) eliminated mode collapse and enabled reliable prompt conditioning.
2. **Residual Magnitude Bug in Cross-Attention:**
   An early version of `CrossAttentionBlock` added `GroupNorm(x)` back onto the unnormalized residual stream (`x + (norm(x) + attn_out)`), distorting feature scales and degrading unconditional samples. Separating the unnormalized skip path (`x_flat + attn_out`) immediately restored clean petal structure.
3. **Latent-Space Augmentation Artifacts:**
   Random horizontal flipping directly on pre-encoded VAE latents introduced subtle artifacts because the SD-VAE is not strictly flip-equivariant in latent space; removing latent-space flips improved edge sharpness.

---

## Repository Structure

```text
conditional-ldm/
├── src/
│   ├── attention.py       # SpatialSelfAttention and CrossAttentionBlock (+ FFN)
│   ├── blocks.py          # Time-conditioned ResBlocks, Downsample, Upsample
│   ├── embeddings.py      # Sinusoidal timestep embeddings
│   ├── mini_unet.py       # MiniConditionalUNet (~12M params)
│   ├── scheduler.py       # Scaled-linear noise schedule & CFG reverse sampler
│   ├── train_kaggle.py    # Latent/CLIP caching, EMA, AMP, resumable trainer
│   ├── sample.py          # Single-prompt CLI inference script
│   └── eval_quality.py    # Fixed-seed diagnostic & CFG sweep evaluation suite
├── tests/
│   └── test_mini_unet.py  # 7 unit & single-batch convergence tests
├── assets/                # Sample grids and CFG sweeps
└── pyproject.toml         # Ruff & pytest configuration