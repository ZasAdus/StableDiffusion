# Text-conditioned latent diffusion on CelebA-HQ

This project trains a Stable-Diffusion-style text-to-image model on
`AlekseyKorshuk/celeba-hq-blip`. It uses the pretrained
`stabilityai/sd-vae-ft-mse` VAE and `openai/clip-vit-large-patch14` text
encoder. The VAE and text encoder are frozen; the conditional U-Net is
initialized from scratch and trained to predict noise.

## Method and paper

The implementation follows the central idea in Rombach et al.,
[High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752):
instead of performing every diffusion step on RGB pixels, a first-stage
autoencoder maps images into a smaller, perceptually useful latent space.
The diffusion model learns the reverse denoising process in that space using
the mean-squared error between sampled Gaussian noise and the U-Net's
prediction. Text is encoded as a sequence of CLIP hidden states and supplied
to the U-Net through cross-attention. This separates perceptual compression
from generative learning and reduces the cost of denoising while retaining
spatial structure.

In this implementation, image latents are sampled from the VAE posterior and
multiplied by the VAE's configured scaling factor. Each batch samples a
timestep and Gaussian noise, adds the noise according to the forward diffusion
schedule, then updates only the U-Net. Empty-caption dropout (10% by default)
trains an unconditional path, enabling classifier-free guidance at inference.
The pretrained VAE and CLIP encoder are not fine-tuned. The model's U-Net is
newly initialized, so training from scratch requires substantial GPU time and
should not be expected to reproduce the paper's or released Stable Diffusion
models' quality on a small training run.

The paper uses a general cross-attention conditioning mechanism; its
text-to-image experiments train a much larger LDM and language transformer.
This project uses a pretrained CLIP text encoder and a smaller, newly
initialized U-Net for the specified CelebA-HQ experiment.

## Setup

Use Python 3.10–3.12 and a PyTorch build suitable for your machine. On Windows,
from PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The first run downloads the dataset and pretrained VAE, tokenizer, and CLIP
weights from Hugging Face. If the dataset requires access approval or
authentication, sign in with `hf auth login` first.

## Train

```powershell
python train.py `
  --output-dir outputs/celeba-sd `
  --resolution 256 `
  --batch-size 4 `
  --gradient-accumulation-steps 4 `
  --max-train-steps 10000 `
  --mixed-precision fp16 `
  --gradient-checkpointing
```

The default image size is 256×256 to keep memory requirements lower; use
`--resolution 512` when GPU memory allows. The training script auto-detects
common image and caption column names. For a dataset with different names,
pass `--image-column` and `--caption-column`. Training saves a
`StableDiffusionPipeline`-compatible directory to `--output-dir`.

## Generate

```powershell
python generate.py `
  --model-dir outputs/celeba-sd `
  --prompt "a close-up portrait of a smiling woman, natural light" `
  --num-images 4 `
  --output-dir generated
```

The generator uses DDIM sampling and classifier-free guidance. Use
`--steps`, `--guidance-scale`, `--seed`, and `--negative-prompt` to adjust
sampling.
