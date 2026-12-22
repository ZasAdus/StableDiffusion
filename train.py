import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from datasets import load_dataset
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, CLIPTextModel


DEFAULT_DATASET = "AlekseyKorshuk/celeba-hq-blip"
DEFAULT_VAE = "stabilityai/sd-vae-ft-mse"
DEFAULT_TEXT_ENCODER = "openai/clip-vit-large-patch14"


def resolve_column(columns, requested, candidates, description):
    if requested:
        if requested not in columns:
            raise ValueError(
                f"Column {requested!r} was not found. Available columns: {columns}"
            )
        return requested

    column_by_lowercase = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate in column_by_lowercase:
            return column_by_lowercase[candidate]

    raise ValueError(
        f"Could not identify the {description} column. Available columns: {columns}. "
        f"Pass it explicitly with the corresponding --{description}-column option."
    )


class ImageCaptionDataset(Dataset):
    def __init__(
        self,
        dataset,
        image_column,
        caption_column,
        tokenizer,
        resolution,
        caption_dropout_probability,
    ):
        self.dataset = dataset
        self.image_column = image_column
        self.caption_column = caption_column
        self.tokenizer = tokenizer
        self.resolution = resolution
        self.caption_dropout_probability = caption_dropout_probability

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        example = self.dataset[index]
        image = example[self.image_column]
        if not isinstance(image, Image.Image):
            raise TypeError(
                f"Expected a decoded PIL image in column {self.image_column!r}, "
                f"got {type(image).__name__}."
            )

        image = ImageOps.fit(
            image.convert("RGB"),
            (self.resolution, self.resolution),
            method=Image.Resampling.BICUBIC,
            centering=(0.5, 0.5),
        )
        pixel_values = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        pixel_values = torch.from_numpy(pixel_values).permute(2, 0, 1)

        caption = example[self.caption_column]
        if isinstance(caption, dict):
            caption = caption.get("text", caption.get("caption", ""))
        if isinstance(caption, (list, tuple)):
            caption = caption[0] if caption else ""
        if caption is None:
            caption = ""
        if random.random() < self.caption_dropout_probability:
            caption = ""

        input_ids = self.tokenizer(
            str(caption),
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids[0]

        return {"pixel_values": pixel_values, "input_ids": input_ids}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a text-conditioned latent diffusion model."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--split", default="train")
    parser.add_argument("--image-column")
    parser.add_argument("--caption-column")
    parser.add_argument("--vae", default=DEFAULT_VAE)
    parser.add_argument("--text-encoder", default=DEFAULT_TEXT_ENCODER)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/celeba-sd"))
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-train-steps", type=int, default=10000)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--lr-warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--caption-dropout-probability", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--mixed-precision", choices=("no", "fp16", "bf16"), default="no")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.resolution < 64 or args.resolution % 8:
        parser.error("--resolution must be at least 64 and divisible by 8.")
    if args.batch_size < 1 or args.gradient_accumulation_steps < 1:
        parser.error("Batch size and gradient accumulation steps must be positive.")
    if args.max_train_steps < 1 or args.num_workers < 0:
        parser.error("Training steps must be positive and workers cannot be negative.")
    if not 0.0 <= args.caption_dropout_probability <= 1.0:
        parser.error("--caption-dropout-probability must be between 0 and 1.")
    return args


def main():
    args = parse_args()
    set_seed(args.seed)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.dataset, split=args.split)
    image_column = resolve_column(
        dataset.column_names,
        args.image_column,
        ("image", "img", "picture"),
        "image",
    )
    caption_column = resolve_column(
        dataset.column_names,
        args.caption_column,
        ("caption", "text", "blip_caption", "prompt", "description"),
        "caption",
    )

    tokenizer = AutoTokenizer.from_pretrained(args.text_encoder, use_fast=True)
    text_encoder = CLIPTextModel.from_pretrained(args.text_encoder)
    vae = AutoencoderKL.from_pretrained(args.vae)

    dataset = ImageCaptionDataset(
        dataset=dataset,
        image_column=image_column,
        caption_column=caption_column,
        tokenizer=tokenizer,
        resolution=args.resolution,
        caption_dropout_probability=args.caption_dropout_probability,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=accelerator.device.type == "cuda",
    )

    vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
    if args.resolution % vae_scale_factor:
        raise ValueError(
            f"Resolution must be divisible by the VAE scale factor "
            f"({vae_scale_factor})."
        )
    scaling_factor = getattr(vae.config, "scaling_factor", None)
    if scaling_factor is None:
        raise ValueError("The selected VAE config does not define scaling_factor.")

    unet = UNet2DConditionModel(
        sample_size=args.resolution // vae_scale_factor,
        in_channels=vae.config.latent_channels,
        out_channels=vae.config.latent_channels,
        layers_per_block=2,
        block_out_channels=(320, 640, 1280, 1280),
        down_block_types=(
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "DownBlock2D",
        ),
        up_block_types=(
            "UpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
        ),
        cross_attention_dim=text_encoder.config.hidden_size,
        attention_head_dim=8,
    )
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    vae.eval()
    text_encoder.eval()
    unet.train()

    optimizer = torch.optim.AdamW(
        unet.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    lr_scheduler = get_scheduler(
        "constant_with_warmup",
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=args.max_train_steps,
    )
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        prediction_type="epsilon",
    )

    unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, dataloader, lr_scheduler
    )
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    vae.to(device=accelerator.device, dtype=weight_dtype)
    text_encoder.to(device=accelerator.device, dtype=weight_dtype)

    global_step = 0
    optimizer.zero_grad(set_to_none=True)
    while global_step < args.max_train_steps:
        for batch in dataloader:
            with accelerator.accumulate(unet), accelerator.autocast():
                pixel_values = batch["pixel_values"].to(dtype=weight_dtype)
                input_ids = batch["input_ids"]

                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * scaling_factor
                    encoder_hidden_states = text_encoder(input_ids)[0]

                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=latents.device,
                    dtype=torch.long,
                )
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                noise_prediction = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                ).sample
                loss = F.mse_loss(noise_prediction.float(), noise.float())

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(unet.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                if accelerator.is_main_process and global_step % 100 == 0:
                    accelerator.print(
                        f"step={global_step}/{args.max_train_steps} "
                        f"loss={loss.detach().item():.4f} "
                        f"lr={lr_scheduler.get_last_lr()[0]:.2e}"
                    )
                if global_step >= args.max_train_steps:
                    break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        pipeline = StableDiffusionPipeline(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=accelerator.unwrap_model(unet),
            scheduler=noise_scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
        pipeline.save_pretrained(args.output_dir, safe_serialization=True)
        accelerator.print(f"Saved trained pipeline to {args.output_dir.resolve()}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
