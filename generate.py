import argparse
from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Generate images from a trained model.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("generated"))
    parser.add_argument("--num-images", type=int, default=1)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.num_images < 1 or args.steps < 1:
        parser.error("--num-images and --steps must be positive.")
    if args.height < 64 or args.width < 64 or args.height % 8 or args.width % 8:
        parser.error("--height and --width must be at least 64 and divisible by 8.")
    return args


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    pipeline = StableDiffusionPipeline.from_pretrained(
        args.model_dir,
        torch_dtype=dtype,
    )
    pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
    pipeline = pipeline.to(device)

    generator = torch.Generator(device=device).manual_seed(args.seed)
    result = pipeline(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_images_per_prompt=args.num_images,
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(result.images, start=1):
        image.save(args.output_dir / f"image-{index:03d}.png")
    print(f"Saved {len(result.images)} image(s) to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
