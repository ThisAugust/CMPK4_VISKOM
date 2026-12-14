"""Use pretrained weights on a NEW photo/mask, without the experiment dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from inpainting import (Inpainter, check_inputs, masked_input, read_rgb, save_grid,
                        save_json, seed_everything, sha256, square_mask)


def demo_image(image_path, mask_path=None, *, config=None, method="all", prompt="",
               output_dir="outputs/demo", square_ratio=0.25, center=(0.5, 0.5)):
    config = dict(config or {})
    original = read_rgb(image_path)
    original_rgb = np.array(original)
    if mask_path:
        with Image.open(mask_path) as opened:
            mask = ImageOps.exif_transpose(opened).convert("L")
        if mask.size != original.size:
            raise ValueError("Ukuran mask harus sama dengan foto setelah orientasi EXIF. Jangan stretch mask.")
        # Conventional binary masks: white/nonzero fills, black preserves.
        original_mask = (np.array(mask) > 0).astype(np.uint8) * 255
    else:
        original_mask = square_mask((original.height, original.width), square_ratio, center)
    _, original_mask = check_inputs(original_rgb, original_mask)
    # Keep the complete unseen photo (no center crop), reduce longest side for GPU.
    longest = int(config.get("image_size", 512))
    scale = min(1.0, longest / max(original.size))
    working_size = (max(1, round(original.width * scale)), max(1, round(original.height * scale)))
    rgb = np.array(original.resize(working_size, Image.Resampling.LANCZOS))
    mask = np.array(Image.fromarray(original_mask).resize(working_size, Image.Resampling.NEAREST))
    if not mask.any():
        raise ValueError("Mask terlalu kecil setelah resize; naikkan image_size.")
    methods = ["telea", "lama", "sd"] if method == "all" else [method]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 46))
    seed_everything(seed)
    hidden = masked_input(original_rgb, original_mask)
    original.save(output / "before.png")
    Image.fromarray(hidden).save(output / "input.png")
    Image.fromarray(original_mask).save(output / "mask.png")
    images = [original_rgb, hidden]
    records = []
    for name in methods:
        engine = Inpainter(name, config)
        try:
            result, seconds = engine.timed_predict(rgb, mask, prompt=prompt, seed=seed)
            # Restore original dimensions and preserve original unmasked pixels exactly.
            enlarged = np.array(Image.fromarray(result).resize(original.size, Image.Resampling.LANCZOS))
            final = np.where(original_mask[..., None] > 0, enlarged, original_rgb)
            Image.fromarray(final.astype(np.uint8)).save(output / f"{name}.png")
            images.append(final)
            records.append({"method": name, "seconds": seconds, "model": engine.provenance})
        finally:
            engine.close()
    save_grid(output / "comparison.png", images, ["Sebelum", "Input bermask"] + methods, original_mask)
    save_json(output / "demo_config.json", {"config": config, "prompt": prompt, "seed": seed,
              "image_sha256": sha256(image_path), "mask_sha256": sha256(mask_path) if mask_path else None,
              "square_ratio": square_ratio if not mask_path else None, "center": center,
              "original_size": original.size, "working_size": working_size, "results": records,
              "timing": "inference incl. internal preprocessing; excludes model loading, output resize, saving; no warm-up"})
    return output / "comparison.png"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", help="Mask putih=isi, hitam=pertahankan; opsional jika ingin mask persegi otomatis")
    parser.add_argument("--method", choices=["all", "telea", "lama", "sd"], default="all")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--radius", type=float, default=3)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=46)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--ratio", type=float, default=0.25)
    parser.add_argument("--center", nargs=2, type=float, default=[0.5, 0.5])
    parser.add_argument("--model-dir", default="pretrained")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", default="outputs/demo")
    args = parser.parse_args()
    config = {"model_dir": args.model_dir, "device": args.device, "offline": args.offline,
              "telea_radius": args.radius, "sd_steps": args.steps, "sd_guidance": args.guidance,
              "seed": args.seed, "image_size": args.size, "sd_offload": True}
    path = demo_image(args.image, args.mask, config=config, method=args.method, prompt=args.prompt,
                      output_dir=args.output, square_ratio=args.ratio, center=args.center)
    print(path)


if __name__ == "__main__":
    main()
