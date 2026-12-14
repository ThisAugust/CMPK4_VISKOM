"""NRP 5054241046: shared inference for experiments and unseen-image demos.

White/nonzero mask = fill; black = preserve. No training or epochs.
"""
from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.metrics import structural_similarity

SD_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"
LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
METHODS = ("telea", "lama", "sd")


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Same seed/environment improves repeatability; different GPUs may differ.


def device_name(requested="auto"):
    import torch
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU tidak tersedia. Aktifkan accelerator GPU di Kaggle.")
    if requested not in ("cpu", "cuda"):
        raise ValueError("device harus auto, cpu, atau cuda")
    return requested


def environment_info():
    import torch
    packages = {}
    for name in ("torch", "torchvision", "numpy", "Pillow", "opencv-python-headless",
                 "scikit-image", "pandas", "matplotlib", "diffusers", "transformers",
                 "accelerate", "huggingface-hub", "safetensors", "lpips"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return {"python": platform.python_version(), "platform": platform.platform(),
            "cpu": platform.processor(), "cpu_count": os.cpu_count(),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "packages": packages}


def read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def experiment_image(path, size=512):
    """Use an explicit center square crop; never modify the original photo."""
    image = read_rgb(path)
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    box = (left, top, left + side, top + side)
    result = image.crop(box).resize((size, size), Image.Resampling.LANCZOS)
    return np.array(result), {"oriented_size": [width, height], "crop_box": box,
                              "processed_size": [size, size]}


def square_mask(shape, ratio, center=(0.5, 0.5)):
    height, width = shape[:2]
    if not 0 < ratio < 1 or any(not 0 <= c <= 1 for c in center):
        raise ValueError("Rasio harus 0 < r < 1; pusat mask harus 0..1.")
    side = max(1, round(math.sqrt(height * width * ratio)))
    if side > min(height, width):
        raise ValueError("Mask persegi terlalu besar untuk rasio aspek ini.")
    x = round(center[0] * (width - 1) - (side - 1) / 2)
    y = round(center[1] * (height - 1) - (side - 1) / 2)
    if x < 0 or y < 0 or x + side > width or y + side > height:
        raise ValueError("Pusat mask terlalu dekat tepi. Geser pusat agar mask utuh.")
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y:y + side, x:x + side] = 255
    return mask


def check_inputs(image, mask):
    image = np.asarray(image, dtype=np.uint8)
    mask = np.asarray(mask)
    if image.ndim != 3 or image.shape[2] != 3 or mask.shape != image.shape[:2]:
        raise ValueError("Foto harus RGB dan ukuran mask harus sama dengan foto.")
    mask = (mask > 0).astype(np.uint8) * 255
    if not mask.any():
        raise ValueError("Mask kosong: beri warna putih pada area yang akan diisi.")
    return image, mask


def mask_box(mask):
    yy, xx = np.where(mask > 0)
    if not len(xx):
        raise ValueError("Mask kosong")
    return int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)


def masked_input(image, mask):
    # Remove hidden pixels BEFORE handing the input to any model: no GT leakage.
    result = image.copy()
    result[mask > 0] = 0
    return result


class Inpainter:
    """Loads at most one method at a time, keeping Kaggle GPU memory bounded."""

    def __init__(self, method, config):
        if method not in METHODS:
            raise ValueError(f"Metode harus salah satu {METHODS}")
        self.method, self.config = method, dict(config)
        self.device = device_name(config.get("device", "auto"))
        self.model = None
        self.provenance = {"method": method}
        if method == "telea":
            return
        import torch
        root = Path(config.get("model_dir", "pretrained"))
        offline = config.get("offline", False)
        if method == "lama":
            path = root / "big-lama.pt"
            if not path.is_file():
                if offline:
                    raise FileNotFoundError(f"Bobot offline tidak ditemukan: {path}")
                root.mkdir(parents=True, exist_ok=True)
                partial = path.with_suffix(".download")
                torch.hub.download_url_to_file(LAMA_URL, str(partial), progress=True)
                partial.replace(path)
            self.model = torch.jit.load(str(path), map_location=self.device).eval()
            self.provenance.update(source=LAMA_URL, sha256=sha256(path),
                                   file="big-lama.pt", format="TorchScript export of big-LaMa")
        else:
            from diffusers import StableDiffusionInpaintPipeline
            from huggingface_hub import snapshot_download
            path = root / "sd15_inpainting"
            receipt = root / "sd15_source.json"
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            if (path / "model_index.json").exists():
                self.model = StableDiffusionInpaintPipeline.from_pretrained(
                    str(path), torch_dtype=dtype, local_files_only=True,
                    use_safetensors=True)
                self.provenance.update(json.loads(receipt.read_text()) if receipt.exists()
                                       else {"source": str(path), "revision": "local copy"})
            else:
                if offline:
                    raise FileNotFoundError(f"Folder bobot SD offline tidak ditemukan: {path}")
                root.mkdir(parents=True, exist_ok=True)
                # Resolve and record an immutable HF revision before loading.
                snapshot = snapshot_download(
                    SD_ID, revision=config.get("sd_revision", "main"),
                    allow_patterns=["model_index.json", "scheduler/*.json", "tokenizer/*.json",
                                    "tokenizer/merges.txt", "feature_extractor/*.json",
                                    "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
                                    "safety_checker/config.json", "safety_checker/model.fp16.safetensors",
                                    "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
                                    "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors"],
                    cache_dir=str(root / "hf_cache"))
                revision = Path(snapshot).name
                self.model = StableDiffusionInpaintPipeline.from_pretrained(
                    snapshot, torch_dtype=dtype, variant="fp16", use_safetensors=True)
                self.model.save_pretrained(str(path), safe_serialization=True)
                self.provenance.update(source=SD_ID, revision=revision)
                save_json(receipt, self.provenance)
            if self.model.unet.config.in_channels != 9:
                raise ValueError("Gunakan checkpoint khusus inpainting dengan U-Net 9 kanal.")
            if self.device == "cuda" and config.get("sd_offload", True):
                self.model.enable_model_cpu_offload()
            else:
                self.model.to(self.device)
            self.model.enable_vae_slicing()
            self.model.set_progress_bar_config(disable=True)

    def predict(self, image, mask, prompt="", seed=46, radius=None, steps=None):
        image, mask = check_inputs(image, mask)
        hidden = masked_input(image, mask)
        if self.method == "telea":
            radius = float(radius if radius is not None else self.config.get("telea_radius", 3))
            if radius <= 0:
                raise ValueError("Radius harus positif")
            candidate = cv2.inpaint(hidden, mask, radius, cv2.INPAINT_TELEA)
        elif self.method == "lama":
            import torch
            height, width = image.shape[:2]
            ph, pw = (-height) % 8, (-width) % 8
            padded = np.pad(hidden, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
            padded_mask = np.pad(mask, ((0, ph), (0, pw)), mode="symmetric")
            x = torch.from_numpy(padded.copy()).permute(2, 0, 1)[None].float().to(self.device) / 255
            m = torch.from_numpy(padded_mask.copy())[None, None].float().to(self.device) / 255
            with torch.inference_mode():
                prediction = self.model(x, m)
            candidate = prediction[0].permute(1, 2, 0).cpu().numpy()[:height, :width]
            candidate = np.clip(candidate * 255, 0, 255).round().astype(np.uint8)
        else:
            import torch
            steps = int(steps if steps is not None else self.config.get("sd_steps", 30))
            if steps < 1:
                raise ValueError("Langkah inferensi harus >= 1")
            height, width = image.shape[:2]
            ph, pw = (-height) % 8, (-width) % 8
            padded = np.pad(hidden, ((0, ph), (0, pw), (0, 0)), mode="edge")
            padded_mask = np.pad(mask, ((0, ph), (0, pw)), mode="constant")
            with torch.inference_mode():
                output = self.model(
                    prompt=str(prompt), image=Image.fromarray(padded),
                    mask_image=Image.fromarray(padded_mask),
                    width=padded.shape[1], height=padded.shape[0],
                    num_inference_steps=steps, strength=1.0,
                    guidance_scale=float(self.config.get("sd_guidance", 7.5)),
                    generator=torch.Generator(device="cpu").manual_seed(int(seed)))
            if output.nsfw_content_detected and any(output.nsfw_content_detected):
                raise RuntimeError("SD safety checker menandai hasil; hasil tidak dinilai sebagai output normal.")
            candidate = np.asarray(output.images[0])[:height, :width]
        # All methods preserve the exact same known pixels.
        return np.where(mask[..., None] > 0, candidate, image).astype(np.uint8)

    def timed_predict(self, *args, **kwargs):
        import torch
        if self.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = self.predict(*args, **kwargs)
        if self.device == "cuda":
            torch.cuda.synchronize()
        return result, time.perf_counter() - start

    def close(self):
        if self.model is not None and hasattr(self.model, "maybe_free_model_hooks"):
            self.model.maybe_free_model_hooks()
        self.model = None
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def psnr(a, b):
    error = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if error == 0 else float(10 * np.log10(255 ** 2 / error))


def region_metrics(reference, prediction, mask):
    """Masked region = exact square crop, not a black-padded whole image.

    SSIM/LPIPS are patch metrics. This definition is valid for the assigned
    square masks. Arbitrary object masks are used for qualitative demo only.
    """
    reference, mask = check_inputs(reference, mask)
    if prediction.shape != reference.shape:
        raise ValueError("Ukuran hasil dan ground truth berbeda")
    x1, y1, x2, y2 = mask_box(mask)
    if not np.all(mask[y1:y2, x1:x2] > 0):
        raise ValueError("Evaluasi crop memerlukan mask persegi/persegi panjang penuh.")
    regions = {"full": (reference, prediction),
               "mask": (reference[y1:y2, x1:x2], prediction[y1:y2, x1:x2])}
    values = {}
    for region, (a, b) in regions.items():
        win = min(7, min(a.shape[:2]))
        win -= (win % 2 == 0)
        if win < 3:
            raise ValueError("Area terlalu kecil untuk SSIM")
        values[f"psnr_{region}"] = psnr(a, b)
        values[f"ssim_{region}"] = float(structural_similarity(
            a, b, data_range=255, channel_axis=2, win_size=win))
    return values, regions


class Metrics:
    def __init__(self, cache_root):
        import torch
        import lpips
        # Keep LPIPS on CPU so it never competes with SD for GPU memory.
        torch.hub.set_dir(str(Path(cache_root) / "torch_cache"))
        self.model = lpips.LPIPS(net="alex", verbose=False).cpu().eval()

    def __call__(self, reference, prediction, mask):
        import torch
        values, regions = region_metrics(reference, prediction, mask)
        for region, (a, b) in regions.items():
            if min(a.shape[:2]) < 64:
                raise ValueError("Crop LPIPS terlalu kecil; gunakan image_size 512 untuk eksperimen.")
            a = torch.from_numpy(a.copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
            b = torch.from_numpy(b.copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
            with torch.inference_mode():
                values[f"lpips_{region}"] = float(self.model(a, b).item())
        return values


def save_grid(path, images, titles, mask=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    count = len(images)
    rows = 2 if mask is not None else 1
    fig, axes = plt.subplots(rows, count, figsize=(3.2 * count, 3.3 * rows), squeeze=False)
    for col, (img, title) in enumerate(zip(images, titles)):
        axes[0, col].imshow(img)
        axes[0, col].set_title(title)
        axes[0, col].axis("off")
        if rows == 2:
            x1, y1, x2, y2 = mask_box(mask)
            axes[1, col].imshow(img[y1:y2, x1:x2])
            axes[1, col].set_title("Zoom mask")
            axes[1, col].axis("off")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
