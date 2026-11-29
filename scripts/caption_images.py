#!/usr/bin/env python3
"""
Auto-caption training images using a Vision Language Model (mlx-vlm).

Works around GPU memory limits by pre-resizing images to 224px before
passing them to the model, which drastically reduces the visual token
count that the vision encoder would otherwise create at 512px.

Usage:
    python caption_images.py [directory]

Arguments:
    directory       Path to the training images folder (default: current directory)
    --model NAME    VLM model to use (default: SmolVLM-256M-Instruct-4bit)
    --prompt TEXT   Caption prompt template (default: detailed description)
    --max-tokens N  Max output tokens (default: 60, ~2-3 sentences)
    --max-size N    Max pixel dimension for resizing (default: 224)
    --dry-run       List images and exit without captioning

Example:
    python caption_images.py
    python caption_images.py --max-tokens 100  # longer captions
    python caption_images.py --max-size 336    # higher resolution captions (may OOM on 16 GB)
"""

import argparse
import gc
import time
from pathlib import Path
from PIL import Image

# ─── Configuration ──────────────────────────────────────────────────────────

DEFAULT_MODEL = "mlx-community/SmolVLM-256M-Instruct-4bit"
DEFAULT_PROMPT = (
    "Describe this image in detail. Include the subject matter, "
    "composition, colors, lighting, style, and any text or notable details. "
    "Write 2-4 sentences."
)
DEFAULT_MAX_SIZE = 224      # pixels (long edge) — fits in 16 GB GPU
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS = 60     # enough for 2-4 sentences


IMAGE_EXTS = {".jpeg", ".jpg", ".png", ".webp", ".tiff", ".bmp"}


# ─── Helpers ─────────────────────────────────────────────────────────────────

def find_images(directory: Path) -> list[Path]:
    """Find all image files in `directory`, excluding hidden files."""
    return sorted(
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS and not f.name.startswith(".")
    )


def resize_for_gpu(image_path: Path, max_size: int) -> Image.Image:
    """
    Open an image and resize it for GPU-friendly processing.

    mlx-vlm's Idefics3-style vision encoders internally resize images to 512px,
    which creates ~1000 visual tokens per image. This exhausts Metal GPU memory
    on 16 GB machines when processing many images. Resizing to 224px before
    passing to generate() bypasses that internal resize while still providing
    enough visual detail for good captions.
    """
    img = Image.open(image_path)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    if img.width > max_size or img.height > max_size:
        img.thumbnail((max_size, max_size), Image.LANCZOS)
    return img


def cleanup():
    """Force GPU memory cleanup between captioning calls."""
    gc.collect()
    try:
        import mlx.core as mx
        mx.synchronize()
    except Exception:
        pass


# ─── Captioning ──────────────────────────────────────────────────────────────

def caption_one(image_path: Path, model, processor, config, prompt_text: str,
                max_size: int, max_tokens: int, temperature: float) -> str | None:
    from mlx_vlm import generate

    img = resize_for_gpu(image_path, max_size)
    prompt = apply_chat_template(processor, config, prompt_text, num_images=1)

    result = generate(
        model, processor, prompt, [img],
        max_tokens=max_tokens, temperature=temperature, verbose=False,
    )
    return result.text.strip()


def apply_chat_template(processor, config, prompt_text: str, num_images: int) -> str:
    """Apply the VLM chat template for image captioning."""
    from mlx_vlm.prompt_utils import apply_chat_template
    return apply_chat_template(processor, config, prompt_text, num_images=num_images)


# ─── Core: Run Pipeline ─────────────────────────────────────────────────────

def run(directory: Path, model: str, prompt: str, max_size: int,
        dry_run: bool, max_tokens: int, temperature: float):

    images = find_images(directory)
    if not images:
        print(f"No images found in '{directory}'.")
        return

    # Check how many already have captions
    captioned = sum(1 for f in images if f.with_suffix(".txt").exists())
    to_process = len(images) - captioned
    print(f"Images: {len(images)}")
    print(f"Already captioned: {captioned}")
    print(f"To caption: {to_process}\n")

    if to_process == 0:
        print("All images already captioned. Done!")
        return

    if dry_run:
        for f in images:
            status = "✅" if f.with_suffix(".txt").exists() else "❌"
            size_kb = f.stat().st_size / 1024
            print(f"  {status} {f.name}  ({size_kb:.0f} KB)")
        return

    # Load model ONCE (for speed)
    print(f"Loading {model}...")
    from mlx_vlm import load
    from mlx_vlm.utils import load_config
    model_obj, processor = load(model)
    config = load_config(model)

    print(f"\nCaptioning {to_process} image(s)...\n")

    new_cap = 0
    failed = 0
    start_time = time.time()

    for i, img_path in enumerate(images, 1):
        txt_path = img_path.with_suffix(".txt")
        if txt_path.exists():
            print(f"  [{i:3d}/{len(images)}] ⏭  {img_path.name}")
            continue

        print(f"  [{i:3d}/{len(images)}] 🤖 {img_path.name}... ", end="", flush=True)

        try:
            caption = caption_one(
                img_path, model_obj, processor, config,
                prompt, max_size, max_tokens, temperature,
            )
            if caption:
                txt_path.write_text(caption, encoding="utf-8")
                new_cap += 1
                elapsed = time.time() - start_time
                rate = (i / elapsed) if elapsed > 0 else 0
                eta = (len(images) - i) / rate if rate > 0 else 0
                print(f"✅ {len(caption)} chars  ({eta:.0f}s ETA)")
            else:
                print("❌ Empty")
                failed += 1
        except Exception as e:
            print(f"❌ {e}")
            failed += 1

        # GPU cleanup every 5 images (prevents memory leak)
        if i % 5 == 0:
            cleanup()

    # Final cleanup
    cleanup()

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Done!")
    print(f"  New captions:  {new_cap}")
    print(f"  Skipped:       {captioned}")
    print(f"  Failed:        {failed}")
    print(f"  Total time:    {total_time:.0f}s")
    if to_process > 0:
        print(f"  Per image:     {total_time / max(1, to_process):.1f}s")
    print(f"{'='*60}")


def main():
    p = argparse.ArgumentParser(description="Auto-caption images with mlx-vlm.")
    p.add_argument("directory", nargs="?", default=Path("."))
    p.add_argument("--model", "-m", default=DEFAULT_MODEL)
    p.add_argument("--prompt", "-p", default=None)
    p.add_argument("--max-size", "-s", type=int, default=DEFAULT_MAX_SIZE)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument("--dry-run", "-d", action="store_true")
    args = p.parse_args()

    run(
        directory=Path(args.directory),
        model=args.model,
        prompt=args.prompt or DEFAULT_PROMPT,
        max_size=args.max_size,
        dry_run=args.dry_run,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
