#!/usr/bin/env python3
"""
Rename training images to sequential names and process them for training:
  1. Resize to 512x512 (square)
  2. Desaturate (convert to grayscale)

This produces a clean, consistent dataset where every image is:
  - Exactly 512x512 pixels
  - Grayscale (no color variation between images)
  - Named sequentially (image1.jpeg, image2.jpeg, ...)

Usage:
    python rename_images.py [directory]

Arguments:
    directory   Path to the training images folder (default: current directory)

Example:
    # Process images in current directory
    python rename_images.py

    # Process images in a specific folder
    python rename_images.py /path/to/training/images
"""

import shutil
import sys
from pathlib import Path
from PIL import Image

IMAGE_EXTS = {".jpeg", ".jpg", ".png", ".webp", ".tiff", ".bmp"}
PROCESS_SIZE = 512  # target square resolution


def process_and_rename(image_path: Path, new_name: str, directory: Path) -> Path:
    """
    Open an image, resize to 512x512, desaturate, save, and return the path.
    """
    img = Image.open(image_path)

    # Convert to RGB if needed (handles RGBA, PA, P modes)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    # Step 1: Downscale if larger than 512px (thumbnail never upscales)
    if img.width > PROCESS_SIZE or img.height > PROCESS_SIZE:
        img.thumbnail((PROCESS_SIZE, PROCESS_SIZE), Image.LANCZOS)

    # Step 2: Center-crop to square
    w, h = img.size
    size = min(w, h)
    img = img.crop((
        (w - size) // 2, (h - size) // 2,
        (w + size) // 2, (h + size) // 2,
    ))

    # Step 3: Resize to exact 512x512 (handles both up- and down-scaling)
    img = img.resize((PROCESS_SIZE, PROCESS_SIZE), Image.LANCZOS)

    # Step 4: Desaturate (convert to grayscale)
    img = img.convert("L")

    # Save as JPEG (grayscale JPEG is fine)
    new_path = directory / new_name
    img.save(new_path, "JPEG", quality=95)

    return new_path


def rename_images(directory: Path) -> list[Path]:
    """
    Rename all image files in `directory` to image1.jpeg ... imageN.jpeg,
    resizing each to 512x512 and desaturating.

    Uses a temp directory to avoid file-collision issues when some
    images are already named imageN.jpeg.

    Returns:
        List of processed file paths (sorted).
    """
    if not directory.is_dir():
        print(f"Error: '{directory}' is not a directory.")
        sys.exit(1)

    # Collect all non-hidden image files
    images = sorted(
        f for f in directory.iterdir()
        if f.is_file()
        and f.suffix.lower() in IMAGE_EXTS
        and not f.name.startswith(".")
    )

    if not images:
        print(f"No images found in '{directory}'.")
        return []

    print(f"Found {len(images)} image(s) in '{directory}'\n")
    print(f"Processing: resize {PROCESS_SIZE}x{PROCESS_SIZE}, desaturate\n")

    # --- Phase 1: process to temp dir (avoids overwrites) ---
    tmp_dir = directory / ".rename_tmp"
    tmp_dir.mkdir(exist_ok=True)

    for idx, old in enumerate(images, start=1):
        new_name = f"image{idx}.jpeg"  # always output .jpeg (desat converts)
        print(f"  {old.name} → {new_name}  ", end="", flush=True)

        try:
            new_path = process_and_rename(old, new_name, tmp_dir)
            orig_size_kb = old.stat().st_size / 1024
            proc_size_kb = new_path.stat().st_size / 1024
            print(f"✅ {orig_size_kb:.0f}KB → {proc_size_kb:.0f}KB")
        except Exception as e:
            print(f"❌ {e}")
            # Still keep a placeholder so indexing stays consistent
            (tmp_dir / f"image{idx}.jpeg").touch()

    # --- Phase 2: remove originals ---
    for old in images:
        old.unlink()

    # --- Phase 3: move from temp to root ---
    for tmp_file in sorted(tmp_dir.iterdir()):
        shutil.move(str(tmp_file), str(directory / tmp_file.name))

    tmp_dir.rmdir()

    # --- Verify ---
    remaining = sorted(
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS
    )

    print(f"\nProcessed {len(remaining)} image(s):\n")
    for f in remaining:
        with Image.open(f) as im:
            print(f"  {f.name}  {im.size}  ({f.stat().st_size / 1024 / 1024:.1f} MB)")

    return remaining


def main():
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    rename_images(directory)


if __name__ == "__main__":
    main()
