#!/usr/bin/env python3
"""
Rename training images to sequential names (image1.jpeg, image2.jpeg, ...).

Useful before training pipelines to give files predictable names.

Usage:
    python rename_images.py [directory]

Arguments:
    directory   Path to the training images folder (default: current directory)

Example:
    # Rename all images in current directory
    python rename_images.py

    # Rename images in a specific folder
    python rename_images.py /path/to/training/images
"""

import shutil
import sys
from pathlib import Path

IMAGE_EXTS = {".jpeg", ".jpg", ".png", ".webp", ".tiff", ".bmp"}


def rename_images(directory: Path) -> list[Path]:
    """
    Rename all image files in `directory` to image1.ext, image2.ext, ...

    Uses a temp directory to avoid file-collision issues when some
    images are already named imageN.ext.

    Returns:
        List of renamed file paths (sorted).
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

    # --- Phase 1: copy to temp dir (avoids overwrites) ---
    tmp_dir = directory / ".rename_tmp"
    tmp_dir.mkdir(exist_ok=True)

    for idx, old in enumerate(images, start=1):
        new_name = f"image{idx}{old.suffix}"
        (tmp_dir / new_name).write_bytes(old.read_bytes())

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

    print(f"Renamed {len(remaining)} image(s):\n")
    for f in remaining:
        print(f"  {f.name}  ({f.stat().st_size / 1024 / 1024:.1f} MB)")

    return remaining


def main():
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    rename_images(directory)


if __name__ == "__main__":
    main()
