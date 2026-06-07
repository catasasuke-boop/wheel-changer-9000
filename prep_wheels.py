"""
prep_wheels.py — Process raw wheel images into clean transparent PNGs for the catalog.

Usage:
    python prep_wheels.py <input_dir> [output_dir]

Behavior:
    - Reads JPG/PNG/WEBP from input_dir
    - If image already has meaningful transparency, skips bg removal (just crops)
    - Otherwise runs rembg (isnet-general-use model) to remove background
    - Auto-crops to the wheel's bounding box with small padding
    - Saves as transparent PNG to output_dir (default: wheels/catalog/)
"""

import os
import sys
from pathlib import Path
from PIL import Image
import numpy as np


def has_real_transparency(img, threshold_ratio=0.05):
    """Return True if image has an alpha channel with >threshold_ratio transparent pixels."""
    if img.mode != "RGBA":
        return False
    alpha = np.array(img.getchannel("A"))
    transparent_pixels = (alpha < 200).sum()
    total = alpha.size
    return transparent_pixels / total > threshold_ratio


def auto_crop_to_content(rgba_img, alpha_threshold=10, padding=12):
    """Crop the image to the bounding box of non-transparent pixels."""
    arr = np.array(rgba_img)
    if arr.shape[2] != 4:
        return rgba_img

    alpha = arr[:, :, 3]
    rows = np.any(alpha > alpha_threshold, axis=1)
    cols = np.any(alpha > alpha_threshold, axis=0)

    if not rows.any() or not cols.any():
        print("    [warn] No opaque content found, returning original")
        return rgba_img

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    rmin = max(0, rmin - padding)
    rmax = min(arr.shape[0] - 1, rmax + padding)
    cmin = max(0, cmin - padding)
    cmax = min(arr.shape[1] - 1, cmax + padding)

    return rgba_img.crop((cmin, rmin, cmax + 1, rmax + 1))


def make_square(rgba_img):
    """Pad the image with transparent pixels to make it square (helps with consistent scaling)."""
    w, h = rgba_img.size
    if w == h:
        return rgba_img
    side = max(w, h)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(rgba_img, ((side - w) // 2, (side - h) // 2), rgba_img)
    return canvas


def prep_wheel(input_path, output_dir, rembg_session):
    """Process a single wheel image."""
    print(f"  Loading {input_path.name}...")
    img = Image.open(input_path)

    # Decide whether we need to run rembg
    if has_real_transparency(img):
        print("    Already has transparent background — skipping rembg")
        rgba = img.convert("RGBA")
    else:
        print("    Running background removal...")
        from rembg import remove
        rgba = remove(img.convert("RGBA"), session=rembg_session)

    cropped = auto_crop_to_content(rgba)
    squared = make_square(cropped)

    output_path = output_dir / (input_path.stem + ".png")
    squared.save(output_path, "PNG", optimize=True)
    print(f"    -> {output_path.name} ({squared.size[0]}x{squared.size[1]})")
    return output_path


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    input_dir = Path(sys.argv[1])
    output_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "wheels/catalog")

    if not input_dir.is_dir():
        print(f"Error: input folder not found: {input_dir}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")

    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    files = sorted(f for f in input_dir.iterdir() if f.suffix.lower() in extensions)

    if not files:
        print("No images found.")
        sys.exit(0)

    print(f"\nFound {len(files)} image(s) to process")
    print("Initializing rembg session (first run downloads ~180MB model)...")

    # Lazy import — only load if we need it
    from rembg import new_session
    # 'isnet-general-use' is more accurate than the default u2net for products
    rembg_session = new_session("isnet-general-use")

    success = 0
    for i, f in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] {f.name}")
        try:
            prep_wheel(f, output_dir, rembg_session)
            success += 1
        except Exception as e:
            print(f"    [error] {e}")

    print(f"\nDone — {success}/{len(files)} wheels processed")
    print(f"Cleaned PNGs are in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
