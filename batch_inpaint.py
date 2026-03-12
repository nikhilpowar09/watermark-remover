"""
batch_inpaint.py
================
Batch watermark removal — processes every image in a folder.

Usage:
    # Process all images in samples/, write results to output/
    python batch_inpaint.py --input-dir samples

    # Custom output folder
    python batch_inpaint.py --input-dir samples --output-dir output/batch

    # Apply a single shared mask to every image
    python batch_inpaint.py --input-dir samples --mask samples/watermark_mask.png

    # Tune parameters
    python batch_inpaint.py --input-dir samples --radius 40 --dilate 15

    # Resume (skip already-processed images)
    python batch_inpaint.py --input-dir samples --skip-existing
"""

import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

# ── Import from inpaint.py in the same folder ─────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inpaint import WatermarkRemover


# ══════════════════════════════════════════════════════════════════════════════
#  Supported extensions
# ══════════════════════════════════════════════════════════════════════════════

SUPPORTED_EXTS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tiff", ".tif", ".webp",
}


# ══════════════════════════════════════════════════════════════════════════════
#  Batch runner
# ══════════════════════════════════════════════════════════════════════════════

def collect_images(folder: str) -> list[str]:
    """Return sorted list of all supported image paths in `folder`."""
    paths = []
    for ext in SUPPORTED_EXTS:
        paths.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        paths.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    return sorted(set(paths))


def run_batch(args) -> None:
    images = collect_images(args.input_dir)

    if not images:
        print(f"\n  No supported images found in: {args.input_dir}")
        print(f"  Supported: {', '.join(sorted(SUPPORTED_EXTS))}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"  Batch Watermark Removal")
    print("=" * 60)
    print(f"  Input  : {args.input_dir}")
    print(f"  Output : {args.output_dir}")
    print(f"  Images : {len(images)}")
    if args.mask:
        print(f"  Mask   : {args.mask}  (shared)")
    print(f"  Radius : {args.radius} px")
    print(f"  Dilate : {args.dilate} px")
    print("=" * 60 + "\n")

    remover = WatermarkRemover(output_dir=args.output_dir)
    remover.detector.dil_px  = args.dilate
    remover.engine.r_large   = args.radius
    remover.engine.r_small   = max(8, args.radius // 2)

    ok = fail = skipped = 0
    t_start = time.time()

    for idx, img_path in enumerate(images, 1):
        name = os.path.basename(img_path)
        stem = os.path.splitext(name)[0]
        out  = os.path.join(args.output_dir, f"{stem}_clean.png")

        print(f"[{idx}/{len(images)}] {name}")

        # Skip already processed
        if args.skip_existing and os.path.exists(out):
            print(f"  → already exists, skipping.\n")
            skipped += 1
            continue

        t0 = time.time()
        try:
            remover.remove(
                image_path      = img_path,
                mask_path       = args.mask,
                output_path     = out,
                save_mask       = args.save_masks,
                save_comparison = not args.no_compare,
            )
            elapsed = time.time() - t0
            print(f"  → {out}  ({elapsed:.1f}s)\n")
            ok += 1

        except Exception as exc:
            print(f"  ✗ ERROR: {exc}\n")
            fail += 1

    total = time.time() - t_start
    avg   = total / max(1, ok + fail)

    print("=" * 60)
    print(f"  Batch complete")
    print(f"  ✓ Success  : {ok}")
    print(f"  ✗ Failed   : {fail}")
    if skipped:
        print(f"  ⟳ Skipped  : {skipped}")
    print(f"  Time       : {total:.1f}s total  ({avg:.1f}s / image)")
    print(f"  Output dir : {args.output_dir}")
    print("=" * 60 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="batch_inpaint.py",
        description="Batch watermark removal — processes a whole folder.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
examples:
  python batch_inpaint.py --input-dir samples
  python batch_inpaint.py --input-dir samples --output-dir output/batch
  python batch_inpaint.py --input-dir samples --mask samples/wm_mask.png
  python batch_inpaint.py --input-dir samples --radius 40 --dilate 15
  python batch_inpaint.py --input-dir samples --skip-existing
""",
    )
    p.add_argument("--input-dir",   required=True,
                   help="Folder containing input images.")
    p.add_argument("--output-dir",  default="output",
                   help="Folder for cleaned images (default: output/).")
    p.add_argument("--mask",        default=None,
                   help="Shared binary mask PNG applied to every image.\n"
                        "Auto-detected per image if omitted.")
    p.add_argument("--radius",      type=int, default=35,
                   help="Inpainting radius in pixels (default: 35).")
    p.add_argument("--dilate",      type=int, default=13,
                   help="Mask dilation in pixels (default: 13).")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip images whose output already exists.")
    p.add_argument("--save-masks",  action="store_true",
                   help="Save auto-detected mask for each image.")
    p.add_argument("--no-compare",  action="store_true",
                   help="Don't save comparison PNGs.")
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()
    run_batch(args)