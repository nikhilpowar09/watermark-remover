"""
mask_creator.py
===============
Interactive mask painter — draw precisely over the watermark to create
a binary mask PNG for use with inpaint.py.

Usage:
    python mask_creator.py --image samples/photo.jpg
    python mask_creator.py --image samples/photo.jpg --output samples/photo_mask.png

Controls
--------
  Left-drag    Paint mask (white)
  Right-drag   Erase mask
  Scroll up    Increase brush size
  Scroll down  Decrease brush size
  S            Save mask and exit
  Z            Undo last stroke
  R            Reset all
  Q / Esc      Quit without saving
"""

import argparse
import os
import sys

import cv2
import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
#  Mask Creator
# ══════════════════════════════════════════════════════════════════════════════

class MaskCreator:

    WIN_TITLE = (
        "Mask Creator  |  "
        "Left=Paint  Right=Erase  Scroll=Brush  "
        "S=Save  Z=Undo  R=Reset  Q=Quit"
    )
    MAX_DISPLAY_W = 1280
    MAX_DISPLAY_H = 900

    def __init__(self, image_path: str, output_path: str):
        self.image_path  = image_path
        self.output_path = output_path

        self.img = cv2.imread(image_path)
        if self.img is None:
            raise FileNotFoundError(f"Cannot open image: {image_path}")

        self.h, self.w = self.img.shape[:2]
        self.mask       = np.zeros((self.h, self.w), dtype=np.uint8)
        self.undo_stack = []          # list of mask snapshots
        self.drawing    = False
        self.erasing    = False
        self.saved      = False

        # Brush size: sensible default relative to image size
        self.brush_size = max(6, min(self.w, self.h) // 55)

        # Display scale (fit large images into the screen)
        scale_w = self.MAX_DISPLAY_W / self.w
        scale_h = self.MAX_DISPLAY_H / self.h
        self.display_scale = min(1.0, scale_w, scale_h)

    # ──────────────────────────────────────────────────────────────────
    def run(self) -> bool:
        """Open the paint window. Returns True if mask was saved."""
        dw = max(1, int(self.w * self.display_scale))
        dh = max(1, int(self.h * self.display_scale))

        cv2.namedWindow(self.WIN_TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WIN_TITLE, dw, dh)
        cv2.setMouseCallback(self.WIN_TITLE, self._on_mouse)

        self._print_controls()

        while True:
            frame = self._render_display()
            cv2.imshow(self.WIN_TITLE, frame)
            key = cv2.waitKey(20) & 0xFF

            if   key in (ord('s'), ord('S')):   self._save();  break
            elif key in (ord('z'), ord('Z')):   self._undo()
            elif key in (ord('r'), ord('R')):   self._reset()
            elif key in (ord('q'), ord('Q'), 27):              break  # Esc

        cv2.destroyAllWindows()
        return self.saved

    # ──────────────────────────────────────────────────────────────────
    #  Rendering
    # ──────────────────────────────────────────────────────────────────

    def _render_display(self) -> np.ndarray:
        """Build the display frame: image + red mask overlay + HUD."""
        # Red semi-transparent overlay where mask is set
        display = self.img.copy()
        if np.any(self.mask):
            red   = np.zeros_like(display)
            red[:, :, 2] = 200
            m3    = np.stack([self.mask] * 3, axis=2)
            blend = cv2.addWeighted(display, 0.4, red, 0.6, 0)
            display = np.where(m3 > 0, blend, display)

        # Brush size circle indicator (top-left)
        cx = cy = self.brush_size + 12
        cv2.circle(display, (cx, cy), self.brush_size, (0, 200, 0), 1, cv2.LINE_AA)
        cv2.circle(display, (cx, cy), 2,                (0, 200, 0), -1)

        # Status bar at bottom
        px    = int(np.count_nonzero(self.mask))
        pct   = 100.0 * px / (self.h * self.w)
        info  = (f"Brush: {self.brush_size} px  |  "
                 f"Mask: {px:,} px ({pct:.1f}%)  |  "
                 f"Undo stack: {len(self.undo_stack)}  |  "
                 "S=Save  Z=Undo  R=Reset  Q=Quit")
        cv2.putText(display, info,
                    (8, self.h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                    (230, 230, 230), 1, cv2.LINE_AA)

        # Downscale for display if needed
        if self.display_scale < 1.0:
            dw = int(self.w * self.display_scale)
            dh = int(self.h * self.display_scale)
            display = cv2.resize(display, (dw, dh), interpolation=cv2.INTER_AREA)

        return display

    # ──────────────────────────────────────────────────────────────────
    #  Mouse callback
    # ──────────────────────────────────────────────────────────────────

    def _on_mouse(self, event, mx, my, flags, _):
        # Map display coords → image coords
        x = int(mx / self.display_scale)
        y = int(my / self.display_scale)
        x = max(0, min(self.w - 1, x))
        y = max(0, min(self.h - 1, y))

        if event == cv2.EVENT_LBUTTONDOWN:
            self._push_undo()
            self.drawing = True
            self._draw(x, y, paint=True)

        elif event == cv2.EVENT_RBUTTONDOWN:
            self._push_undo()
            self.erasing = True
            self._draw(x, y, paint=False)

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self._draw(x, y, paint=True)
            elif self.erasing:
                self._draw(x, y, paint=False)

        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self.drawing = self.erasing = False

        elif event == cv2.EVENT_MOUSEWHEEL:
            if flags > 0:
                self.brush_size = min(200, self.brush_size + 3)
            else:
                self.brush_size = max(2,   self.brush_size - 3)

    # ──────────────────────────────────────────────────────────────────
    #  Paint / erase
    # ──────────────────────────────────────────────────────────────────

    def _draw(self, x: int, y: int, paint: bool):
        color = 255 if paint else 0
        cv2.circle(self.mask, (x, y), self.brush_size, color, -1)

    # ──────────────────────────────────────────────────────────────────
    #  Undo / reset / save
    # ──────────────────────────────────────────────────────────────────

    def _push_undo(self):
        """Save current mask state (limit stack to 50 entries)."""
        self.undo_stack.append(self.mask.copy())
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)

    def _undo(self):
        if self.undo_stack:
            self.mask = self.undo_stack.pop()
            px = int(np.count_nonzero(self.mask))
            print(f"  Undo  → {px:,} px remaining")
        else:
            print("  Nothing to undo.")

    def _reset(self):
        self._push_undo()
        self.mask = np.zeros((self.h, self.w), dtype=np.uint8)
        print("  Mask reset.")

    def _save(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.output_path)), exist_ok=True)
        cv2.imwrite(self.output_path, self.mask)
        self.saved = True
        px  = int(np.count_nonzero(self.mask))
        pct = 100.0 * px / (self.h * self.w)
        print(f"\n  Mask saved → {self.output_path}")
        print(f"  Coverage  : {px:,} px ({pct:.2f}%)")

    # ──────────────────────────────────────────────────────────────────
    @staticmethod
    def _print_controls():
        print("\n  ┌─ Mask Creator Controls ──────────────────────────┐")
        print("  │  Left-drag    Paint mask (white)                  │")
        print("  │  Right-drag   Erase mask                          │")
        print("  │  Scroll       Increase / decrease brush size      │")
        print("  │  S            Save mask and exit                  │")
        print("  │  Z            Undo last stroke                    │")
        print("  │  R            Reset all                           │")
        print("  │  Q / Esc      Quit without saving                 │")
        print("  └───────────────────────────────────────────────────┘\n")


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mask_creator.py",
        description="Interactive watermark mask painter.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
examples:
  python mask_creator.py --image samples/photo.jpg
  python mask_creator.py --image samples/photo.jpg --output samples/photo_mask.png

next step after saving:
  python inpaint.py --image samples/photo.jpg --mask samples/photo_mask.png
""",
    )
    p.add_argument("--image",  required=True,
                   help="Input image to paint over.")
    p.add_argument("--output", default=None,
                   help="Output mask PNG path.\n"
                        "Default: samples/<stem>_mask.png  (same folder as image).")
    return p


def main():
    args = _build_parser().parse_args()

    if args.output is None:
        stem        = os.path.splitext(args.image)[0]
        args.output = stem + "_mask.png"

    print(f"\n  Image  : {args.image}")
    print(f"  Output : {args.output}")

    creator = MaskCreator(args.image, args.output)
    saved   = creator.run()

    if saved:
        print(f"\n  Next step:")
        print(f"    python inpaint.py --image {args.image} --mask {args.output}\n")
    else:
        print("\n  Exited without saving.\n")


if __name__ == "__main__":
    main()