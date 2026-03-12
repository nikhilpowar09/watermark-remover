"""
inpaint.py
==========
Watermark removal engine — no rectangular artifacts.

Pipeline:
  1. Auto-detect watermark (corner-based, badge-aware scoring)
  2. Pre-fill masked pixels with direction-aware background samples
  3. Multi-pass adaptive inpainting  (Telea large + NS large + Telea small)
  4. Distance-weighted soft-alpha composite  (zero hard rectangle edges)
  5. Speck-cleanup pass  (heals any surviving watermark fragments)

Usage (CLI):
    # Auto-detect watermark (both forms work identically)
    python inpaint.py --image samples/photo.jpg
    python inpaint.py --image samples/photo.jpg --auto-detect

    # Use a hand-drawn mask (most accurate)
    python inpaint.py --image samples/photo.jpg --mask samples/photo_mask.png

    # Custom output path
    python inpaint.py --image samples/photo.jpg --output output/clean.png

    # Tune parameters
    python inpaint.py --image samples/photo.jpg --radius 40 --dilate 15

Usage (Python API):
    from inpaint import WatermarkRemover
    remover = WatermarkRemover()
    result  = remover.remove("samples/photo.jpg")
"""

import argparse
import os
import sys

import cv2
import numpy as np


# ── Pure-OpenCV distance transform (no scipy needed) ──────────────────────────
def _distance_transform(mask: np.ndarray) -> np.ndarray:
    """
    Returns float32 array: each pixel = Euclidean distance to nearest 0 pixel.
    Drop-in replacement for scipy.ndimage.distance_transform_edt.
    """
    binary = (mask > 0).astype(np.uint8)
    dist   = cv2.distanceTransform(binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return dist.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
#  1.  MASK DETECTION
# ══════════════════════════════════════════════════════════════════════════════

class MaskDetector:
    """
    Searches all four image corners for a watermark badge (logo + text).

    KEY FIX (vs previous version)
    ------------------------------
    Old: scored corners by total masked-pixel count
         → sky/cloud pixels in top-right won over the real watermark

    New: scores corners by counting icon pixels that are ADJACENT to
         white-text blobs (wide aspect ratio, not scattered sky pixels)
         → sky = lots of white but ZERO nearby dark/vivid icon  → score 0
         → real badge = white text RIGHT NEXT TO vivid icon     → high score
    """

    def __init__(
        self,
        corner_h: float = 0.22,
        corner_w: float = 0.62,
        white_val: int  = 185,
        white_sat: int  = 50,
        icon_dark: int  = 55,
        icon_sat:  int  = 85,
        min_text_area:   int   = 200,
        min_text_aspect: float = 1.2,
        max_text_frac:   float = 0.25,
        proximity_px:    int   = 60,
        min_score:       int   = 100,
        max_mask_pct:    float = 35.0,
        text_close_w:    int   = 22,
        text_close_h:    int   = 14,
        icon_close_r:    int   = 22,
        dilation_px:     int   = 13,
    ):
        self.corner_h        = corner_h
        self.corner_w        = corner_w
        self.white_val       = white_val
        self.white_sat       = white_sat
        self.icon_dark       = icon_dark
        self.icon_sat        = icon_sat
        self.min_text_area   = min_text_area
        self.min_text_aspect = min_text_aspect
        self.max_text_frac   = max_text_frac
        self.proximity_px    = proximity_px
        self.min_score       = min_score
        self.max_mask_pct    = max_mask_pct
        self.text_close_w    = text_close_w
        self.text_close_h    = text_close_h
        self.icon_close_r    = icon_close_r
        self.dilation_px     = dilation_px

    # ──────────────────────────────────────────────────────────────────
    def detect(self, img: np.ndarray) -> np.ndarray:
        """Returns uint8 binary mask (255=watermark, 0=background)."""
        h, w = img.shape[:2]
        ch   = int(h * self.corner_h)
        cw   = int(w * self.corner_w)

        corners = [
            (0,    ch,   0,    cw,   "top-left"),
            (0,    ch,   w-cw, w,    "top-right"),
            (h-ch, h,    0,    cw,   "bottom-left"),
            (h-ch, h,    w-cw, w,    "bottom-right"),
        ]

        best_mask  = None
        best_score = 0

        for (y1, y2, x1, x2, name) in corners:
            score, mask = self._score_corner(img, y1, y2, x1, x2, h, w)
            pct = (100.0 * np.count_nonzero(mask) / (h * w)
                   if mask is not None else 0.0)
            print(f"  [{name}] badge-score={score:,}  mask={pct:.1f}%")
            if (score > best_score
                    and score >= self.min_score
                    and mask is not None
                    and pct < self.max_mask_pct):
                best_score = score
                best_mask  = mask

        if best_mask is not None:
            px  = int(np.count_nonzero(best_mask))
            pct = 100.0 * px / (h * w)
            print(f"  Selected mask: {px:,} px ({pct:.2f}%)")
            return best_mask

        print("  No corner watermark found — trying global detection.")
        return self._global_detect(img)

    # ──────────────────────────────────────────────────────────────────
    def _score_corner(self, img, y1, y2, x1, x2, full_h, full_w):
        """
        Returns (score, full_image_mask).
        Score = number of icon pixels within proximity_px of a text blob.
        """
        crop   = img[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        gray   = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        hsv    = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        val    = hsv[:, :, 2]
        sat    = hsv[:, :, 1]

        # ── A: white text blobs ────────────────────────────────────
        white_raw = ((val > self.white_val) & (sat < self.white_sat)).astype(np.uint8) * 255
        white_cl  = cv2.morphologyEx(
            white_raw, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT,
                                      (self.text_close_w, self.text_close_h))
        )
        n, labels, stats, _ = cv2.connectedComponentsWithStats(white_cl)
        text_mask = np.zeros_like(white_cl)
        for i in range(1, n):
            a  = stats[i, cv2.CC_STAT_AREA]
            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = max(1, stats[i, cv2.CC_STAT_HEIGHT])
            ar = bw / bh
            if (a >= self.min_text_area
                    and ar >= self.min_text_aspect
                    and a < self.max_text_frac * ch * cw):
                text_mask[labels == i] = 255

        if np.count_nonzero(text_mask) < 100:
            return 0, None

        # ── B: icon pixels (dark or vivid) ────────────────────────
        icon_px = cv2.bitwise_or(
            (gray < self.icon_dark).astype(np.uint8) * 255,
            (sat  > self.icon_sat).astype(np.uint8)  * 255,
        )

        # ── C: score = icon pixels near text ──────────────────────
        text_dilated = cv2.dilate(
            text_mask,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (self.proximity_px * 2 + 1, self.proximity_px * 2 + 1)
            )
        )
        score = int(np.count_nonzero(cv2.bitwise_and(text_dilated, icon_px)))

        if score < self.min_score:
            return score, None

        # ── D: build the actual mask ───────────────────────────────
        icon_w    = max(1, cw // 4)
        icon_zone = np.zeros((ch, cw), dtype=np.uint8)
        g_i = gray[:, :icon_w]; s_i = sat[:, :icon_w]; v_i = val[:, :icon_w]
        icon_raw = (
            (g_i < self.icon_dark) | (s_i > self.icon_sat) |
            ((v_i > 215) & (s_i < 40))
        ).astype(np.uint8) * 255
        icon_raw = cv2.morphologyEx(
            icon_raw, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (self.icon_close_r, self.icon_close_r))
        )
        ni, li, si, _ = cv2.connectedComponentsWithStats(icon_raw)
        if ni > 1:
            bi = max(range(1, ni), key=lambda i: si[i, cv2.CC_STAT_AREA])
            icon_zone[:, :icon_w][li == bi] = 255

        combined = cv2.dilate(
            cv2.bitwise_or(text_mask, icon_zone),
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (self.dilation_px * 2 + 1, self.dilation_px * 2 + 1)
            )
        )
        combined[:max(1, ch // 12), :] = 0

        full = np.zeros((full_h, full_w), dtype=np.uint8)
        full[y1:y2, x1:x2] = combined
        return score, full

    # ──────────────────────────────────────────────────────────────────
    def _global_detect(self, img: np.ndarray) -> np.ndarray:
        h, w  = img.shape[:2]
        hsv   = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        bright = (hsv[:, :, 2] > 215).astype(np.uint8) * 255
        edges  = cv2.Canny(gray, 30, 100)
        ed     = cv2.GaussianBlur(edges.astype(np.float32), (25, 25), 0)
        ed     = cv2.normalize(ed, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, tm  = cv2.threshold(ed, 60, 255, cv2.THRESH_BINARY)
        combined = cv2.morphologyEx(
            cv2.bitwise_or(bright, tm), cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        min_area = max(50, int(0.0005 * h * w))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(combined)
        clean = np.zeros_like(combined)
        for lbl in range(1, n):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
                clean[labels == lbl] = 255
        return clean


# ══════════════════════════════════════════════════════════════════════════════
#  2.  BACKGROUND PRE-FILLER
# ══════════════════════════════════════════════════════════════════════════════

class BackgroundPrefiller:
    """
    Seeds each masked pixel with a direction-aware background colour estimate
    before inpainting runs, preventing grey/washed-out rectangular artifacts.

    Per masked pixel:
      65% weight → same column, 20-150 px above (clean background, same x)
      35% weight → same row, clean zone beside the mask
    """

    def __init__(
        self,
        above_weight:  float = 0.65,
        side_weight:   float = 0.35,
        above_min_gap: int   = 20,
        above_max_gap: int   = 150,
        side_offset:   int   = 20,
        side_sample_w: int   = 120,
    ):
        self.above_w   = above_weight
        self.side_w    = side_weight
        self.above_min = above_min_gap
        self.above_max = above_max_gap
        self.side_off  = side_offset
        self.side_sw   = side_sample_w

    def prefill(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        h, w    = img.shape[:2]
        working = img.copy().astype(np.float32)
        ys, xs  = np.where(mask > 0)
        if len(ys) == 0:
            return img.copy()

        mask_x2 = int(xs.max())
        sx1 = min(w - 1, mask_x2 + self.side_off)
        sx2 = min(w,     mask_x2 + self.side_off + self.side_sw)

        print(f"  Pre-filling {len(ys):,} masked pixels …")
        for y, x in zip(ys.tolist(), xs.tolist()):
            col_above = img[max(0, y-self.above_max):max(0, y-self.above_min), x].astype(np.float32)
            col_side  = img[y, sx1:sx2].astype(np.float32)
            has_a = len(col_above) > 0
            has_s = len(col_side)  > 0
            if has_a and has_s:
                guess = col_above.mean(axis=0)*self.above_w + col_side.mean(axis=0)*self.side_w
            elif has_a:
                guess = col_above.mean(axis=0)
            elif has_s:
                guess = col_side.mean(axis=0)
            else:
                guess = img[y, x].astype(np.float32)
            working[y, x] = guess

        return working.clip(0, 255).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════════════════
#  3.  INPAINTING ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class InpaintingEngine:
    """
    Three inpainting passes with per-pixel adaptive selection.
    Pass 1: Telea large radius  (smooth gradients)
    Pass 2: NS    large radius  (textured areas)
    Pass 3: Telea small radius  (fine edges)
    Selection: lowest deviation from blurred-context reference.
    """

    def __init__(self, radius_large: int = 35, radius_small: int = 18):
        self.r_large = radius_large
        self.r_small = radius_small

    def inpaint(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        print(f"  Pass 1: Telea  r={self.r_large} …")
        t_lg = cv2.inpaint(img, mask, self.r_large, cv2.INPAINT_TELEA)
        print(f"  Pass 2: NS     r={self.r_large} …")
        ns   = cv2.inpaint(img, mask, self.r_large, cv2.INPAINT_NS)
        print(f"  Pass 3: Telea  r={self.r_small} …")
        t_sm = cv2.inpaint(img, mask, self.r_small, cv2.INPAINT_TELEA)

        ref  = cv2.GaussianBlur(img, (25, 25), 0).astype(np.float32)
        e0   = np.abs(t_lg.astype(np.float32) - ref).mean(axis=2)
        e1   = np.abs(ns.astype(np.float32)   - ref).mean(axis=2)
        e2   = np.abs(t_sm.astype(np.float32) - ref).mean(axis=2)

        best = np.argmin(np.stack([e0, e1, e2], axis=2), axis=2)
        result = np.where(
            np.stack([best==0]*3, axis=2), t_lg.astype(np.float32),
            np.where(
                np.stack([best==1]*3, axis=2), ns.astype(np.float32),
                t_sm.astype(np.float32)
            )
        )
        return np.clip(result, 0, 255).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════════════════
#  4.  POST-PROCESSOR
# ══════════════════════════════════════════════════════════════════════════════

class PostProcessor:
    """
    Distance-weighted soft-alpha composite — eliminates rectangular halos.
    alpha=1.0 deep inside mask, alpha=0.0 at the mask boundary.
    """

    def __init__(
        self,
        alpha_ramp_px:  float = 6.0,
        alpha_sigma:    float = 1.5,
        denoise_h:      int   = 3,
        denoise_patch:  int   = 7,
        denoise_search: int   = 15,
        denoise_pad:    int   = 25,
    ):
        self.ramp_px   = alpha_ramp_px
        self.sigma     = alpha_sigma
        self.dn_h      = denoise_h
        self.dn_patch  = denoise_patch
        self.dn_search = denoise_search
        self.dn_pad    = denoise_pad

    def composite(self, original, inpainted, mask):
        h, w    = original.shape[:2]
        dist_in = _distance_transform(mask)
        alpha   = np.clip(dist_in / self.ramp_px, 0.0, 1.0)
        alpha   = cv2.GaussianBlur(alpha, (0, 0), sigmaX=self.sigma)
        a3      = np.stack([alpha] * 3, axis=2)
        result  = (original.astype(np.float32)*(1-a3) +
                   inpainted.astype(np.float32)*a3).clip(0,255).astype(np.uint8)

        ys, xs = np.where(mask > 0)
        if len(ys) > 0:
            pad = self.dn_pad
            y1 = max(0, int(ys.min())-pad); y2 = min(h, int(ys.max())+pad)
            x1 = max(0, int(xs.min())-pad); x2 = min(w, int(xs.max())+pad)
            patch = result[y1:y2, x1:x2]
            if patch.shape[0] > 10 and patch.shape[1] > 10:
                dn = cv2.fastNlMeansDenoisingColored(
                    patch, None, h=self.dn_h, hColor=self.dn_h,
                    templateWindowSize=self.dn_patch,
                    searchWindowSize=self.dn_search)
                result[y1:y2, x1:x2] = dn
        return result


# ══════════════════════════════════════════════════════════════════════════════
#  5.  SPECK CLEANER
# ══════════════════════════════════════════════════════════════════════════════

class SpeckCleaner:
    """Finds and heals any surviving watermark pixels after compositing."""

    def __init__(
        self,
        white_val_thresh: int = 190,
        white_sat_thresh: int = 45,
        vivid_sat_thresh: int = 90,
        dark_thresh:      int = 50,
        heal_radius:      int = 15,
        dilation_px:      int = 9,
    ):
        self.white_val   = white_val_thresh
        self.white_sat   = white_sat_thresh
        self.vivid_sat   = vivid_sat_thresh
        self.dark_thresh = dark_thresh
        self.heal_r      = heal_radius
        self.dil_px      = dilation_px

    def clean(self, result, orig_mask):
        h, w   = result.shape[:2]
        ys, xs = np.where(orig_mask > 0)
        if len(ys) == 0:
            return result

        y1 = int(ys.min()); y2 = h
        x1 = int(xs.min()); x2 = min(w, int(xs.max()) + 30)

        zone = result[y1:y2, x1:x2]
        hsv  = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY)
        val  = hsv[:,:,2]; sat = hsv[:,:,1]

        specks = ((val > self.white_val) & (sat < self.white_sat)).astype(np.uint8)*255
        izw    = max(1, zone.shape[1]//4)
        icon_sp= ((gray[:,:izw] < self.dark_thresh)|(sat[:,:izw] > self.vivid_sat)).astype(np.uint8)*255
        specks[:,:izw] = cv2.bitwise_or(specks[:,:izw], icon_sp)
        specks[:5,:]   = 0

        n_sp = int(np.count_nonzero(specks))
        if n_sp == 0:
            print("  No leftover watermark pixels — result is clean.")
            return result

        print(f"  Healing {n_sp:,} leftover pixels …")
        heal_mask = np.zeros((h, w), dtype=np.uint8)
        heal_mask[y1:y2, x1:x2] = cv2.dilate(
            specks,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (self.dil_px*2+1, self.dil_px*2+1))
        )
        result = cv2.inpaint(result, heal_mask, self.heal_r, cv2.INPAINT_TELEA)
        print("  Cleanup done.")
        return result


# ══════════════════════════════════════════════════════════════════════════════
#  6.  TOP-LEVEL API
# ══════════════════════════════════════════════════════════════════════════════

class WatermarkRemover:
    """
    Orchestrates all five pipeline stages.

    from inpaint import WatermarkRemover
    remover = WatermarkRemover()
    result  = remover.remove("samples/photo.jpg")
    """

    def __init__(self, output_dir: str = "output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.detector  = MaskDetector()
        self.prefiller = BackgroundPrefiller()
        self.engine    = InpaintingEngine()
        self.postproc  = PostProcessor()
        self.cleaner   = SpeckCleaner()

    def remove(
        self,
        image_path:      str,
        mask_path:       str  = None,
        output_path:     str  = None,
        save_mask:       bool = True,
        save_comparison: bool = True,
    ) -> np.ndarray:
        SEP = "=" * 60
        print(f"\n{SEP}\n  Watermark Remover\n{SEP}")

        print("\n[1/6] Loading image …")
        img = self._load_image(image_path)
        h, w = img.shape[:2]
        print(f"  {w}×{h}  ←  {image_path}")

        print("\n[2/6] Building watermark mask …")
        if mask_path:
            mask = self._load_mask(mask_path, h, w)
            print(f"  Loaded mask: {mask_path}")
        else:
            mask = self.detector.detect(img)
            if save_mask:
                stem      = os.path.splitext(os.path.basename(image_path))[0]
                mask_save = os.path.join(self.output_dir, f"{stem}_auto_mask.png")
                cv2.imwrite(mask_save, mask)
                print(f"  Auto-mask saved: {mask_save}")

        pct = 100.0 * np.count_nonzero(mask) / (h * w)
        print(f"  Coverage: {np.count_nonzero(mask):,} px ({pct:.2f}%)")
        if pct > 35:
            print("  ⚠  Mask >35% — consider drawing a manual mask "
                  "(python mask_creator.py --image ...).")

        print("\n[3/6] Pre-filling masked region …")
        prefilled = self.prefiller.prefill(img, mask)

        print("\n[4/6] Multi-pass adaptive inpainting …")
        inpainted = self.engine.inpaint(prefilled, mask)

        print("\n[5/6] Soft-alpha compositing …")
        result = self.postproc.composite(img, inpainted, mask)

        print("\n[6/6] Speck cleanup …")
        result = self.cleaner.clean(result, mask)

        if output_path is None:
            stem        = os.path.splitext(os.path.basename(image_path))[0]
            output_path = os.path.join(self.output_dir, f"{stem}_clean.png")

        cv2.imwrite(output_path, result)
        print(f"\n  ✓  Result:     {output_path}")

        if save_comparison:
            comp = os.path.splitext(output_path)[0] + "_comparison.png"
            self._save_comparison(img, mask, result, comp)
            print(f"  ✓  Comparison: {comp}")

        print(f"\n{SEP}\n  Done!\n{SEP}\n")
        return result

    @staticmethod
    def _load_image(path):
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Cannot open image: {path}")
        return img

    @staticmethod
    def _load_mask(path, h, w):
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Cannot open mask: {path}")
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        return mask

    @staticmethod
    def _save_comparison(original, mask, result, path):
        h, w  = original.shape[:2]
        sep   = 8; lbl_h = 52
        red   = np.zeros_like(original); red[:,:,2] = 255
        m3    = np.stack([mask]*3, axis=2)
        ov    = np.where(m3>0, cv2.addWeighted(original,0.4,red,0.6,0), original)
        canvas= np.full((h+lbl_h, w*3+sep*2, 3), 18, dtype=np.uint8)
        canvas[:h, :w]                           = original
        canvas[:h, w+sep:w*2+sep]                = ov
        canvas[:h, w*2+sep*2:]                   = result
        canvas[:h, w:w+sep]                      = 50
        canvas[:h, w*2+sep:w*2+sep*2]            = 50
        font  = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.5, min(0.75, w/550.0))
        for idx,(lbl,col) in enumerate(zip(
            ["ORIGINAL","MASK","RESULT"],
            [(160,160,160),(160,160,160),(60,210,60)]
        )):
            tx = idx*(w+sep)+max(8, w//2-int(len(lbl)*9*scale))
            cv2.putText(canvas, lbl, (tx,h+36), font, scale, col, 1, cv2.LINE_AA)
        cv2.imwrite(path, canvas)


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def _build_parser():
    p = argparse.ArgumentParser(
        prog="inpaint.py",
        description="Remove watermarks — no scipy needed, no rectangular artifacts.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
examples:
  python inpaint.py --image samples/photo.jpg
  python inpaint.py --image samples/photo.jpg --auto-detect
  python inpaint.py --image samples/photo.jpg --mask samples/photo_mask.png
  python inpaint.py --image samples/photo.jpg --output output/clean.png
  python inpaint.py --image samples/photo.jpg --radius 40 --dilate 15
""")
    p.add_argument("--image",       required=True, help="Input image path.")
    p.add_argument("--mask",        default=None,
                   help="Pre-drawn mask PNG (white=fill). Auto-detected if omitted.")
    p.add_argument("--auto-detect", action="store_true",
                   help="Explicitly enable auto-detection (default when --mask omitted).")
    p.add_argument("--output",      default=None,
                   help="Output path. Default: output/<stem>_clean.png")
    p.add_argument("--output-dir",  default="output",
                   help="Output folder (default: output/).")
    p.add_argument("--radius",      type=int, default=35,
                   help="Inpainting radius px (default: 35).")
    p.add_argument("--dilate",      type=int, default=13,
                   help="Mask dilation px (default: 13).")
    p.add_argument("--no-mask",     action="store_true",
                   help="Don't save the auto-detected mask.")
    p.add_argument("--no-compare",  action="store_true",
                   help="Don't save the comparison image.")
    return p


def main():
    args    = _build_parser().parse_args()
    remover = WatermarkRemover(output_dir=args.output_dir)
    remover.detector.dilation_px = args.dilate
    remover.engine.r_large       = args.radius
    remover.engine.r_small       = max(8, args.radius // 2)
    remover.remove(
        image_path      = args.image,
        mask_path       = args.mask,
        output_path     = args.output,
        save_mask       = not args.no_mask,
        save_comparison = not args.no_compare,
    )


if __name__ == "__main__":
    main()