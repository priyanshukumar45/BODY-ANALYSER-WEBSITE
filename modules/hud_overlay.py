"""
hud_overlay.py — PCL shared HUD helpers
  • draw_footer_hud  : navy #001f5b footer strip at bottom of frame
  • draw_pcl_logo    : PCL logo top-right corner overlay
"""

import cv2
import numpy as np
import os
from PIL import Image

# ── Navy blue in BGR ─────────────────────────────────────────────
NAVY_BGR   = (0x5b, 0x1f, 0x00)   # #001f5b → BGR
WHITE      = (255, 255, 255)
GREY_LBL   = (180, 180, 180)
STRIP_H    = 58                    # footer height in pixels — compact

# ── Logo: load once at module import ────────────────────────────
_LOGO_H    = 68                    # height in pixels

def _load_logo():
    _this_dir  = os.path.dirname(os.path.abspath(__file__))
    _parent    = os.path.dirname(_this_dir)

    logo_names = [
        "PCL_Logo.png",
        "pcl_logo_transparent.png",
        "pcl_logo.png",
    ]
    search_dirs = [
        _parent,
        _this_dir,
        os.path.join(_this_dir, "static"),
        os.path.join(_parent,   "static"),
        os.getcwd(),
        os.path.join(os.getcwd(), ".."),
    ]
    candidates = [os.path.join(d, n) for d in search_dirs for n in logo_names]

    for p in candidates:
        if os.path.exists(p):
            try:
                logo_pil = Image.open(p).convert("RGBA")
                aspect   = logo_pil.width / logo_pil.height
                target_w = max(1, int(_LOGO_H * aspect))
                logo_pil = logo_pil.resize((target_w, _LOGO_H), Image.LANCZOS)
                return np.array(logo_pil)          # H×W×4 RGBA uint8
            except Exception:
                pass
    return None

_PCL_LOGO = _load_logo()


# ─────────────────────────────────────────────────────────────────
def draw_footer_hud(frame, items):
    """
    Draw navy #001f5b footer strip at bottom of frame.

    items: list of (label_str, value_str)
      e.g. [("REPS","5"), ("CORRECT","4"), ("KNEE","95°")]
    """
    h, w = frame.shape[:2]
    y0   = h - STRIP_H

    # Navy background
    cv2.rectangle(frame, (0, y0), (w, h), NAVY_BGR, -1)
    # Thin top separator line
    cv2.line(frame, (0, y0), (w, y0), (100, 60, 20), 1)

    n = len(items)
    if n == 0:
        return

    col_w = w // n
    for i, (lbl, val) in enumerate(items):
        cx = i * col_w + col_w // 2

        # Value — white, bold-ish (upper half of strip)
        val_s  = str(val)
        vscale = 0.62
        vthick = 2
        (vw, vh), _ = cv2.getTextSize(val_s, cv2.FONT_HERSHEY_SIMPLEX, vscale, vthick)
        val_y = y0 + int(STRIP_H * 0.50)   # 50% down — centred in upper half
        cv2.putText(frame, val_s,
                    (cx - vw // 2, val_y),
                    cv2.FONT_HERSHEY_SIMPLEX, vscale, WHITE, vthick, cv2.LINE_AA)

        # Label — small grey, just below value
        lbl_s  = str(lbl).upper()
        lscale = 0.34
        (lw2, lh2), _ = cv2.getTextSize(lbl_s, cv2.FONT_HERSHEY_SIMPLEX, lscale, 1)
        lbl_y = y0 + STRIP_H - 8           # 8px from bottom edge
        cv2.putText(frame, lbl_s,
                    (cx - lw2 // 2, lbl_y),
                    cv2.FONT_HERSHEY_SIMPLEX, lscale, GREY_LBL, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────
def draw_pcl_logo(frame, margin=10):
    """
    Overlay PCL logo at top-right corner of frame.
    """
    if _PCL_LOGO is None:
        return

    logo = _PCL_LOGO
    lh, lw = logo.shape[:2]
    fh, fw = frame.shape[:2]

    max_w = fw // 3
    if lw > max_w:
        scale    = max_w / lw
        new_w    = max(1, int(lw * scale))
        new_h    = max(1, int(lh * scale))
        logo_pil = Image.fromarray(logo).resize((new_w, new_h), Image.LANCZOS)
        logo     = np.array(logo_pil)
        lh, lw   = logo.shape[:2]

    x1 = fw - lw - margin
    y1 = margin
    x2 = x1 + lw
    y2 = y1 + lh

    if x1 < 0 or y1 < 0 or x2 > fw or y2 > fh:
        return

    roi   = frame[y1:y2, x1:x2].astype(np.float32)
    alpha = logo[:, :, 3:4].astype(np.float32) / 255.0
    rgb   = logo[:, :, :3][:, :, ::-1].astype(np.float32)  # RGBA→BGR

    blended = roi * (1.0 - alpha) + rgb * alpha
    frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)