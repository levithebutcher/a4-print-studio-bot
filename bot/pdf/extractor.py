from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from bot.vision.detector import _trim_uniform_margin


@dataclass
class PdfInspection:
    page_count: int
    is_encrypted: bool
    is_likely_eaadhaar: bool = False


def inspect_pdf(pdf_path: Path) -> PdfInspection:
    """Inspect a PDF file without modifying or persisting any contents."""
    with pymupdf.open(pdf_path) as doc:
        if doc.needs_pass:
            return PdfInspection(page_count=0, is_encrypted=True)
        likely_eaadhaar = False
        if len(doc) >= 1:
            page = doc[0]
            rect = page.rect
            text_sample = (page.get_text("text") or "").lower()
            is_a4_portrait = 580 <= rect.width <= 615 and 820 <= rect.height <= 865
            if is_a4_portrait and (
                "aadhaar" in text_sample
                or "unique identification authority" in text_sample
                or "enrolment" in text_sample
                or "vid" in text_sample
            ):
                likely_eaadhaar = True
        return PdfInspection(
            page_count=len(doc),
            is_encrypted=False,
            is_likely_eaadhaar=likely_eaadhaar,
        )


def unlock_and_render_pdf(
    pdf_path: Path,
    password: str | None = None,
    dpi: int = 350,
    max_pages: int = 10,
) -> tuple[list[np.ndarray], bool]:
    """Unlock (if needed) and rasterize PDF pages to BGR images.

    Returns (list_of_bgr_images, is_likely_eaadhaar).
    Raises ValueError if password is wrong or PDF cannot be unlocked.
    """
    with pymupdf.open(pdf_path) as doc:
        if doc.needs_pass:
            if not password or not doc.authenticate(password):
                raise ValueError("Invalid PDF password")

        likely_eaadhaar = False
        if len(doc) >= 1:
            rect = doc[0].rect
            text_sample = (doc[0].get_text("text") or "").lower()
            is_a4_portrait = 580 <= rect.width <= 615 and 820 <= rect.height <= 865
            if is_a4_portrait and (
                "aadhaar" in text_sample
                or "unique identification authority" in text_sample
                or "enrolment" in text_sample
            ):
                likely_eaadhaar = True

        zoom = dpi / 72.0
        mat = pymupdf.Matrix(zoom, zoom)
        pages: list[np.ndarray] = []
        for idx in range(min(len(doc), max_pages)):
            pix = doc[idx].get_pixmap(matrix=mat, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 3:
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            elif pix.n == 1:
                bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            else:
                bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
            pages.append(bgr)

        return pages, likely_eaadhaar


def extract_eaadhaar_front_back(page_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract Front and Back Aadhaar card regions from an e-Aadhaar A4 letter page.

    Standard UIDAI e-Aadhaar places the cutout card in the bottom ~35% of page 1:
    Front on the left half, Back on the right half.
    """
    h, w = page_bgr.shape[:2]
    if h <= w or h < 400 or w < 300:
        return None

    # Locate the horizontal dashed/solid cut band between 54% and 75% down the page
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    band_top = int(h * 0.54)
    band_bot = int(h * 0.75)
    band = gray[band_top:band_bot, int(w * 0.08) : int(w * 0.92)]
    center_band = gray[band_top:band_bot, int(w * 0.45) : int(w * 0.55)]
    row_darkness = (band < 228).mean(axis=1)
    center_darkness = (center_band < 228).mean(axis=1)

    split_y = int(h * 0.65)
    if row_darkness.size > 0:
        # True scissor line crosses the center gutter between Front/Back cards and has white margin above & below
        candidate_rows = np.where((row_darkness > 0.08) & (row_darkness < 0.72) & (center_darkness > 0.05))[0]
        for r in candidate_rows:
            above = float(row_darkness[max(0, r - 8) : max(1, r - 1)].mean()) if r > 1 else 0.0
            below = float(row_darkness[min(len(row_darkness) - 1, r + 2) : min(len(row_darkness), r + 9)].mean())
            if above < 0.05 and below < 0.05:
                split_y = band_top + int(r) + max(4, int(h * 0.008))
                break

    bottom_strip = page_bgr[split_y : int(h * 0.975), :]
    bh, bw = bottom_strip.shape[:2]
    if bh < 80 or bw < 160:
        return None

    # Find vertical center fold/cut line near middle (45%..55% of width)
    mid_left = int(bw * 0.45)
    mid_right = int(bw * 0.55)
    mid_band = cv2.cvtColor(bottom_strip[:, mid_left:mid_right], cv2.COLOR_BGR2GRAY)
    col_darkness = (mid_band < 200).mean(axis=0)
    split_x = bw // 2
    if col_darkness.size > 0:
        split_x = mid_left + int(np.argmin(col_darkness))

    left_raw = bottom_strip[:, :split_x]
    right_raw = bottom_strip[:, split_x:]

    def _tight_card_crop(half_bgr: np.ndarray) -> np.ndarray:
        trimmed = _trim_uniform_margin(half_bgr, tol=16)
        g = cv2.cvtColor(trimmed, cv2.COLOR_BGR2GRAY)
        non_white = (g < 240).astype(np.uint8)
        # Fallback tight content box if corners missed trimming (e.g., clipped top border or faint footer)
        coords = np.argwhere(non_white > 0)
        if len(coords) > 200:
            y0, x0 = coords.min(axis=0)
            y1, x1 = coords.max(axis=0) + 1
            if (y1 - y0) < trimmed.shape[0] * 0.92 or (x1 - x0) < trimmed.shape[1] * 0.92:
                pad = 4
                hh, ww = trimmed.shape[:2]
                return trimmed[max(0, y0 - pad) : min(hh, y1 + pad), max(0, x0 - pad) : min(ww, x1 + pad)]
        return trimmed

    front = _tight_card_crop(left_raw)
    back = _tight_card_crop(right_raw)

    # Validate non-empty content
    if front.shape[0] < 40 or front.shape[1] < 60 or back.shape[0] < 40 or back.shape[1] < 60:
        return None
    return front, back
