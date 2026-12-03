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

    # Locate the horizontal dashed cut band between 55% and 74% down the page
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    band_top = int(h * 0.54)
    band_bot = int(h * 0.75)
    band = gray[band_top:band_bot, int(w * 0.08) : int(w * 0.92)]
    # Dark ink density per row; dashed scissor line shows as a thin spike on white paper
    row_darkness = (band < 180).mean(axis=1)

    split_y = int(h * 0.65)
    if row_darkness.size > 0:
        # Look for a thin dark row (>12% dark pixels, surrounded by mostly white rows)
        candidate_rows = np.where((row_darkness > 0.08) & (row_darkness < 0.65))[0]
        for r in candidate_rows:
            above = float(row_darkness[max(0, r - 6) : max(1, r - 1)].mean()) if r > 1 else 0.0
            below = float(row_darkness[min(len(row_darkness) - 1, r + 2) : min(len(row_darkness), r + 7)].mean())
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
    # Pick column with lowest ink or the vertical dashed divider
    split_x = bw // 2
    if col_darkness.size > 0:
        # Prefer pure white gutter or dashed line center
        split_x = mid_left + int(np.argmin(col_darkness))

    left_raw = bottom_strip[:, :split_x]
    right_raw = bottom_strip[:, split_x:]

    front = _trim_uniform_margin(left_raw, tol=16)
    back = _trim_uniform_margin(right_raw, tol=16)

    # Validate non-empty content
    if front.shape[0] < 40 or front.shape[1] < 60 or back.shape[0] < 40 or back.shape[1] < 60:
        return None
    return front, back
