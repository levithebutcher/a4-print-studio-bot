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


def _tight_card_crop(half_bgr: np.ndarray) -> np.ndarray:
    trimmed = _trim_uniform_margin(half_bgr, tol=16)
    g = cv2.cvtColor(trimmed, cv2.COLOR_BGR2GRAY)
    non_white = (g < 240).astype(np.uint8)
    coords = np.argwhere(non_white > 0)
    if len(coords) > 200:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        if (y1 - y0) < trimmed.shape[0] * 0.92 or (x1 - x0) < trimmed.shape[1] * 0.92:
            pad = 4
            hh, ww = trimmed.shape[:2]
            return trimmed[max(0, y0 - pad) : min(hh, y1 + pad), max(0, x0 - pad) : min(ww, x1 + pad)]
    return trimmed


def _find_vertical_divider(gray: np.ndarray) -> tuple[int, int]:
    """Locate center vertical fold/cut line column and its dash-transition score."""
    h, w = gray.shape
    c0, c1 = int(w * 0.42), int(w * 0.58)
    cband = gray[int(h * 0.35) : int(h * 0.95), c0:c1] < 225
    if cband.shape[0] < 20 or cband.shape[1] < 4:
        return w // 2, 0
    col_trans = (cband[:-1, :] != cband[1:, :]).sum(axis=0)
    best_idx = int(np.argmax(col_trans))
    max_trans = int(col_trans[best_idx])
    if max_trans >= 12:
        return c0 + best_idx, max_trans

    # Boxed e-Aadhaar fallback: blurred/solid center seam spanning most of the letter height
    s0, s1 = int(w * 0.45), int(w * 0.55)
    sband = gray[int(h * 0.12) : int(h * 0.76), s0:s1] < 222
    if sband.shape[0] >= 40 and sband.shape[1] >= 4:
        col_sol = sband.mean(axis=0)
        sol_idx = int(np.argmax(col_sol))
        if float(col_sol[sol_idx]) >= 0.78:
            # Prefer a narrow white center gutter right beside the solid box border if present
            gutter_x = s0 + sol_idx
            for dx in range(-4, 5):
                xx = gutter_x + dx
                if s0 <= xx < s1 and float(col_sol[xx - s0]) < 0.25:
                    if any(0 <= xx + d - s0 < s1 - s0 and float(col_sol[xx + d - s0]) >= 0.65 for d in (-3, -2, -1, 1, 2, 3)):
                        return xx, 24
            return gutter_x, 24

    # Fallback: whitest column in bottom strip
    bot = gray[int(h * 0.65) : int(h * 0.96), c0:c1] < 220
    col_dark = bot.mean(axis=0)
    return (c0 + int(np.argmin(col_dark))), max_trans


def _find_scissor_row(gray: np.ndarray, split_x: int, y_min_frac: float = 0.40, y_max_frac: float = 0.85) -> tuple[int | None, int]:
    """Locate horizontal dashed scissor cut row using bilateral dash-transition scoring."""
    h, w = gray.shape
    r0 = int(h * y_min_frac)
    r1 = int(h * y_max_frac)
    lx1 = max(int(w * 0.08), split_x - 8)
    rx0 = min(int(w * 0.90), split_x + 8)
    if r1 - r0 < 20 or lx1 <= int(w * 0.06) + 12 or rx0 >= int(w * 0.94) - 12:
        return None, 0

    # Use < 228 so faint JPEG-compressed dashed cut lines on low-res e-Aadhaar images remain visible
    lb = gray[r0:r1, int(w * 0.06) : lx1] < 228
    rb = gray[r0:r1, rx0 : int(w * 0.94)] < 228
    l_tr = (lb[:, :-1] != lb[:, 1:]).sum(axis=1)
    r_tr = (rb[:, :-1] != rb[:, 1:]).sum(axis=1)
    l_dk = lb.mean(axis=1)
    r_dk = rb.mean(axis=1)

    gap_max = max(3, int(round(h * 0.008)))
    x_a, x_b = int(w * 0.08), int(w * 0.92)
    best_y: int | None = None
    best_sc = 0
    for idx in range(len(l_tr)):
        sc = min(int(l_tr[idx]), int(r_tr[idx]))
        if sc < 6 or l_dk[idx] > 0.85 or r_dk[idx] > 0.85:
            continue
        y = r0 + idx
        # Verify crisp white gutter within a few pixels both above and below the dashed line
        min_ab = min(float((gray[max(0, y - k), x_a:x_b] < 222).mean()) for k in range(1, gap_max + 1))
        min_bl = min(float((gray[min(h - 1, y + k), x_a:x_b] < 222).mean()) for k in range(1, gap_max + 1))
        if min_ab < 0.05 and min_bl < 0.05 and sc > best_sc:
            best_sc = sc
            best_y = y
    return best_y, best_sc


def _split_below_scissor(page_bgr: np.ndarray, split_y: int, split_x: int) -> tuple[np.ndarray, np.ndarray] | None:
    h, w = page_bgr.shape[:2]
    y0 = min(h - 40, split_y + max(4, int(h * 0.005)))
    bottom_strip = page_bgr[y0 : int(h * 0.992), :]
    bh, bw = bottom_strip.shape[:2]
    if bh < 80 or bw < 160:
        return None

    margin = max(4, round(bw * 0.006))
    left_raw = bottom_strip[:, : max(40, split_x - margin)]
    right_raw = bottom_strip[:, min(bw - 40, split_x + margin) :]

    front = _tight_card_crop(left_raw)
    back = _tight_card_crop(right_raw)
    if front.shape[0] < 40 or front.shape[1] < 60 or back.shape[0] < 40 or back.shape[1] < 60:
        return None
    return front, back


def extract_eaadhaar_from_image(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Strictly detect & extract Front+Back cutout from a cropped or full e-Aadhaar letter image."""
    h, w = image_bgr.shape[:2]
    if h < 300 or w < 360:
        return None
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    split_x, v_trans = _find_vertical_divider(gray)
    if v_trans < 16:
        return None
    split_y, h_score = _find_scissor_row(gray, split_x, y_min_frac=0.35, y_max_frac=0.85)
    if split_y is None or h_score < 16:
        return None

    pair = _split_below_scissor(image_bgr, split_y, split_x)
    if pair is None:
        return None
    front, back = pair
    # Ensure both extracted cards are plausibly card-shaped landscape cutouts
    if (front.shape[1] / max(1, front.shape[0])) < 1.15 or (back.shape[1] / max(1, back.shape[0])) < 1.15:
        return None
    return front, back


def extract_eaadhaar_front_back(page_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract Front and Back Aadhaar card regions from an e-Aadhaar A4 letter page or cutout image."""
    h, w = page_bgr.shape[:2]
    if h < 350 or w < 300:
        return None

    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    split_x, v_trans = _find_vertical_divider(gray)
    split_y, _ = _find_scissor_row(gray, split_x, y_min_frac=0.40, y_max_frac=0.85)

    if split_y is None:
        if h <= w and v_trans < 16:
            return None
        split_y = int(h * 0.65)

    return _split_below_scissor(page_bgr, split_y, split_x)
