from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from bot.config import MM_PER_INCH


def load_image_exif_clean(path: Path) -> np.ndarray:
    """Load an image, apply EXIF orientation, strip metadata, and return BGR ndarray."""
    with Image.open(path) as img:
        oriented = ImageOps.exif_transpose(img)
        rgb = oriented.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def save_clean_image(bgr: np.ndarray, path: Path, quality: int = 95) -> None:
    """Save BGR image to disk with zero EXIF/GPS/XMP metadata."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        img.save(path, format="JPEG", quality=quality, optimize=True)
    else:
        img.save(path, format="PNG", compress_level=4)


def compute_effective_dpi(
    width_px: int,
    height_px: int,
    target_width_mm: float,
    target_height_mm: float,
) -> int:
    """Calculate the lowest-axis physical DPI when printed at target_width_mm × target_height_mm."""
    if width_px <= 0 or height_px <= 0 or target_width_mm <= 0 or target_height_mm <= 0:
        return 0
    dpi_x = width_px / (target_width_mm / MM_PER_INCH)
    dpi_y = height_px / (target_height_mm / MM_PER_INCH)
    return max(1, round(min(dpi_x, dpi_y)))


def estimate_blur_score(bgr: np.ndarray) -> float:
    """Estimate image sharpness via Laplacian variance on a normalized scale."""
    h, w = bgr.shape[:2]
    max_dim = max(h, w)
    if max_dim > 800:
        scale = 800.0 / max_dim
        resized = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        resized = bgr
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def rotate_image_90(bgr: np.ndarray, degrees_cw: int) -> np.ndarray:
    """Rotate image by 0, 90, 180, or 270 degrees clockwise."""
    deg = degrees_cw % 360
    if deg == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def build_quality_warnings(
    effective_dpi: int,
    blur_score: float,
    confidence: float,
    auto_cropped: bool,
    *,
    uploaded_as_photo: bool = False,
    src_min_dim: int = 0,
    cropped_min_dim: int = 0,
) -> list[str]:
    """Generate concise, actionable print-quality and Telegram-upload hints."""
    warnings: list[str] = []
    via_photo_tip = (
        "Telegram compresses Photos — send original via 📎 Paperclip ➜ File (Document) for full sharpness."
        if uploaded_as_photo
        else "Upload a sharper, higher-resolution original photo if available."
    )

    if effective_dpi < 160 or (0 < cropped_min_dim < 220) or (0 < src_min_dim < 320):
        warnings.append(f"Low resolution (~{effective_dpi} DPI). {via_photo_tip}")
    elif effective_dpi < 240 or (0 < cropped_min_dim < 300):
        warnings.append(
            f"Moderate resolution (~{effective_dpi} DPI) — usable, though 300+ DPI via 📎 ➜ File looks cleaner."
            if uploaded_as_photo
            else f"Moderate resolution (~{effective_dpi} DPI) — usable; higher-res source recommended."
        )

    if blur_score < 32.0:
        warnings.append("Image appears soft or slightly out of focus.")

    if auto_cropped and confidence < 0.45:
        warnings.append("Card edges were low-contrast — check preview or switch to Full Fit if clipped.")

    return warnings
