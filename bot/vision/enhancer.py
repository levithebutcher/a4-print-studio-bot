from __future__ import annotations

import cv2
import numpy as np

from bot.models import EnhancementMode


def _neutralize_color_cast(bgr: np.ndarray, strength: float = 0.55) -> np.ndarray:
    """Gentle gray-world / Lab A-B balancing to remove warm indoor bulb tint."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch, a_ch, b_ch = cv2.split(lab)
    # Only balance mid-to-bright regions to avoid skewed dark border bias
    mask = l_ch > 45
    if np.any(mask):
        a_shift = (float(np.median(a_ch[mask])) - 128.0) * strength
        b_shift = (float(np.median(b_ch[mask])) - 128.0) * strength
        a_shift = float(np.clip(a_shift, -14.0, 14.0))
        b_shift = float(np.clip(b_shift, -14.0, 14.0))
        a_ch = np.clip(a_ch - a_shift, 0.0, 255.0)
        b_ch = np.clip(b_ch - b_shift, 0.0, 255.0)
    merged = cv2.merge([l_ch, a_ch, b_ch]).astype(np.uint8)
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _flatten_illumination(bgr: np.ndarray, target_white: float = 246.0) -> np.ndarray:
    """Remove uneven shadows and dim indoor lighting using morphological illumination estimation."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    h, w = l_ch.shape
    ksize = max(15, (min(h, w) // 16) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    # Morphological closing estimates the smooth illumination surface without text/features
    bg = cv2.morphologyEx(l_ch, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (ksize, ksize), 0).astype(np.float32)
    bg = np.maximum(bg, 32.0)

    normalized_l = (l_ch.astype(np.float32) / bg) * target_white
    # Blend slightly with original L so photos/faces retain natural depth
    blended_l = 0.78 * normalized_l + 0.22 * l_ch.astype(np.float32)
    l_out = np.clip(blended_l, 0, 255).astype(np.uint8)
    merged = cv2.merge([l_out, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _unsharp_mask(bgr: np.ndarray, sigma: float = 1.0, amount: float = 0.45) -> np.ndarray:
    """Crisp text sharpening without amplifying color noise."""
    blurred = cv2.GaussianBlur(bgr, (0, 0), sigma)
    sharpened = cv2.addWeighted(bgr, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _has_uneven_lighting(bgr: np.ndarray) -> bool:
    """Heuristic check for significant shadow gradients across the image."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (15, 15), 0)
    p90 = float(np.percentile(blur, 90))
    p15 = float(np.percentile(blur, 15))
    return (p90 - p15) > 48.0


def enhance_document(
    bgr: np.ndarray,
    mode: EnhancementMode = EnhancementMode.AUTO,
    is_id_card: bool = True,
) -> np.ndarray:
    """Apply print-optimized image enhancement."""
    if mode == EnhancementMode.RAW:
        return bgr

    resolved_mode = mode
    if mode == EnhancementMode.AUTO:
        resolved_mode = EnhancementMode.NATURAL if is_id_card else EnhancementMode.SCAN_PRO

    if resolved_mode == EnhancementMode.NATURAL:
        out = _neutralize_color_cast(bgr, strength=0.45)
        if _has_uneven_lighting(out):
            # Mild shadow lift for ID cards taken under angled desk lamps
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(l_ch)
            l_mix = np.clip(0.55 * clahe.astype(np.float32) + 0.45 * l_ch.astype(np.float32), 0, 255).astype(np.uint8)
            out = cv2.cvtColor(cv2.merge([l_mix, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        else:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8)).apply(l_ch)
            l_mix = np.clip(0.35 * clahe.astype(np.float32) + 0.65 * l_ch.astype(np.float32), 0, 255).astype(np.uint8)
            out = cv2.cvtColor(cv2.merge([l_mix, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        out = cv2.bilateralFilter(out, d=5, sigmaColor=18, sigmaSpace=18)
        return _unsharp_mask(out, sigma=1.0, amount=0.45)

    if resolved_mode == EnhancementMode.SCAN_PRO:
        out = _neutralize_color_cast(bgr, strength=0.65)
        out = _flatten_illumination(out, target_white=248.0)
        # Gentle white-point stretch on L channel
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        hi = float(np.percentile(l_ch, 97))
        lo = float(np.percentile(l_ch, 2))
        if hi - lo > 30:
            l_stretched = np.clip((l_ch.astype(np.float32) - lo * 0.4) * (255.0 / max(1.0, hi - lo * 0.4)), 0, 255).astype(np.uint8)
            out = cv2.cvtColor(cv2.merge([l_stretched, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        return _unsharp_mask(out, sigma=1.0, amount=0.55)

    if resolved_mode == EnhancementMode.BW_PHOTOCOPY:
        # Ink-saver photocopy mode: crisp white paper + dark text + preserved photo midtones
        flat = _flatten_illumination(bgr, target_white=252.0)
        gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Push bright paper tones to pure white 255 while keeping midtones/dark text legible
        hi = float(np.percentile(gray, 90))
        lo = float(np.percentile(gray, 3))
        if hi - lo > 25:
            gray = (gray - lo * 0.7) * (255.0 / max(1.0, hi - lo * 0.7))
        gray = np.clip(gray, 0, 255)
        # Soft gamma contrast boost
        gray_u8 = np.clip((gray / 255.0) ** 1.18 * 255.0, 0, 255).astype(np.uint8)
        gray_u8 = np.where(gray_u8 > 224, 255, gray_u8).astype(np.uint8)
        bw_bgr = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
        return _unsharp_mask(bw_bgr, sigma=0.9, amount=0.50)

    return bgr
