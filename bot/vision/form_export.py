from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

from bot.models import SignatureInkMode
from bot.vision.portrait import apply_brightness_contrast


@dataclass
class FormExportResult:
    file_path: Path
    width_px: int
    height_px: int
    size_bytes: int
    format: Literal["JPEG", "PNG"]
    dpi: int
    quality_used: int
    within_kb_bounds: bool
    warnings: list[str]

    @property
    def size_kb(self) -> float:
        return self.size_bytes / 1024.0


def clean_signature_or_stamp(
    bgr: np.ndarray,
    ink_mode: SignatureInkMode = SignatureInkMode.AUTO_BLACK,
    brightness: int = 0,
    contrast: float = 1.0,
    is_thumb_or_declaration: bool = False,
) -> np.ndarray:
    """Remove paper shadows/tint, whiten background cleanly to #FFFFFF, and auto-trim around ink."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    h, w = l_ch.shape

    # Estimate uneven paper background illumination with morphological closing
    ksize = max(15, (min(h, w) // 10) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    bg = cv2.morphologyEx(l_ch, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (ksize, ksize), 0).astype(np.float32)
    bg = np.maximum(bg, 30.0)

    # Divide out lighting gradient so paper becomes uniformly bright
    norm_l = np.clip((l_ch.astype(np.float32) / bg) * 255.0, 0.0, 255.0)
    # Estimate normalized paper level (85th percentile) and real dark ink floor (0.5th percentile for thin strokes)
    paper_level = float(np.percentile(norm_l, 85))
    ink_floor = float(np.percentile(norm_l, 0.5))

    # Stretch ink-to-paper cleanly while clipping faint paper grain & pale ruled notebook lines to 255
    stretched = np.clip((norm_l - ink_floor * 0.85) * (255.0 / max(20.0, paper_level * 0.90 - ink_floor * 0.85)), 0, 255)
    str_low = float(np.percentile(stretched, 0.5))
    str_paper = float(np.percentile(stretched, 85))
    if str_paper - str_low > 60.0:
        white_cut = float(np.clip(str_low + 0.65 * (str_paper - str_low), 150.0, 195.0))
    else:
        white_cut = 212.0
    stretched = np.where(stretched > white_cut, 255.0, stretched).astype(np.uint8)

    if ink_mode == SignatureInkMode.AUTO_BLACK:
        # Darken stroke midtones cleanly while keeping smooth anti-aliased edges
        stroke_f = stretched.astype(np.float32) / 255.0
        gamma = 1.45 if not is_thumb_or_declaration else 1.25
        darkened = np.clip((stroke_f ** gamma) * 255.0, 0, 255).astype(np.uint8)
        darkened = np.where(darkened > 224, 255, darkened).astype(np.uint8)
        out_bgr = cv2.cvtColor(darkened, cv2.COLOR_GRAY2BGR)
    elif ink_mode == SignatureInkMode.BLUE_INK:
        # Preserve pure white paper while tinting dark ink pixels rich ballpoint blue
        ink_strength = np.clip((235.0 - stretched.astype(np.float32)) / 235.0, 0.0, 1.0)
        b_out = np.clip(255.0 - ink_strength * 95.0, 0, 255)
        g_out = np.clip(255.0 - ink_strength * 205.0, 0, 255)
        r_out = np.clip(255.0 - ink_strength * 238.0, 0, 255)
        out_bgr = cv2.merge([b_out, g_out, r_out]).astype(np.uint8)
    else:
        # CLEAN_ORIGINAL: neutral white paper, preserve original ink hue
        merged_lab = cv2.merge([stretched, a_ch, b_ch])
        out_bgr = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)
        white_mask = stretched >= 245
        out_bgr[white_mask] = (255, 255, 255)

    out_bgr = apply_brightness_contrast(out_bgr, brightness=brightness, contrast=contrast)
    # Re-ensure pure white background after brightness/contrast
    gray_chk = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2GRAY)
    out_bgr[gray_chk > 235] = (255, 255, 255)

    # Whiten isolated dark desk/table corners or edge shadows touching the outer 2px border
    raw_ink = (cv2.cvtColor(out_bgr, cv2.COLOR_BGR2GRAY) < 228).astype(np.uint8)
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(raw_ink)
    clean_ink = raw_ink.copy()
    if n_lbl > 2:
        for lbl in range(1, n_lbl):
            bx, by, bw, bh, _area = stats[lbl]
            touches_border = bx <= 2 or by <= 2 or (bx + bw) >= (w - 2) or (by + bh) >= (h - 2)
            # Small/medium blobs touching the image outer frame (desk corners, fingers) are noise
            if touches_border and (bw < w * 0.45 and bh < h * 0.45):
                clean_ink[lbls == lbl] = 0
                out_bgr[lbls == lbl] = (255, 255, 255)

    # Auto-trim blank whitespace around actual signature ink strokes
    coords = np.argwhere(clean_ink > 0)
    if len(coords) < 12:
        coords = np.argwhere(raw_ink > 0)
    if len(coords) >= 12:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        pad_x = max(6, round((x1 - x0) * 0.06))
        pad_y = max(6, round((y1 - y0) * 0.10))
        x0 = max(0, x0 - pad_x)
        y0 = max(0, y0 - pad_y)
        x1 = min(w, x1 + pad_x)
        y1 = min(h, y1 + pad_y)
        out_bgr = out_bgr[y0:y1, x0:x1]

    return out_bgr


def fit_signature_to_canvas(sig_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Aspect-preserving fit of signature/thumb onto exact pure-white (target_w × target_h) canvas."""
    sh, sw = sig_bgr.shape[:2]
    pad_frac = 0.90
    avail_w = max(8, round(target_w * pad_frac))
    avail_h = max(8, round(target_h * pad_frac))

    scale = min(avail_w / max(1, sw), avail_h / max(1, sh))
    new_w = max(1, min(target_w, round(sw * scale)))
    new_h = max(1, min(target_h, round(sh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(sig_bgr, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
    ox = (target_w - new_w) // 2
    oy = (target_h - new_h) // 2
    canvas[oy : oy + new_h, ox : ox + new_w] = resized
    return canvas


def fit_photo_to_pixels(photo_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Cover-fit cropped photo cleanly to exact (target_w × target_h) pixels without stretching."""
    h, w = photo_bgr.shape[:2]
    target_aspect = target_w / max(1, target_h)
    cur_aspect = w / max(1, h)
    if abs(cur_aspect - target_aspect) > 0.015:
        if cur_aspect > target_aspect:
            crop_w = max(1, round(h * target_aspect))
            x0 = (w - crop_w) // 2
            photo_bgr = photo_bgr[:, x0 : x0 + crop_w]
        else:
            crop_h = max(1, round(w / target_aspect))
            y0 = (h - crop_h) // 2
            photo_bgr = photo_bgr[y0 : y0 + crop_h, :]
        h, w = photo_bgr.shape[:2]

    interp = cv2.INTER_AREA if (w > target_w or h > target_h) else cv2.INTER_LANCZOS4
    return cv2.resize(photo_bgr, (target_w, target_h), interpolation=interp)


def _inject_jpeg_com_padding(jpeg_bytes: bytes, pad_bytes_needed: int) -> bytes:
    """Insert standard ISO/IEC 10918-1 JPEG COM (0xFFFE) segments right after SOI (0xFFD8)."""
    if pad_bytes_needed <= 0 or not jpeg_bytes.startswith(b"\xff\xd8"):
        return jpeg_bytes

    segments = bytearray()
    remaining = pad_bytes_needed
    while remaining > 0:
        # Each COM segment has 4 header bytes (FF FE LL LL) + payload (<= 65500)
        payload_len = min(65000, max(1, remaining - 4))
        total_len_field = payload_len + 2  # JPEG marker length includes the 2 length bytes
        segments.extend(b"\xff\xfe")
        segments.extend(total_len_field.to_bytes(2, "big"))
        segments.extend(b" " * payload_len)
        remaining -= (4 + payload_len)

    return jpeg_bytes[:2] + bytes(segments) + jpeg_bytes[2:]


def _encode_jpeg_bytes(
    pil_rgb: Image.Image,
    quality: int,
    subsampling: int,
    optimize: bool,
    dpi: int,
) -> bytes:
    buf = io.BytesIO()
    pil_rgb.save(
        buf,
        format="JPEG",
        quality=quality,
        subsampling=subsampling,
        optimize=optimize,
        dpi=(dpi, dpi),
    )
    return buf.getvalue()


def encode_image_to_kb_range(
    bgr: np.ndarray,
    out_path: Path,
    fmt: Literal["JPEG", "PNG"] = "JPEG",
    min_kb: float = 10.0,
    max_kb: float = 50.0,
    dpi: int = 200,
) -> FormExportResult:
    """Encode image to exact target format and strictly enforce [min_kb, max_kb] byte bounds."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_rgb = Image.fromarray(rgb)

    min_bytes = max(1, int(round(min_kb * 1024)))
    max_bytes = max(min_bytes + 512, int(round(max_kb * 1024)))
    warnings: list[str] = []

    if fmt == "PNG":
        buf = io.BytesIO()
        pil_rgb.save(buf, format="PNG", compress_level=9, optimize=True, dpi=(dpi, dpi))
        best_bytes = buf.getvalue()
        q_used = 100

        if len(best_bytes) > max_bytes:
            for colors in (256, 128, 64, 32):
                quantized = pil_rgb.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
                qbuf = io.BytesIO()
                quantized.save(qbuf, format="PNG", compress_level=9, optimize=True, dpi=(dpi, dpi))
                best_bytes = qbuf.getvalue()
                if len(best_bytes) <= max_bytes:
                    break

        if len(best_bytes) < min_bytes:
            pad_len = min_bytes - len(best_bytes) + 64
            info = PngImagePlugin.PngInfo()
            info.add_text("PrintStudio", " " * max(1, pad_len))
            pbuf = io.BytesIO()
            pil_rgb.save(pbuf, format="PNG", compress_level=9, pnginfo=info, dpi=(dpi, dpi))
            candidate = pbuf.getvalue()
            if len(candidate) <= max_bytes:
                best_bytes = candidate

        out_path.write_bytes(best_bytes)
        within = min_bytes <= len(best_bytes) <= max_bytes
        if not within:
            warnings.append(f"PNG size ({len(best_bytes)/1024:.1f} KB) exceeded target ceiling")
        return FormExportResult(
            file_path=out_path,
            width_px=w,
            height_px=h,
            size_bytes=len(best_bytes),
            format="PNG",
            dpi=dpi,
            quality_used=q_used,
            within_kb_bounds=within,
            warnings=warnings,
        )

    # JPEG precision binary search: prefer subsampling=0 (4:4:4) when it fits, else subsampling=2 (4:2:0)
    best_bytes = b""
    best_q = 85

    for subsampling in (0, 2):
        lo, hi = 12, 98
        pass_best: tuple[int, bytes] | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            data = _encode_jpeg_bytes(pil_rgb, quality=mid, subsampling=subsampling, optimize=True, dpi=dpi)
            if len(data) <= max_bytes:
                pass_best = (mid, data)
                lo = mid + 1
            else:
                hi = mid - 1
        if pass_best is not None and (pass_best[0] >= 55 or subsampling == 2):
            best_q, best_bytes = pass_best
            break

    # Last-resort quality floor if image is very dense and still > max_bytes
    if not best_bytes or len(best_bytes) > max_bytes:
        for q_low in (10, 8, 5):
            data = _encode_jpeg_bytes(pil_rgb, quality=q_low, subsampling=2, optimize=True, dpi=dpi)
            best_q, best_bytes = q_low, data
            if len(data) <= max_bytes:
                break

    # If below minimum KB threshold, first try optimize=False + subsampling=0, then valid JPEG COM padding
    if len(best_bytes) < min_bytes:
        rich_data = _encode_jpeg_bytes(pil_rgb, quality=98, subsampling=0, optimize=False, dpi=dpi)
        if min_bytes <= len(rich_data) <= max_bytes:
            best_q, best_bytes = 98, rich_data
        else:
            base_data = rich_data if len(rich_data) < min_bytes and len(rich_data) <= max_bytes else best_bytes
            base_q = 98 if base_data is rich_data else best_q
            needed = min_bytes - len(base_data) + 128
            # Keep safely below max_bytes
            max_allowed_pad = max_bytes - len(base_data)
            if max_allowed_pad >= (min_bytes - len(base_data)):
                pad_amt = min(needed, max_allowed_pad)
                best_bytes = _inject_jpeg_com_padding(base_data, pad_amt)
                best_q = base_q

    out_path.write_bytes(best_bytes)
    within = min_bytes <= len(best_bytes) <= max_bytes
    if not within:
        warnings.append(
            f"Final size {len(best_bytes) / 1024:.1f} KB is outside {min_kb:g}–{max_kb:g} KB target"
        )
    elif best_q < 45:
        warnings.append(f"High compression applied (Q={best_q}) to meet {max_kb:g} KB limit")

    return FormExportResult(
        file_path=out_path,
        width_px=w,
        height_px=h,
        size_bytes=len(best_bytes),
        format="JPEG",
        dpi=dpi,
        quality_used=best_q,
        within_kb_bounds=within,
        warnings=warnings,
    )
