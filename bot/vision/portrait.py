from __future__ import annotations

import io
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bot.config import PhysicalSize
from bot.models import PassportBgMode, PhotoFitMode

logger = logging.getLogger(__name__)

_REMBG_SESSION = None
_REMBG_LOCK = threading.Lock()
_YUNET_DETECTOR = None
_YUNET_LOCK = threading.Lock()
_YUNET_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"

_BG_BGR_MAP: dict[PassportBgMode, tuple[int, int, int]] = {
    PassportBgMode.WHITE: (255, 255, 255),
    PassportBgMode.LIGHT_BLUE: (245, 224, 195),  # #C3E0F5 RGB studio light blue
    PassportBgMode.SOFT_GRAY: (238, 234, 232),   # #E8EAEE RGB soft studio gray
}


@dataclass
class FaceObservation:
    box: tuple[int, int, int, int]  # (x, y, w, h)
    eye_center: tuple[float, float]


@dataclass
class PortraitResult:
    bgr: np.ndarray
    face_detected: bool


def _get_yunet_detector():
    global _YUNET_DETECTOR  # noqa: PLW0603
    if _YUNET_DETECTOR is not None:
        return _YUNET_DETECTOR
    if not _YUNET_MODEL_PATH.exists():
        return None
    try:
        _YUNET_DETECTOR = cv2.FaceDetectorYN.create(
            str(_YUNET_MODEL_PATH),
            "",
            (320, 320),
            score_threshold=0.55,
            nms_threshold=0.3,
            top_k=500,
        )
        return _YUNET_DETECTOR
    except Exception as exc:  # noqa: BLE001
        logger.debug("YuNet load failed: %s", exc)
        return None


def detect_primary_face(bgr: np.ndarray) -> FaceObservation | None:
    """Detect primary frontal face and eye midpoint using OpenCV YuNet CNN."""
    det = _get_yunet_detector()
    if det is None:
        return None

    h, w = bgr.shape[:2]
    scale = 1.0
    if max(h, w) > 800:
        scale = 800.0 / max(h, w)
        small = cv2.resize(bgr, (max(32, round(w * scale)), max(32, round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = bgr

    sh, sw = small.shape[:2]
    with _YUNET_LOCK:
        det.setInputSize((sw, sh))
        _, faces = det.detect(small)

    if faces is None or len(faces) == 0:
        return None

    # Pick largest confident face
    best = max(faces, key=lambda f: float(f[2]) * float(f[3]) * (0.5 + float(f[14])))
    bx, by, bw, bh = float(best[0]) / scale, float(best[1]) / scale, float(best[2]) / scale, float(best[3]) / scale
    rx, ry = float(best[4]) / scale, float(best[5]) / scale
    lx, ly = float(best[6]) / scale, float(best[7]) / scale
    eye_cx = (rx + lx) * 0.5
    eye_cy = (ry + ly) * 0.5
    return FaceObservation(
        box=(round(bx), round(by), max(1, round(bw)), max(1, round(bh))),
        eye_center=(eye_cx, eye_cy),
    )


def detect_largest_face(bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """Detect the primary frontal face (x, y, w, h) in the image."""
    obs = detect_primary_face(bgr)
    return obs.box if obs is not None else None


def _crop_with_padding(
    bgr: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    pad_color: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Crop region [y0:y1, x0:x1], padding cleanly with solid background color if outside bounds."""
    h, w = bgr.shape[:2]
    pad_left = max(0, -x0)
    pad_top = max(0, -y0)
    pad_right = max(0, x1 - w)
    pad_bottom = max(0, y1 - h)

    if pad_left or pad_top or pad_right or pad_bottom:
        bgr = cv2.copyMakeBorder(
            bgr,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=pad_color,
        )
        x0 += pad_left
        x1 += pad_left
        y0 += pad_top
        y1 += pad_top

    return bgr[y0:y1, x0:x1]


def _fit_whole_aspect(
    bgr: np.ndarray,
    target_aspect: float,
    pad_color: tuple[int, int, int] = (255, 255, 255),
    zoom_factor: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
) -> np.ndarray:
    """Contain-fit entire photo inside target_aspect without cropping edges (unless zoomed > 1)."""
    h, w = bgr.shape[:2]
    cur_aspect = w / max(1, h)
    if cur_aspect >= target_aspect:
        base_w = float(w)
        base_h = base_w / target_aspect
    else:
        base_h = float(h)
        base_w = base_h * target_aspect

    zoom = max(0.70, min(2.0, zoom_factor))
    crop_w = max(20, round(base_w / zoom))
    crop_h = max(20, round(base_h / zoom))

    cx = w * 0.5 + pan_x * crop_w
    cy = h * 0.5 + pan_y * crop_h
    x0 = round(cx - crop_w * 0.5)
    y0 = round(cy - crop_h * 0.5)
    return _crop_with_padding(bgr, x0, y0, x0 + crop_w, y0 + crop_h, pad_color=pad_color)


def _center_crop_aspect(
    bgr: np.ndarray,
    target_aspect: float,
    zoom_factor: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    pad_color: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Cover-crop cleanly inside real image bounds without inventing fake white margins."""
    h, w = bgr.shape[:2]
    cur_aspect = w / max(1, h)
    if cur_aspect > target_aspect:
        max_h = float(h)
        max_w = max_h * target_aspect
    else:
        max_w = float(w)
        max_h = max_w / target_aspect

    zoom = max(1.0, min(2.2, zoom_factor))
    crop_w = max(20, min(w, round(max_w / zoom)))
    crop_h = max(20, min(h, round(max_h / zoom)))

    cx = w * 0.5 + pan_x * crop_w
    cy = h * 0.48 + pan_y * crop_h
    x0 = max(0, min(w - crop_w, round(cx - crop_w * 0.5)))
    y0 = max(0, min(h - crop_h, round(cy - crop_h * 0.5)))
    return bgr[y0 : y0 + crop_h, x0 : x0 + crop_w]


def _replace_background_rembg(bgr: np.ndarray, bg_bgr: tuple[int, int, int]) -> np.ndarray | None:
    """Attempt high-quality human segmentation via rembg; returns None if model unavailable."""
    global _REMBG_SESSION  # noqa: PLW0603
    try:
        from rembg import new_session, remove

        with _REMBG_LOCK:
            if _REMBG_SESSION is None:
                _REMBG_SESSION = new_session("u2net_human_seg")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_in = Image.fromarray(rgb)
        buf_in = io.BytesIO()
        pil_in.save(buf_in, format="PNG")
        out_bytes = remove(buf_in.getvalue(), session=_REMBG_SESSION)
        rgba = Image.open(io.BytesIO(out_bytes)).convert("RGBA")
        arr = np.asarray(rgba, dtype=np.uint8)
        alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
        fg_bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32)
        bg_layer = np.full_like(fg_bgr, bg_bgr, dtype=np.float32)
        comp = fg_bgr * alpha + bg_layer * (1.0 - alpha)
        return np.clip(comp, 0, 255).astype(np.uint8)
    except Exception as exc:  # noqa: BLE001
        logger.debug("rembg unavailable, using GrabCut fallback: %s", exc)
        return None


def _replace_background_grabcut(bgr: np.ndarray, bg_bgr: tuple[int, int, int]) -> np.ndarray:
    """Fast local OpenCV GrabCut portrait matting fallback (works offline with zero downloads)."""
    h, w = bgr.shape[:2]
    scale = min(1.0, 400.0 / max(h, w))
    sw, sh = max(40, round(w * scale)), max(40, round(h * scale))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    cv2.ellipse(mask, (sw // 2, int(sh * 0.56)), (int(sw * 0.32), int(sh * 0.40)), 0, 0, 360, cv2.GC_PR_FGD, -1)
    cv2.ellipse(mask, (sw // 2, int(sh * 0.44)), (int(sw * 0.16), int(sh * 0.22)), 0, 0, 360, cv2.GC_FGD, -1)
    border = max(2, int(min(sw, sh) * 0.04))
    mask[:border, :] = cv2.GC_BGD
    mask[:, :border] = cv2.GC_BGD
    mask[:, -border:] = cv2.GC_BGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return bgr

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    alpha = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(alpha, (11, 11), 0)[:, :, None]

    fg_f = bgr.astype(np.float32)
    bg_f = np.full_like(fg_f, bg_bgr, dtype=np.float32)
    return np.clip(fg_f * alpha + bg_f * (1.0 - alpha), 0, 255).astype(np.uint8)


def apply_brightness_contrast(bgr: np.ndarray, brightness: int = 0, contrast: float = 1.0) -> np.ndarray:
    """Adjust portrait brightness (-60..+60) and contrast (0.6..1.5) cleanly."""
    if brightness == 0 and abs(contrast - 1.0) < 0.01:
        return bgr
    arr = bgr.astype(np.float32)
    if abs(contrast - 1.0) >= 0.01:
        arr = (arr - 127.5) * contrast + 127.5
    if brightness != 0:
        arr = arr + float(brightness)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _load_pil_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size_px)
        except OSError:
            continue
    return ImageFont.load_default()


def add_name_date_strip(bgr: np.ndarray, text: str) -> np.ndarray:
    """Overlay a clean white bottom strip with centered black Name / Date text (for Indian exams)."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return bgr

    h, w = bgr.shape[:2]
    work = bgr
    if w < 350:
        scale = 400.0 / max(1, w)
        work = cv2.resize(work, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LANCZOS4)
        h, w = work.shape[:2]

    strip_h = max(28, round(h * 0.145))
    rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    draw.rectangle([0, h - strip_h, w, h], fill=(255, 255, 255))
    draw.line([(0, h - strip_h), (w, h - strip_h)], fill=(210, 210, 210), width=max(1, h // 250))

    lines = [ln.strip() for ln in cleaned.split("|") if ln.strip()]
    display_text = "\n".join(lines[:2]) if len(lines) == 2 else cleaned

    font_size = max(11, round(strip_h * (0.42 if "\n" in display_text else 0.54)))
    font = _load_pil_font(font_size)
    while font_size > 9:
        bbox = draw.multiline_textbbox((0, 0), display_text, font=font, align="center")
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if tw <= w * 0.92 and th <= strip_h * 0.88:
            break
        font_size -= 1
        font = _load_pil_font(font_size)

    bbox = draw.multiline_textbbox((0, 0), display_text, font=font, align="center")
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (w - tw) / 2.0 - bbox[0]
    ty = (h - strip_h) + (strip_h - th) / 2.0 - bbox[1]
    draw.multiline_text((tx, ty), display_text, fill=(15, 15, 15), font=font, align="center")

    return cv2.cvtColor(np.asarray(pil_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)


def frame_passport_photo(
    bgr: np.ndarray,
    target_size: PhysicalSize | None = None,
    bg_mode: PassportBgMode = PassportBgMode.ORIGINAL,
    *,
    target_aspect: float | None = None,
    fit_mode: PhotoFitMode = PhotoFitMode.AUTO_FACE,
    zoom_factor: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    brightness: int = 0,
    contrast: float = 1.0,
    name_date_strip: str | None = None,
) -> PortraitResult:
    """Frame a photo using AUTO_FACE, FIT_WHOLE (no crop), or FILL_CENTER, with studio edits."""
    if target_aspect is None:
        target_aspect = target_size.aspect_ratio if target_size is not None else (35.0 / 45.0)

    pad_color = _BG_BGR_MAP.get(bg_mode, (255, 255, 255))
    if bg_mode == PassportBgMode.ORIGINAL:
        # Neutral clean white padding if zoomed out or fit_whole letterboxed
        pad_color = (255, 255, 255)

    face_obs = detect_primary_face(bgr)
    face_detected = face_obs is not None
    zoom = max(0.70, min(2.2, zoom_factor))

    # For FIT_WHOLE / FILL_CENTER with BG replacement, replace BG first so padded margins match seamlessly
    work_bgr = bgr
    if bg_mode != PassportBgMode.ORIGINAL and fit_mode in {PhotoFitMode.FIT_WHOLE, PhotoFitMode.FILL_CENTER}:
        replaced = _replace_background_rembg(work_bgr, pad_color)
        if replaced is None:
            replaced = _replace_background_grabcut(work_bgr, pad_color)
        work_bgr = replaced

    if fit_mode == PhotoFitMode.FIT_WHOLE:
        cropped = _fit_whole_aspect(
            work_bgr,
            target_aspect=target_aspect,
            pad_color=pad_color,
            zoom_factor=zoom,
            pan_x=pan_x,
            pan_y=pan_y,
        )
    elif fit_mode == PhotoFitMode.FILL_CENTER:
        cropped = _center_crop_aspect(
            work_bgr,
            target_aspect=target_aspect,
            zoom_factor=zoom,
            pan_x=pan_x,
            pan_y=pan_y,
            pad_color=pad_color,
        )
    elif face_obs is not None:
        h_img, w_img = bgr.shape[:2]
        fx, fy, fw, fh = face_obs.box
        eye_cx, eye_cy = face_obs.eye_center

        # Max aspect-matching rectangle inside the actual image (never invent fake white top bars!)
        if (w_img / max(1, h_img)) > target_aspect:
            max_crop_h = float(h_img)
            max_crop_w = max_crop_h * target_aspect
        else:
            max_crop_w = float(w_img)
            max_crop_h = max_crop_w / target_aspect

        # Biometric passport target: YuNet face box (brow-to-chin) ~ 44-48% of frame height
        # leaves clean ~12% hair headroom and ~22% shoulders at bottom.
        head_ratio = 0.42 if abs(target_aspect - 1.0) < 0.08 else 0.46
        ideal_h = max(float(fh) / head_ratio, float(fh) + 24.0)
        # Keep zoom=1.0 comfortable when image is already tightly framed around portrait
        base_h = min(max_crop_h, ideal_h)

        crop_h = max(24, min(round(max_crop_h), round(base_h / zoom)))
        crop_w = max(24, min(round(max_crop_w), round(crop_h * target_aspect)))
        crop_h = min(h_img, round(crop_w / target_aspect))

        # Place eye midpoint horizontally centered and ~42% down from top edge
        cx = eye_cx + pan_x * crop_w
        y_target = eye_cy - crop_h * 0.42 + pan_y * crop_h
        x0 = max(0, min(w_img - crop_w, round(cx - crop_w * 0.5)))
        y0 = max(0, min(h_img - crop_h, round(y_target)))
        cropped = bgr[y0 : y0 + crop_h, x0 : x0 + crop_w]
    else:
        cropped = _center_crop_aspect(
            bgr,
            target_aspect=target_aspect,
            zoom_factor=zoom,
            pan_x=pan_x,
            pan_y=pan_y,
            pad_color=pad_color,
        )

    if bg_mode != PassportBgMode.ORIGINAL and fit_mode == PhotoFitMode.AUTO_FACE:
        bg_color = _BG_BGR_MAP.get(bg_mode, (255, 255, 255))
        replaced = _replace_background_rembg(cropped, bg_color)
        if replaced is None:
            replaced = _replace_background_grabcut(cropped, bg_color)
        cropped = replaced

    cropped = apply_brightness_contrast(cropped, brightness=brightness, contrast=contrast)

    if name_date_strip:
        cropped = add_name_date_strip(cropped, name_date_strip)

    return PortraitResult(bgr=cropped, face_detected=face_detected)
