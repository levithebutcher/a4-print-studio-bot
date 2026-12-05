from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bot.config import PhysicalSize
from bot.models import AttireStyle, PassportBgMode, PhotoFitMode
from bot.vision.studio import (
    align_head_and_shoulders,
    composite_onto_studio_bg,
    extract_portrait_matte,
    harmonize_subject_for_studio,
    overlay_formal_attire,
)

logger = logging.getLogger(__name__)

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
    eye_roll_deg: float = 0.0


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
    """Detect primary frontal face, eye midpoint, and eye roll angle using OpenCV YuNet CNN."""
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

    best = max(faces, key=lambda f: float(f[2]) * float(f[3]) * (0.5 + float(f[14])))
    bx, by, bw, bh = float(best[0]) / scale, float(best[1]) / scale, float(best[2]) / scale, float(best[3]) / scale
    rx, ry = float(best[4]) / scale, float(best[5]) / scale
    lx, ly = float(best[6]) / scale, float(best[7]) / scale

    eye_cx = (rx + lx) * 0.5
    eye_cy = (ry + ly) * 0.5

    # Ensure dx > 0 left-to-right in image coordinates to compute roll angle cleanly
    if lx < rx:
        dx, dy = rx - lx, ry - ly
    else:
        dx, dy = lx - rx, ly - ry
    roll_deg = math.degrees(math.atan2(dy, max(1.0, dx)))

    return FaceObservation(
        box=(round(bx), round(by), max(1, round(bw)), max(1, round(bh))),
        eye_center=(eye_cx, eye_cy),
        eye_roll_deg=roll_deg,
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
        border_val = pad_color if bgr.ndim == 3 else float(pad_color[0])
        bgr = cv2.copyMakeBorder(
            bgr,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=border_val,
        )
        x0 += pad_left
        x1 += pad_left
        y0 += pad_top
        y1 += pad_top

    return bgr[y0:y1, x0:x1]


def _compute_crop_rect(
    w_img: int,
    h_img: int,
    target_aspect: float,
    fit_mode: PhotoFitMode,
    face_obs: FaceObservation | None,
    zoom_factor: float,
    pan_x: float,
    pan_y: float,
) -> tuple[int, int, int, int, bool]:
    """Compute crop box (x0, y0, x1, y1, allow_pad) cleanly."""
    zoom = max(0.70, min(2.2, zoom_factor))
    cur_aspect = w_img / max(1, h_img)

    if fit_mode == PhotoFitMode.FIT_WHOLE:
        if cur_aspect >= target_aspect:
            base_w = float(w_img)
            base_h = base_w / target_aspect
        else:
            base_h = float(h_img)
            base_w = base_h * target_aspect
        crop_w = max(20, round(base_w / zoom))
        crop_h = max(20, round(base_h / zoom))
        cx = w_img * 0.5 + pan_x * crop_w
        cy = h_img * 0.5 + pan_y * crop_h
        x0 = round(cx - crop_w * 0.5)
        y0 = round(cy - crop_h * 0.5)
        return x0, y0, x0 + crop_w, y0 + crop_h, True

    if cur_aspect > target_aspect:
        max_crop_h = float(h_img)
        max_crop_w = max_crop_h * target_aspect
    else:
        max_crop_w = float(w_img)
        max_crop_h = max_crop_w / target_aspect

    if fit_mode == PhotoFitMode.AUTO_FACE and face_obs is not None:
        fx, fy, fw, fh = face_obs.box
        eye_cx, eye_cy = face_obs.eye_center
        # YuNet box covers brow-to-chin (~72% of full head); 0.34-0.36 includes full hair + both shoulders
        head_ratio = 0.32 if abs(target_aspect - 1.0) < 0.08 else 0.35
        ideal_h = max(float(fh) / head_ratio, float(fh) + 28.0)
        base_h = min(max_crop_h, ideal_h)

        crop_h = max(24, min(round(max_crop_h), round(base_h / max(1.0, zoom))))
        crop_w = max(24, min(round(max_crop_w), round(crop_h * target_aspect)))
        crop_h = min(h_img, round(crop_w / target_aspect))

        cx = eye_cx + pan_x * crop_w
        y_target = eye_cy - crop_h * 0.38 + pan_y * crop_h
        x0 = max(0, min(w_img - crop_w, round(cx - crop_w * 0.5)))
        y0 = max(0, min(h_img - crop_h, round(y_target)))
        return x0, y0, x0 + crop_w, y0 + crop_h, False

    # FILL_CENTER or no face detected
    z_cover = max(1.0, zoom)
    crop_w = max(20, min(w_img, round(max_crop_w / z_cover)))
    crop_h = max(20, min(h_img, round(max_crop_h / z_cover)))
    cx = w_img * 0.5 + pan_x * crop_w
    cy = h_img * 0.48 + pan_y * crop_h
    x0 = max(0, min(w_img - crop_w, round(cx - crop_w * 0.5)))
    y0 = max(0, min(h_img - crop_h, round(cy - crop_h * 0.5)))
    return x0, y0, x0 + crop_w, y0 + crop_h, False


def _replace_background_rembg(bgr: np.ndarray, bg_bgr: tuple[int, int, int]) -> np.ndarray | None:
    """Backward-compatible wrapper for testing & legacy callers."""
    from bot.vision.studio import _extract_matte_rembg

    alpha = _extract_matte_rembg(bgr)
    if alpha is None:
        return None
    return composite_onto_studio_bg(bgr, alpha, bg_bgr)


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
    studio_enhance: bool = False,
    align_pose: bool = False,
    attire_style: AttireStyle = AttireStyle.NONE,
    zoom_factor: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    brightness: int = 0,
    contrast: float = 1.0,
    name_date_strip: str | None = None,
) -> PortraitResult:
    """Full studio portrait pipeline: align head/shoulders, matte & decontaminate, harmonize lighting, frame, and attire."""
    if target_aspect is None:
        target_aspect = target_size.aspect_ratio if target_size is not None else (35.0 / 45.0)

    face_obs = detect_primary_face(bgr)
    face_detected = face_obs is not None

    # Pre-crop a generous upper-body ROI around the primary person before running matting
    # when a face is detected in a wide/full-body/crowded photo, giving 4-5x sharper hair/shoulder edges.
    work_input = bgr
    if face_obs is not None and fit_mode == PhotoFitMode.AUTO_FACE:
        h_full, w_full = bgr.shape[:2]
        fx, fy, fw, fh = face_obs.box
        if w_full > fw * 4.5 or h_full > fh * 5.0:
            roi_h = min(h_full, round(fh * 4.2))
            roi_w = min(w_full, round(roi_h * max(1.15, target_aspect * 1.45)))
            rx0 = max(0, min(w_full - roi_w, round((fx + fw * 0.5) - roi_w * 0.5)))
            ry0 = max(0, min(h_full - roi_h, round(fy - fh * 1.15)))
            work_input = bgr[ry0 : ry0 + roi_h, rx0 : rx0 + roi_w]
            new_obs = detect_primary_face(work_input)
            if new_obs is not None:
                face_obs = new_obs

    need_matte = (bg_mode != PassportBgMode.ORIGINAL) or (align_pose and face_detected)
    fg_bgr = work_input
    alpha: np.ndarray | None = None

    if need_matte:
        fg_bgr, alpha = extract_portrait_matte(
            work_input,
            use_rembg=True,
            decontaminate=(bg_mode != PassportBgMode.ORIGINAL),
        )

    # 1. Eye-roll & symmetric shoulder leveling
    if align_pose and face_obs is not None:
        fg_bgr, alpha = align_head_and_shoulders(
            fg_bgr,
            alpha,
            face_box=face_obs.box,
            eye_roll_deg=face_obs.eye_roll_deg,
            eye_center=face_obs.eye_center,
        )
        new_obs = detect_primary_face(fg_bgr)
        if new_obs is not None:
            face_obs = new_obs

    # 2. Studio lighting & white-balance harmonization ONLY when replacing background
    # (keeps BG=Original crisp and unaltered)
    if studio_enhance and bg_mode != PassportBgMode.ORIGINAL:
        eff_alpha = alpha if alpha is not None else np.ones(fg_bgr.shape[:2], dtype=np.float32)
        fg_bgr = harmonize_subject_for_studio(
            fg_bgr,
            eff_alpha,
            face_box=face_obs.box if face_obs else None,
            bg_mode=bg_mode,
        )

    # 3. Compute framing crop box
    h_img, w_img = fg_bgr.shape[:2]
    x0, y0, x1, y1, allow_pad = _compute_crop_rect(
        w_img,
        h_img,
        target_aspect=target_aspect,
        fit_mode=fit_mode,
        face_obs=face_obs,
        zoom_factor=zoom_factor,
        pan_x=pan_x,
        pan_y=pan_y,
    )

    pad_color = _BG_BGR_MAP.get(bg_mode, (255, 255, 255))
    if allow_pad:
        cropped_fg = _crop_with_padding(fg_bgr, x0, y0, x1, y1, pad_color=pad_color)
        cropped_alpha = (
            _crop_with_padding(alpha, x0, y0, x1, y1, pad_color=(0, 0, 0))
            if alpha is not None
            else None
        )
    else:
        cropped_fg = fg_bgr[y0:y1, x0:x1]
        cropped_alpha = alpha[y0:y1, x0:x1] if alpha is not None else None

    # Compute local face_box inside cropped frame for optional attire overlay
    local_face_box: tuple[int, int, int, int] | None = None
    if face_obs is not None:
        fx, fy, fw, fh = face_obs.box
        local_face_box = (fx - x0, fy - y0, fw, fh)

    # 4. Composite onto chosen studio background (or keep original)
    if bg_mode != PassportBgMode.ORIGINAL and cropped_alpha is not None:
        out_bgr = composite_onto_studio_bg(cropped_fg, cropped_alpha, pad_color)
    else:
        out_bgr = cropped_fg

    # 5. Optional formal attire overlay (blazer/shirt)
    if attire_style != AttireStyle.NONE and local_face_box is not None:
        out_bgr = overlay_formal_attire(out_bgr, local_face_box, attire_style)

    # 6. User manual brightness/contrast & Name/Date strip
    out_bgr = apply_brightness_contrast(out_bgr, brightness=brightness, contrast=contrast)
    if name_date_strip:
        out_bgr = add_name_date_strip(out_bgr, name_date_strip)

    return PortraitResult(bgr=out_bgr, face_detected=face_detected)
