from __future__ import annotations

import io
import logging
import math
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from bot.models import AttireStyle, PassportBgMode

logger = logging.getLogger(__name__)

_REMBG_SESSIONS: dict[str, object] = {}
_REMBG_LOCK = threading.Lock()


def _select_rembg_model_name() -> str:
    """Prefer birefnet-portrait if already cached locally, else fast u2net_human_seg."""
    rembg_dir = Path.home() / ".rembg" / "models" / "birefnet-portrait"
    if rembg_dir.exists() and any(rembg_dir.glob("*.onnx")):
        return "birefnet-portrait"
    u2net_home = Path.home() / ".u2net"
    if (u2net_home / "birefnet-portrait.onnx").exists():
        return "birefnet-portrait"
    return "u2net_human_seg"


def _extract_matte_rembg(bgr: np.ndarray) -> np.ndarray | None:
    """Return float32 alpha matte in [0.0, 1.0] using rembg, or None if unavailable."""
    model_name = _select_rembg_model_name()
    try:
        from rembg import new_session, remove

        with _REMBG_LOCK:
            sess = _REMBG_SESSIONS.get(model_name)
            if sess is None:
                sess = new_session(model_name)
                _REMBG_SESSIONS[model_name] = sess

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        buf_in = io.BytesIO()
        Image.fromarray(rgb).save(buf_in, format="PNG")
        out_bytes = remove(buf_in.getvalue(), session=sess)
        rgba = Image.open(io.BytesIO(out_bytes)).convert("RGBA")
        alpha = np.asarray(rgba, dtype=np.uint8)[:, :, 3].astype(np.float32) / 255.0
        return alpha
    except Exception as exc:  # noqa: BLE001
        logger.debug("rembg matte extraction failed, falling back to GrabCut: %s", exc)
        return None


def _extract_matte_grabcut(bgr: np.ndarray) -> np.ndarray:
    """Fast offline GrabCut portrait alpha matte fallback."""
    h, w = bgr.shape[:2]
    scale = min(1.0, 240.0 / max(h, w))
    sw, sh = max(32, round(w * scale)), max(32, round(h * scale))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    # Guard against flat/zero-variance images where GrabCut's GMM & max-flow stall
    if float(np.std(small)) < 3.0:
        return np.ones((h, w), dtype=np.float32)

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
        cv2.grabCut(small, mask, None, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.ones((h, w), dtype=np.float32)

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    alpha = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(alpha, (9, 9), 0)


def extract_portrait_matte(bgr: np.ndarray, use_rembg: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Extract clean foreground BGR (fast color-spill decontamination) and soft alpha matte [0..1]."""
    alpha = _extract_matte_rembg(bgr) if use_rembg else None
    if alpha is None:
        alpha = _extract_matte_grabcut(bgr)

    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)

    # Fast C-accelerated foreground color decontamination (~2ms):
    # Bleed pure interior foreground colors (alpha >= 0.88) into semi-transparent hair/collar edges
    # so old background color spill does not create a halo on white/blue studio backdrops.
    sure_fg = (alpha >= 0.88).astype(np.float32)
    if float(sure_fg.sum()) >= 50.0:
        fg_f = bgr.astype(np.float32)
        k = max(9, (min(bgr.shape[:2]) // 40) | 1)
        num = cv2.GaussianBlur(fg_f * sure_fg[:, :, None], (k, k), 0)
        den = cv2.GaussianBlur(sure_fg, (k, k), 0)[:, :, None]
        est_fg = np.where(den > 1e-3, num / np.maximum(den, 1e-3), fg_f)
        edge_w = np.clip((0.90 - alpha) / 0.72, 0.0, 1.0)[:, :, None]
        fg_clean = np.clip(fg_f * (1.0 - edge_w) + est_fg * edge_w, 0, 255).astype(np.uint8)
    else:
        fg_clean = bgr.copy()

    return fg_clean, alpha


def harmonize_subject_for_studio(
    fg_bgr: np.ndarray,
    alpha: np.ndarray,
    face_box: tuple[int, int, int, int] | None,
    bg_mode: PassportBgMode,
) -> np.ndarray:
    """Match foreground lighting & white-balance cleanly to bright studio backdrop.

    Eliminates indoor yellow/dim cast and lifts facial shadows so the subject
    does not look pasted onto a pure white or studio blue background.
    """
    fg_mask = alpha > 0.30
    if int(fg_mask.sum()) < 200:
        return fg_bgr

    lab = cv2.cvtColor(fg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch, a_ch, b_ch = cv2.split(lab)

    # 1. Estimate face/subject luminance & indoor color cast
    if face_box is not None:
        fx, fy, fw, fh = face_box
        h, w = fg_bgr.shape[:2]
        x0, y0 = max(0, fx), max(0, fy)
        x1, y1 = min(w, fx + fw), min(h, fy + fh)
        face_l = l_ch[y0:y1, x0:x1]
        face_b = b_ch[y0:y1, x0:x1]
        face_a = a_ch[y0:y1, x0:x1]
        l_med = float(np.median(face_l)) if face_l.size else float(np.median(l_ch[fg_mask]))
        b_med = float(np.median(face_b)) if face_b.size else float(np.median(b_ch[fg_mask]))
        a_med = float(np.median(face_a)) if face_a.size else float(np.median(a_ch[fg_mask]))
    else:
        l_med = float(np.median(l_ch[fg_mask]))
        b_med = float(np.median(b_ch[fg_mask]))
        a_med = float(np.median(a_ch[fg_mask]))

    # 2. Gentle daylight white-balance shift (preserve healthy skin warmth ~138-140 in Lab B)
    # Only cool down strong indoor yellow/orange bulb casts (b_med > 144) or strong green/red cast
    target_b_ceiling = 140.0 if bg_mode == PassportBgMode.WHITE else 142.0
    if b_med > target_b_ceiling:
        shift_b = min(13.0, (b_med - target_b_ceiling) * 0.55)
        b_ch = np.clip(b_ch - shift_b, 0.0, 255.0)
    elif b_med < 123.0:
        # Counteract overly cool/blue indoor shade
        shift_b = min(8.0, (125.0 - b_med) * 0.45)
        b_ch = np.clip(b_ch + shift_b, 0.0, 255.0)

    if abs(a_med - 134.0) > 8.0:
        shift_a = float(np.clip((a_med - 134.0) * 0.35, -5.0, 5.0))
        a_ch = np.clip(a_ch - shift_a, 0.0, 255.0)

    # 3. Studio Softbox Fill-Light (lift dim shadows toward studio target L ~ 162)
    target_l = 164.0 if bg_mode == PassportBgMode.WHITE else 158.0
    if l_med < target_l - 8.0:
        # Smooth shadow-weighted boost: lifts dark/midtone face pixels more than highlights
        ratio = min(1.38, target_l / max(60.0, l_med))
        gamma = max(0.74, 1.0 / math.sqrt(ratio))
        l_norm = np.clip(l_ch / 255.0, 0.0, 1.0)
        l_lifted = (l_norm ** gamma) * 255.0
        l_ch = np.clip(0.75 * l_lifted + 0.25 * l_ch, 0.0, 255.0)
    elif l_med > 205.0:
        # Slightly recover overexposed bright face highlights against white bg
        l_ch = np.clip(l_ch * 0.94, 0.0, 255.0)

    # 4. Subtle studio micro-contrast on L channel
    l_u8 = np.clip(l_ch, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.25, tileGridSize=(8, 8)).apply(l_u8).astype(np.float32)
    l_final = np.clip(0.22 * clahe + 0.78 * l_ch, 0, 255).astype(np.uint8)

    merged = cv2.merge([l_final, np.clip(a_ch, 0, 255).astype(np.uint8), np.clip(b_ch, 0, 255).astype(np.uint8)])
    harmonized = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    # Gentle edge-preserving skin polish (subtle, preserves hair & eyes)
    polished = cv2.bilateralFilter(harmonized, d=5, sigmaColor=14, sigmaSpace=14)
    return cv2.addWeighted(harmonized, 0.65, polished, 0.35, 0)


def composite_onto_studio_bg(
    fg_bgr: np.ndarray,
    alpha: np.ndarray,
    bg_bgr: tuple[int, int, int],
) -> np.ndarray:
    """Composite foreground onto studio backdrop with soft ambient edge light-wrap."""
    alpha_soft = cv2.GaussianBlur(alpha, (3, 3), 0)
    alpha_3 = alpha_soft[:, :, None]

    # Subtle ambient light wrap on outer 1-2px semi-transparent edge so cutout feels naturally lit
    edge_band = np.clip((0.78 - alpha_soft) * (alpha_soft > 0.08), 0.0, 0.14)[:, :, None]
    fg_f = fg_bgr.astype(np.float32)
    bg_f = np.full_like(fg_f, bg_bgr, dtype=np.float32)
    fg_wrapped = fg_f * (1.0 - edge_band) + bg_f * edge_band

    comp = fg_wrapped * alpha_3 + bg_f * (1.0 - alpha_3)
    return np.clip(comp, 0, 255).astype(np.uint8)


def align_head_and_shoulders(
    bgr: np.ndarray,
    alpha: np.ndarray | None,
    face_box: tuple[int, int, int, int] | None,
    eye_roll_deg: float = 0.0,
    eye_center: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Level head roll using eye landmarks and gently level uneven shoulders below the neck."""
    h, w = bgr.shape[:2]
    out_bgr = bgr
    out_alpha = alpha

    # Step 1: Eye-line roll correction (keep natural <= 12 deg)
    if eye_center is not None and 1.0 <= abs(eye_roll_deg) <= 16.0:
        corr_deg = float(np.clip(eye_roll_deg, -12.0, 12.0))
        rot_m = cv2.getRotationMatrix2D(eye_center, corr_deg, 1.0)
        out_bgr = cv2.warpAffine(
            out_bgr,
            rot_m,
            (w, h),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if out_alpha is not None:
            out_alpha = cv2.warpAffine(
                out_alpha,
                rot_m,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )

    # Step 2: Symmetric shoulder leveling below the neck using foreground alpha contour
    if out_alpha is None or face_box is None:
        return out_bgr, out_alpha

    fx, fy, fw, fh = face_box
    face_cx = fx + fw * 0.5
    y_neck = int(round(fy + fh * 1.15))
    y_scan_end = min(h - 2, int(round(fy + fh * 2.35)))
    if y_scan_end - y_neck < max(18, round(fh * 0.30)):
        return out_bgr, out_alpha

    fg_bin = out_alpha > 0.50

    def _shoulder_top_y(x_start: int, x_end: int) -> float | None:
        xs = max(0, min(w - 1, x_start))
        xe = max(xs + 1, min(w, x_end))
        if xe - xs < 4:
            return None
        tops: list[int] = []
        for x in range(xs, xe):
            col = fg_bin[y_neck:y_scan_end, x]
            hits = np.flatnonzero(col)
            if hits.size > 0:
                tops.append(y_neck + int(hits[0]))
        if len(tops) < max(4, (xe - xs) // 3):
            return None
        return float(np.median(tops))

    y_left = _shoulder_top_y(round(face_cx - fw * 1.35), round(face_cx - fw * 0.55))
    y_right = _shoulder_top_y(round(face_cx + fw * 0.55), round(face_cx + fw * 1.35))

    if y_left is None or y_right is None:
        return out_bgr, out_alpha

    diff = abs(y_left - y_right)
    # Only correct meaningful shoulder tilt (4px to 35% of face height)
    if diff < 4.0 or diff > fh * 0.38:
        return out_bgr, out_alpha

    y_mid = 0.5 * (y_left + y_right)
    max_shift = fh * 0.16
    dy_left = float(np.clip(y_mid - y_left, -max_shift, max_shift))
    dy_right = float(np.clip(y_mid - y_right, -max_shift, max_shift))

    # Build smooth C1 displacement field: 0 above y_neck, ramping smoothly onto left/right shoulders
    y_coords = np.arange(h, dtype=np.float32)[:, None]
    x_coords = np.arange(w, dtype=np.float32)[None, :]

    ramp_span = max(12.0, float(fh) * 0.45)
    t_y = np.clip((y_coords - float(y_neck)) / ramp_span, 0.0, 1.0)
    w_y = t_y * t_y * (3.0 - 2.0 * t_y)  # Smoothstep: 0 at neck, 1 at shoulders

    shoulder_span = max(20.0, float(fw) * 1.05)
    t_left = np.clip((face_cx - float(fw) * 0.25 - x_coords) / shoulder_span, 0.0, 1.0)
    w_left = t_left * t_left * (3.0 - 2.0 * t_left)

    t_right = np.clip((x_coords - (face_cx + float(fw) * 0.25)) / shoulder_span, 0.0, 1.0)
    w_right = t_right * t_right * (3.0 - 2.0 * t_right)

    # Note: in cv2.remap, dest(x,y) samples src(x, y - disp_y) to shift pixels downward/upward by +disp_y
    disp_y = w_y * (w_left * dy_left + w_right * dy_right)
    map_x = np.broadcast_to(x_coords, (h, w)).astype(np.float32)
    map_y = np.clip(y_coords - disp_y, 0.0, h - 1.0).astype(np.float32)

    warped_bgr = cv2.remap(
        out_bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_alpha = cv2.remap(
        out_alpha,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return warped_bgr, np.clip(warped_alpha, 0.0, 1.0).astype(np.float32)


def _render_attire_template(style: AttireStyle, width: int, height: int) -> np.ndarray:
    """Procedurally render a crisp, high-res RGBA formal attire overlay (blazer/shirt/tie)."""
    pil = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pil)

    cx = width // 2
    neck_top = round(height * 0.04)
    collar_bot = round(height * 0.34)
    shoulder_y = round(height * 0.16)

    if style == AttireStyle.WHITE_SHIRT:
        shirt_col = (244, 247, 252, 255)
        shade_col = (212, 220, 232, 255)
        seam_col = (182, 192, 208, 255)
        # Main torso & shoulders
        draw.polygon(
            [
                (round(width * 0.36), neck_top),
                (round(width * 0.64), neck_top),
                (round(width * 0.96), shoulder_y + round(height * 0.16)),
                (width, height),
                (0, height),
                (round(width * 0.04), shoulder_y + round(height * 0.16)),
            ],
            fill=shirt_col,
        )
        # Cutout clean V-neck skin opening at top center
        draw.polygon(
            [
                (round(width * 0.37), 0),
                (round(width * 0.63), 0),
                (cx, round(height * 0.24)),
            ],
            fill=(0, 0, 0, 0),
        )
        # Collar flaps
        draw.polygon(
            [
                (round(width * 0.35), neck_top),
                (cx - 2, round(height * 0.24)),
                (round(width * 0.32), round(height * 0.29)),
                (round(width * 0.28), round(height * 0.14)),
            ],
            fill=shade_col,
            outline=seam_col,
        )
        draw.polygon(
            [
                (round(width * 0.65), neck_top),
                (cx + 2, round(height * 0.24)),
                (round(width * 0.68), round(height * 0.29)),
                (round(width * 0.72), round(height * 0.14)),
            ],
            fill=shade_col,
            outline=seam_col,
        )
        # Center placket
        draw.line([(cx, round(height * 0.24)), (cx, height)], fill=seam_col, width=max(2, width // 180))
        return np.asarray(pil, dtype=np.uint8)

    # Blazer styles (BLACK_BLAZER / NAVY_BLAZER)
    is_navy = style == AttireStyle.NAVY_BLAZER
    coat_col = (26, 42, 74, 255) if is_navy else (32, 34, 38, 255)
    lapel_col = (18, 30, 56, 255) if is_navy else (22, 24, 28, 255)
    lapel_edge = (52, 72, 110, 255) if is_navy else (62, 65, 72, 255)
    tie_col = (140, 32, 42, 255) if is_navy else (38, 62, 108, 255)

    # Coat body
    draw.polygon(
        [
            (round(width * 0.34), neck_top),
            (round(width * 0.66), neck_top),
            (round(width * 0.97), shoulder_y + round(height * 0.18)),
            (width, height),
            (0, height),
            (round(width * 0.03), shoulder_y + round(height * 0.18)),
        ],
        fill=coat_col,
    )
    # Inner white dress shirt V
    draw.polygon(
        [
            (round(width * 0.37), neck_top),
            (round(width * 0.63), neck_top),
            (cx, round(height * 0.68)),
        ],
        fill=(245, 248, 252, 255),
    )
    # Neck opening at top
    draw.polygon(
        [
            (round(width * 0.38), 0),
            (round(width * 0.62), 0),
            (cx, round(height * 0.18)),
        ],
        fill=(0, 0, 0, 0),
    )
    # Tie knot & blade
    draw.polygon(
        [
            (cx - round(width * 0.045), round(height * 0.14)),
            (cx + round(width * 0.045), round(height * 0.14)),
            (cx + round(width * 0.025), round(height * 0.25)),
            (cx - round(width * 0.025), round(height * 0.25)),
        ],
        fill=tie_col,
    )
    draw.polygon(
        [
            (cx - round(width * 0.025), round(height * 0.24)),
            (cx + round(width * 0.025), round(height * 0.24)),
            (cx + round(width * 0.055), round(height * 0.65)),
            (cx, round(height * 0.72)),
            (cx - round(width * 0.055), round(height * 0.65)),
        ],
        fill=tie_col,
    )
    # Shirt collars
    draw.polygon(
        [
            (round(width * 0.36), neck_top),
            (cx - 2, round(height * 0.19)),
            (round(width * 0.34), round(height * 0.25)),
        ],
        fill=(228, 234, 242, 255),
    )
    draw.polygon(
        [
            (round(width * 0.64), neck_top),
            (cx + 2, round(height * 0.19)),
            (round(width * 0.66), round(height * 0.25)),
        ],
        fill=(228, 234, 242, 255),
    )
    # Blazer lapels
    draw.polygon(
        [
            (round(width * 0.34), neck_top),
            (round(width * 0.24), round(height * 0.38)),
            (round(width * 0.31), round(height * 0.42)),
            (cx, round(height * 0.68)),
        ],
        fill=lapel_col,
        outline=lapel_edge,
    )
    draw.polygon(
        [
            (round(width * 0.66), neck_top),
            (round(width * 0.76), round(height * 0.38)),
            (round(width * 0.69), round(height * 0.42)),
            (cx, round(height * 0.68)),
        ],
        fill=lapel_col,
        outline=lapel_edge,
    )
    return np.asarray(pil, dtype=np.uint8)


def overlay_formal_attire(
    bgr: np.ndarray,
    face_box: tuple[int, int, int, int] | None,
    attire_style: AttireStyle,
) -> np.ndarray:
    """Blend a clean formal blazer/shirt template over shoulders below the chin/neck."""
    if attire_style == AttireStyle.NONE or face_box is None:
        return bgr

    h, w = bgr.shape[:2]
    fx, fy, fw, fh = face_box
    face_cx = fx + fw * 0.5
    # Collar starts cleanly at mid-neck below chin
    y_start = int(round(fy + fh * 1.12))
    if y_start >= h - 10:
        return bgr

    suit_w = max(80, round(fw * 3.15))
    suit_h = max(40, h - y_start + round(fh * 0.15))
    rgba = _render_attire_template(attire_style, suit_w, suit_h)

    suit_bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32)
    suit_a = cv2.GaussianBlur(rgba[:, :, 3].astype(np.float32) / 255.0, (3, 3), 0)[:, :, None]

    # Align horizontally to face_cx
    dst_x0 = round(face_cx - suit_w * 0.5)
    dst_y0 = y_start

    src_x0 = max(0, -dst_x0)
    src_y0 = max(0, -dst_y0)
    dx0 = max(0, dst_x0)
    dy0 = max(0, dst_y0)
    dx1 = min(w, dst_x0 + suit_w)
    dy1 = min(h, dst_y0 + suit_h)

    copy_w = dx1 - dx0
    copy_h = dy1 - dy0
    if copy_w <= 0 or copy_h <= 0:
        return bgr

    sx1 = src_x0 + copy_w
    sy1 = src_y0 + copy_h

    out = bgr.astype(np.float32)
    roi = out[dy0:dy1, dx0:dx1]
    s_roi = suit_bgr[src_y0:sy1, src_x0:sx1]
    a_roi = suit_a[src_y0:sy1, src_x0:sx1]
    out[dy0:dy1, dx0:dx1] = s_roi * a_roi + roi * (1.0 - a_roi)
    return np.clip(out, 0, 255).astype(np.uint8)
