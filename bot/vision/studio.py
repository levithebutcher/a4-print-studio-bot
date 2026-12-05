from __future__ import annotations

import io
import logging
import math
import threading

import cv2
import numpy as np
from PIL import Image, ImageDraw

from bot.models import AttireStyle, PassportBgMode

logger = logging.getLogger(__name__)

_REMBG_SESSIONS: dict[str, object] = {}
_REMBG_LOCK = threading.Lock()


def _select_rembg_model_name() -> str:
    """Use fast, low-RAM human portrait segmentation (avoids heavy BiRefNet RAM spikes)."""
    return "u2net_human_seg"


def _extract_matte_rembg(bgr: np.ndarray) -> np.ndarray | None:
    """Return float32 alpha matte in [0.0, 1.0] using lightweight u2net_human_seg, or None."""
    model_name = _select_rembg_model_name()
    orig_h, orig_w = bgr.shape[:2]
    try:
        from rembg import new_session, remove

        with _REMBG_LOCK:
            sess = _REMBG_SESSIONS.get(model_name)
            if sess is None:
                sess = new_session(model_name)
                _REMBG_SESSIONS[model_name] = sess

        # Cap input size before segmentation so CPU time & RAM stay tiny (~3x-5x faster)
        max_side = max(orig_h, orig_w)
        if max_side > 640:
            scale = 640.0 / max_side
            work_bgr = cv2.resize(
                bgr,
                (max(64, round(orig_w * scale)), max(64, round(orig_h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            work_bgr = bgr

        rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)
        buf_in = io.BytesIO()
        Image.fromarray(rgb).save(buf_in, format="PNG")
        out_bytes = remove(buf_in.getvalue(), session=sess)
        rgba = Image.open(io.BytesIO(out_bytes)).convert("RGBA")
        alpha = np.asarray(rgba, dtype=np.uint8)[:, :, 3].astype(np.float32) / 255.0
        if alpha.shape != (orig_h, orig_w):
            alpha = cv2.resize(alpha, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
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


def _refine_alpha_edge(alpha: np.ndarray) -> np.ndarray:
    """Smooth segmentation edges, drop stray background fragments, and trim outer halo."""
    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    h, w = alpha.shape
    k = max(3, (min(h, w) // 180) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bin_mask = (alpha > 0.50).astype(np.uint8) * 255
    cleaned = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Keep the dominant central portrait component to drop unrelated side/background fragments
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats((cleaned > 0).astype(np.uint8))
    if num_labels > 2:
        cx, cy = w * 0.5, h * 0.52
        best_lbl = 1
        best_score = -1.0
        for lbl in range(1, num_labels):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            dx = (centroids[lbl][0] - cx) / max(1.0, w)
            dy = (centroids[lbl][1] - cy) / max(1.0, h)
            dist_penalty = 1.0 + 3.0 * (dx * dx + dy * dy)
            score = area / dist_penalty
            if score > best_score:
                best_score = score
                best_lbl = lbl
        keep_mask = (labels == best_lbl).astype(np.float32)
        cleaned = (keep_mask * 255).astype(np.uint8)
        alpha = alpha * cv2.dilate(keep_mask, kernel, iterations=2)

    # Trim 1px outer rim where dark background often clings, then soft-feather cleanly
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    trimmed = cv2.erode(cleaned, erode_k, iterations=1)
    soft = cv2.GaussianBlur(trimmed.astype(np.float32) / 255.0, (5, 5), 0.9)
    alpha_tight = cv2.erode(alpha, erode_k, iterations=1)
    refined = 0.50 * alpha_tight + 0.50 * soft
    refined = np.where(refined < 0.08, 0.0, refined)
    refined = np.where(refined > 0.94, 1.0, refined)
    return np.clip(refined, 0.0, 1.0).astype(np.float32)


def extract_portrait_matte(
    bgr: np.ndarray,
    use_rembg: bool = True,
    decontaminate: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract soft alpha matte [0..1] and (optionally) edge-decontaminated foreground BGR."""
    alpha = _extract_matte_rembg(bgr) if use_rembg else None
    if alpha is None:
        alpha = _extract_matte_grabcut(bgr)

    alpha = _refine_alpha_edge(alpha)

    if not decontaminate:
        return bgr, alpha

    # Erode sure_fg by 2px so color estimation NEVER samples dark outer background rim
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sure_fg = cv2.erode((alpha >= 0.90).astype(np.float32), erode_k, iterations=1)
    if float(sure_fg.sum()) >= 50.0:
        fg_f = bgr.astype(np.float32)
        k = max(7, (min(bgr.shape[:2]) // 45) | 1)
        num = cv2.GaussianBlur(fg_f * sure_fg[:, :, None], (k, k), 0)
        den = cv2.GaussianBlur(sure_fg, (k, k), 0)[:, :, None]
        est_fg = np.where(den > 1e-3, num / np.maximum(den, 1e-3), fg_f)
        in_edge = ((alpha > 0.06) & (alpha < 0.90)).astype(np.float32)
        edge_w = (np.clip((0.90 - alpha) / 0.65, 0.0, 1.0) * in_edge)[:, :, None]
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

    # 4. Crisp natural studio look without waxy skin blurring
    merged = cv2.merge([np.clip(l_ch, 0, 255).astype(np.uint8), np.clip(a_ch, 0, 255).astype(np.uint8), np.clip(b_ch, 0, 255).astype(np.uint8)])
    harmonized = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return harmonized


def composite_onto_studio_bg(
    fg_bgr: np.ndarray,
    alpha: np.ndarray,
    bg_bgr: tuple[int, int, int],
) -> np.ndarray:
    """Composite foreground onto studio backdrop cleanly without glowing halos."""
    alpha_soft = cv2.GaussianBlur(alpha, (3, 3), 0.7)
    alpha_3 = alpha_soft[:, :, None]

    fg_f = fg_bgr.astype(np.float32)
    bg_f = np.full_like(fg_f, bg_bgr, dtype=np.float32)
    comp = fg_f * alpha_3 + bg_f * (1.0 - alpha_3)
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
    """Render a 3x supersampled anti-aliased RGBA formal attire overlay (blazer/shirt/tie)."""
    ss = 3
    w, h = width * ss, height * ss
    pil = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pil)

    cx = w // 2
    neck_top = round(h * 0.04)
    shoulder_y = round(h * 0.14)

    if style == AttireStyle.WHITE_SHIRT:
        shirt_col = (244, 247, 252, 255)
        shade_col = (214, 222, 234, 255)
        seam_col = (182, 192, 208, 255)
        draw.polygon(
            [
                (round(w * 0.34), neck_top),
                (round(w * 0.66), neck_top),
                (round(w * 0.96), shoulder_y + round(h * 0.14)),
                (w, h),
                (0, h),
                (round(w * 0.04), shoulder_y + round(h * 0.14)),
            ],
            fill=shirt_col,
        )
        draw.polygon(
            [
                (round(w * 0.36), 0),
                (round(w * 0.64), 0),
                (cx, round(h * 0.25)),
            ],
            fill=(0, 0, 0, 0),
        )
        draw.polygon(
            [
                (round(w * 0.34), neck_top),
                (cx - 4, round(h * 0.25)),
                (round(w * 0.30), round(h * 0.30)),
                (round(w * 0.26), round(h * 0.13)),
            ],
            fill=shade_col,
            outline=seam_col,
        )
        draw.polygon(
            [
                (round(w * 0.66), neck_top),
                (cx + 4, round(h * 0.25)),
                (round(w * 0.70), round(h * 0.30)),
                (round(w * 0.74), round(h * 0.13)),
            ],
            fill=shade_col,
            outline=seam_col,
        )
        draw.line([(cx, round(h * 0.25)), (cx, h)], fill=seam_col, width=max(2, w // 180))
    else:
        is_navy = style == AttireStyle.NAVY_BLAZER
        coat_col = (26, 42, 74, 255) if is_navy else (30, 32, 36, 255)
        lapel_col = (18, 30, 56, 255) if is_navy else (20, 22, 26, 255)
        lapel_edge = (52, 72, 110, 255) if is_navy else (62, 65, 72, 255)
        tie_col = (140, 32, 42, 255) if is_navy else (36, 62, 112, 255)

        draw.polygon(
            [
                (round(w * 0.32), neck_top),
                (round(w * 0.68), neck_top),
                (round(w * 0.97), shoulder_y + round(h * 0.16)),
                (w, h),
                (0, h),
                (round(w * 0.03), shoulder_y + round(h * 0.16)),
            ],
            fill=coat_col,
        )
        draw.polygon(
            [
                (round(w * 0.35), neck_top),
                (round(w * 0.65), neck_top),
                (cx, round(h * 0.72)),
            ],
            fill=(245, 248, 252, 255),
        )
        # Curved neck cutout so skin connects naturally into shirt collar
        draw.pieslice(
            [round(w * 0.37), -round(h * 0.16), round(w * 0.63), round(h * 0.18)],
            start=0,
            end=180,
            fill=(0, 0, 0, 0),
        )
        draw.polygon(
            [
                (cx - round(w * 0.042), round(h * 0.15)),
                (cx + round(w * 0.042), round(h * 0.15)),
                (cx + round(w * 0.024), round(h * 0.27)),
                (cx - round(w * 0.024), round(h * 0.27)),
            ],
            fill=tie_col,
        )
        draw.polygon(
            [
                (cx - round(w * 0.024), round(h * 0.26)),
                (cx + round(w * 0.024), round(h * 0.26)),
                (cx + round(w * 0.052), round(h * 0.68)),
                (cx, round(h * 0.75)),
                (cx - round(w * 0.052), round(h * 0.68)),
            ],
            fill=tie_col,
        )
        draw.polygon(
            [
                (round(w * 0.35), neck_top),
                (cx - round(w * 0.025), round(h * 0.18)),
                (round(w * 0.33), round(h * 0.27)),
            ],
            fill=(228, 234, 242, 255),
        )
        draw.polygon(
            [
                (round(w * 0.65), neck_top),
                (cx + round(w * 0.025), round(h * 0.18)),
                (round(w * 0.67), round(h * 0.27)),
            ],
            fill=(228, 234, 242, 255),
        )
        draw.polygon(
            [
                (round(w * 0.33), neck_top),
                (round(w * 0.23), round(h * 0.38)),
                (round(w * 0.30), round(h * 0.42)),
                (cx, round(h * 0.74)),
            ],
            fill=lapel_col,
            outline=lapel_edge,
        )
        draw.polygon(
            [
                (round(w * 0.67), neck_top),
                (round(w * 0.77), round(h * 0.38)),
                (round(w * 0.70), round(h * 0.42)),
                (cx, round(h * 0.74)),
            ],
            fill=lapel_col,
            outline=lapel_edge,
        )

    pil_small = pil.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(pil_small, dtype=np.uint8)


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
    y_start = int(round(fy + fh * 1.10))
    if y_start >= h - 10:
        return bgr

    suit_w = max(80, round(fw * 3.35))
    suit_h = max(40, h - y_start + round(fh * 0.18))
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
