from __future__ import annotations

import hashlib
import logging
import math
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from bot.models import AttireStyle, PassportBgMode

logger = logging.getLogger(__name__)

_HUMAN_SEG_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_human_seg.onnx"
_HUMAN_SEG_MD5 = "c09ddc2e0104f800e3e1bb4652583d1f"
_ORT_SESSION = None
_ORT_LOCK = threading.Lock()


def _find_or_download_human_seg() -> Path | None:
    """Locate cached u2net_human_seg.onnx (168 MB) or fetch once atomically with MD5 verification."""
    candidates = [
        Path.home() / ".u2net" / "u2net_human_seg.onnx",
        Path.home() / ".rembg" / "models" / "u2net_human_seg" / "u2net_human_seg.onnx",
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > 100_000_000:
            return p

    target = candidates[0]
    tmp = target.with_suffix(".onnx.part")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(_HUMAN_SEG_URL, headers={"User-Agent": "a4-print-bot/1.0"})
        h = hashlib.md5()
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(524288)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
        if h.hexdigest() != _HUMAN_SEG_MD5:
            tmp.unlink(missing_ok=True)
            logger.warning("u2net_human_seg.onnx checksum mismatch; falling back to GrabCut")
            return None
        tmp.replace(target)
        return target
    except Exception as exc:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        logger.debug("u2net_human_seg.onnx download failed (%s), falling back to GrabCut", exc)
        return None


def _get_human_seg_session():
    """Load lightweight u2net_human_seg ONNX session (~0.7s/img, <950 MB RSS, preserves turbans/hijabs/white shirts)."""
    global _ORT_SESSION  # noqa: PLW0603
    if _ORT_SESSION is not None:
        return _ORT_SESSION
    with _ORT_LOCK:
        if _ORT_SESSION is not None:
            return _ORT_SESSION
        model_path = _find_or_download_human_seg()
        if model_path is None:
            return None
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 0
        opts.inter_op_num_threads = 1
        _ORT_SESSION = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        return _ORT_SESSION


def _extract_matte_rembg(bgr: np.ndarray) -> np.ndarray | None:
    """Return float32 alpha matte in [0.0, 1.0] using human-aware u2net_human_seg ONNX, or None."""
    orig_h, orig_w = bgr.shape[:2]
    try:
        sess = _get_human_seg_session()
        if sess is None:
            return None

        small = cv2.resize(
            bgr,
            (320, 320),
            interpolation=cv2.INTER_AREA if max(orig_h, orig_w) > 320 else cv2.INTER_CUBIC,
        )
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32)
        max_v = float(rgb.max())
        if max_v > 1e-6:
            rgb = rgb / max_v
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = np.transpose((rgb - mean) / std, (2, 0, 1))[None, ...].astype(np.float32)

        input_name = sess.get_inputs()[0].name
        pred = sess.run(None, {input_name: inp})[0][0, 0]
        p_min, p_max = float(pred.min()), float(pred.max())
        if p_max - p_min < 1e-6:
            return None
        prob = ((pred - p_min) / (p_max - p_min)).astype(np.float32)
        alpha = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        return np.clip(alpha, 0.0, 1.0)
    except Exception as exc:  # noqa: BLE001
        logger.debug("ONNX portrait matte extraction failed, falling back to GrabCut: %s", exc)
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


def _guided_filter_alpha(guide_bgr: np.ndarray, p: np.ndarray, radius: int = 3, eps: float = 2e-5) -> np.ndarray:
    """Fast O(N) edge-aware Guided Filter aligning soft alpha matte tightly onto image edges."""
    I = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    p = p.astype(np.float32)
    k = (2 * radius + 1, 2 * radius + 1)

    mean_I = cv2.boxFilter(I, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, k)
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, k)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(I * I, cv2.CV_32F, k)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, k)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k)
    return np.clip(mean_a * I + mean_b, 0.0, 1.0)


def _refine_alpha_edge(alpha: np.ndarray, guide_bgr: np.ndarray | None = None) -> np.ndarray:
    """Keep dominant central subject, align mask with hair/cloth edges via Guided Filter, and drop halo aura."""
    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    h, w = alpha.shape

    bin_mask = (alpha > 0.48).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_mask)
    if num_labels > 2:
        cx, cy = w * 0.5, h * 0.52
        best_lbl = 1
        best_score = -1.0
        for lbl in range(1, num_labels):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            dx = (centroids[lbl][0] - cx) / max(1.0, w)
            dy = (centroids[lbl][1] - cy) / max(1.0, h)
            score = area / (1.0 + 3.0 * (dx * dx + dy * dy))
            if score > best_score:
                best_score = score
                best_lbl = lbl
        keep_mask = (labels == best_lbl).astype(np.float32)
        ker_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, (min(h, w) // 85) | 1),) * 2)
        alpha = alpha * cv2.dilate(keep_mask, ker_c, iterations=1)

    if guide_bgr is not None and guide_bgr.shape[:2] == (h, w):
        rad = max(2, min(4, min(h, w) // 110))
        gf = _guided_filter_alpha(guide_bgr, alpha, radius=rad, eps=2e-5)
        alpha = np.clip((gf - 0.18) / 0.74, 0.0, 1.0).astype(np.float32)
    else:
        alpha = np.clip((alpha - 0.16) / 0.76, 0.0, 1.0).astype(np.float32)

    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    alpha_er = cv2.erode(alpha, erode_k, iterations=1)
    refined = np.where(alpha > 0.92, alpha, 0.35 * alpha + 0.65 * alpha_er)
    refined = np.where(refined < 0.06, 0.0, refined)
    refined = np.where(refined > 0.96, 1.0, refined)
    return np.clip(refined, 0.0, 1.0).astype(np.float32)


def extract_portrait_matte(
    bgr: np.ndarray,
    use_rembg: bool = True,
    decontaminate: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract sharp hair-aware alpha matte [0..1] and edge-decontaminated foreground BGR."""
    alpha = _extract_matte_rembg(bgr) if use_rembg else None
    if alpha is None:
        alpha = _extract_matte_grabcut(bgr)

    alpha = _refine_alpha_edge(alpha, guide_bgr=bgr)

    if not decontaminate:
        return bgr, alpha

    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_fg = cv2.erode((alpha >= 0.94).astype(np.float32), erode_k, iterations=1)
    if float(sure_fg.sum()) >= 50.0:
        fg_f = bgr.astype(np.float32)
        k = max(5, (min(bgr.shape[:2]) // 65) | 1)
        num = cv2.GaussianBlur(fg_f * sure_fg[:, :, None], (k, k), 0)
        den = cv2.GaussianBlur(sure_fg, (k, k), 0)[:, :, None]
        est_fg = np.where(den > 1e-3, num / np.maximum(den, 1e-3), fg_f)
        edge_w = np.clip((0.92 - alpha) / 0.55, 0.0, 1.0) * (alpha > 0.04).astype(np.float32)
        w3 = edge_w[:, :, None]
        fg_clean = np.clip(fg_f * (1.0 - w3) + est_fg * w3, 0, 255).astype(np.uint8)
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

    # 1. Neutralize ONLY extreme indoor bulb casts, preserving healthy natural skin warmth
    if b_med > 147.0:
        shift_b = min(8.0, (b_med - 144.0) * 0.45)
        b_ch = np.clip(b_ch - shift_b, 0.0, 255.0)
    elif b_med < 122.0:
        shift_b = min(6.0, (124.0 - b_med) * 0.40)
        b_ch = np.clip(b_ch + shift_b, 0.0, 255.0)

    if abs(a_med - 134.0) > 10.0:
        shift_a = float(np.clip((a_med - 134.0) * 0.30, -4.0, 4.0))
        a_ch = np.clip(a_ch - shift_a, 0.0, 255.0)

    # 2. Lift shadows ONLY when face is genuinely underexposed (< 130 L*); never lighten normal skin
    if l_med < 130.0:
        ratio = min(1.24, 134.0 / max(62.0, l_med))
        gamma = max(0.80, 1.0 / math.sqrt(ratio))
        l_norm = np.clip(l_ch / 255.0, 0.0, 1.0)
        l_lifted = (l_norm ** gamma) * 255.0
        l_ch = np.clip(0.55 * l_lifted + 0.45 * l_ch, 0.0, 255.0)

    # 3. Crisp natural studio look without waxy skin blurring
    merged = cv2.merge([np.clip(l_ch, 0, 255).astype(np.uint8), np.clip(a_ch, 0, 255).astype(np.uint8), np.clip(b_ch, 0, 255).astype(np.uint8)])
    harmonized = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return harmonized


def composite_onto_studio_bg(
    fg_bgr: np.ndarray,
    alpha: np.ndarray,
    bg_bgr: tuple[int, int, int],
) -> np.ndarray:
    """Composite foreground onto studio backdrop cleanly with minimal 1px subpixel anti-aliasing."""
    alpha_soft = cv2.GaussianBlur(alpha, (3, 3), 0.45)
    alpha_3 = np.clip(alpha_soft, 0.0, 1.0)[:, :, None]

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
    """Correct only mild genuine head roll (2..10 deg); never distorts shoulders or anatomy."""
    if eye_center is None or not (2.0 <= abs(eye_roll_deg) <= 14.0):
        return bgr, alpha

    h, w = bgr.shape[:2]
    corr_deg = float(np.clip(eye_roll_deg, -10.0, 10.0))
    rot_m = cv2.getRotationMatrix2D(eye_center, corr_deg, 1.0)
    out_bgr = cv2.warpAffine(
        bgr,
        rot_m,
        (w, h),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REPLICATE,
    )
    out_alpha = alpha
    if out_alpha is not None:
        out_alpha = cv2.warpAffine(
            out_alpha,
            rot_m,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        out_alpha = np.clip(out_alpha, 0.0, 1.0).astype(np.float32)
    return out_bgr, out_alpha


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
