from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from bot.config import CR80_CARD
from bot.models import CropMode


@dataclass
class DetectionResult:
    """Result of document/card boundary detection and perspective correction."""

    warped_bgr: np.ndarray
    confidence: float
    used_perspective_crop: bool
    quad_points: np.ndarray | None = None  # 4x2 float32 in original coordinates


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    # Sort clockwise starting from top-left (-3pi/4)
    ordered = pts[np.argsort(angles)]
    # Ensure index 0 is the top-left-most point (smallest x+y)
    sums = ordered.sum(axis=1)
    tl_idx = int(np.argmin(sums))
    ordered = np.roll(ordered, -tl_idx, axis=0)
    # Verify clockwise order via signed shoelace area; if counter-clockwise, swap idx 1 and 3
    x = ordered[:, 0]
    y = ordered[:, 1]
    area2 = (x[0] * y[1] - x[1] * y[0]) + (x[1] * y[2] - x[2] * y[1]) + (x[2] * y[3] - x[3] * y[2]) + (x[3] * y[0] - x[0] * y[3])
    if area2 < 0:
        ordered[[1, 3]] = ordered[[3, 1]]
    return ordered


def _quad_dimensions(quad: np.ndarray) -> tuple[float, float]:
    tl, tr, br, bl = quad
    w_top = float(np.linalg.norm(tr - tl))
    w_bot = float(np.linalg.norm(br - bl))
    h_left = float(np.linalg.norm(bl - tl))
    h_right = float(np.linalg.norm(br - tr))
    return max(w_top, w_bot), max(h_left, h_right)


def _compute_gradient_support(quad: np.ndarray, grad_mag: np.ndarray) -> float:
    """Measure how strongly the 4 edges of a quad align with real image gradients."""
    h, w = grad_mag.shape
    samples_per_edge = 32
    hits = 0
    total = 0
    thresh = max(18.0, float(np.percentile(grad_mag, 78)))

    for i in range(4):
        p1 = quad[i]
        p2 = quad[(i + 1) % 4]
        for t in np.linspace(0.08, 0.92, samples_per_edge):
            px = int(round(p1[0] * (1.0 - t) + p2[0] * t))
            py = int(round(p1[1] * (1.0 - t) + p2[1] * t))
            if 2 <= px < w - 2 and 2 <= py < h - 2:
                local_max = float(grad_mag[py - 2 : py + 3, px - 2 : px + 3].max())
                if local_max >= thresh:
                    hits += 1
                total += 1
    return hits / max(1, total)


def _score_quad(
    quad: np.ndarray,
    img_area: float,
    grad_mag: np.ndarray,
    target_aspect: float | None,
) -> float:
    """Score a candidate 4-point contour from 0.0 to 1.0."""
    contour = quad.reshape(-1, 1, 2).astype(np.float32)
    area = float(cv2.contourArea(contour))
    area_ratio = area / img_area
    if area_ratio < 0.08 or area_ratio > 0.97:
        return 0.0

    # Check convexity and minimum interior angles
    if not cv2.isContourConvex(contour.astype(np.int32)):
        return 0.0

    rect = cv2.minAreaRect(contour)
    rect_area = float(rect[1][0] * rect[1][1])
    if rect_area <= 1.0:
        return 0.0
    rectangularity = min(1.0, area / rect_area)
    if rectangularity < 0.78:
        return 0.0

    # Check angle orthogonality (reject extreme bowtie/spike shapes)
    for i in range(4):
        p0 = quad[(i - 1) % 4]
        p1 = quad[i]
        p2 = quad[(i + 1) % 4]
        v1 = p0 - p1
        v2 = p2 - p1
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 15.0 or n2 < 15.0:
            return 0.0
        cos_ang = abs(float(np.dot(v1, v2)) / (n1 * n2))
        if cos_ang > 0.45:  # > ~27 degrees off 90°
            return 0.0

    w_q, h_q = _quad_dimensions(quad)
    aspect = max(w_q, h_q) / max(1.0, min(w_q, h_q))

    if target_aspect is not None:
        aspect_err = abs(aspect - target_aspect) / target_aspect
        if aspect_err > 0.42:
            return 0.0
        aspect_score = max(0.0, 1.0 - aspect_err / 0.42)
    else:
        aspect_score = 0.8 if aspect <= 2.2 else 0.3

    edge_support = _compute_gradient_support(quad, grad_mag)

    # Sweet spot for area: reward larger enclosing valid quads up to 82% of frame
    if area_ratio < 0.12:
        area_score = area_ratio / 0.12
    elif area_ratio > 0.90:
        area_score = max(0.35, 1.0 - (area_ratio - 0.90) / 0.10)
    else:
        area_score = 0.55 + 0.45 * min(1.0, (area_ratio - 0.12) / 0.60)

    score = (
        0.34 * edge_support
        + 0.22 * rectangularity
        + 0.30 * aspect_score
        + 0.14 * area_score
    )
    return float(score)


def _extract_quads_from_binary(binary: np.ndarray, min_area: float) -> list[np.ndarray]:
    quads: list[np.ndarray] = []
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:12]
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        hull = cv2.convexHull(cnt)
        peri = cv2.arcLength(hull, True)
        for eps in (0.018, 0.028, 0.042):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                quads.append(order_quad_points(approx.reshape(4, 2)))
                break
        # Also include minAreaRect box as candidate for rounded-corner ID cards
        rect = cv2.minAreaRect(hull)
        box = cv2.boxPoints(rect)
        quads.append(order_quad_points(box))
    return quads


def _find_best_quad(
    bgr_small: np.ndarray,
    target_aspect: float | None,
) -> tuple[np.ndarray | None, float]:
    h, w = bgr_small.shape[:2]
    img_area = float(h * w)
    min_area = img_area * 0.08

    gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    # Compute combined gradient magnitude across L, A, B so colored card headers also score strongly
    grad_channels = []
    for ch in (gray, a_chan, b_chan):
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
        grad_channels.append(cv2.magnitude(gx, gy))
    grad_mag = np.maximum(grad_channels[0], np.maximum(grad_channels[1], grad_channels[2]) * 1.4)

    candidates: list[np.ndarray] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    # Strategy 1: Multi-channel Canny edge detection with morphological closing + combined edge map
    filtered_l = cv2.bilateralFilter(l_chan, 7, 45, 45)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(filtered_l)
    combined_edges = np.zeros((h, w), dtype=np.uint8)

    for idx_ch, src in enumerate((filtered_l, clahe, a_chan, b_chan)):
        med = float(np.median(src))
        low = int(max(10, 0.45 * med))
        high = int(min(240, max(low + 22, 1.25 * med)))
        edges = cv2.Canny(src, low, high)
        if idx_ch in (0, 2, 3):
            combined_edges = cv2.bitwise_or(combined_edges, edges)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        candidates.extend(_extract_quads_from_binary(closed, min_area))

    combined_closed = cv2.morphologyEx(combined_edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    candidates.extend(_extract_quads_from_binary(combined_closed, min_area))

    # Strategy 2: Border-calibrated color distance + Otsu thresholding
    border_pixels = np.concatenate(
        [
            lab[0, :, :],
            lab[-1, :, :],
            lab[:, 0, :],
            lab[:, -1, :],
        ],
        axis=0,
    ).astype(np.float32)
    border_med = np.median(border_pixels, axis=0)
    border_dist = np.linalg.norm(border_pixels - border_med, axis=1)
    bg_thresh = max(16.0, float(np.percentile(border_dist, 95)) * 1.45)

    color_dist = np.linalg.norm(lab.astype(np.float32) - border_med, axis=2)
    fg_dist_mask = np.where(color_dist > bg_thresh, 255, 0).astype(np.uint8)
    fg_dist_clean = cv2.morphologyEx(fg_dist_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    candidates.extend(_extract_quads_from_binary(fg_dist_clean, min_area))

    color_dist_u8 = np.clip(color_dist * 2.5, 0, 255).astype(np.uint8)
    _, otsu_dist = cv2.threshold(color_dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_clean = cv2.morphologyEx(otsu_dist, cv2.MORPH_CLOSE, kernel, iterations=2)
    candidates.extend(_extract_quads_from_binary(otsu_clean, min_area))

    _, otsu_l = cv2.threshold(filtered_l, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidates.extend(_extract_quads_from_binary(otsu_l, min_area))
    candidates.extend(_extract_quads_from_binary(255 - otsu_l, min_area))

    best_quad: np.ndarray | None = None
    best_score = 0.0
    for quad in candidates:
        s = _score_quad(quad, img_area, grad_mag, target_aspect)
        if s > best_score:
            best_score = s
            best_quad = quad

    # Strategy 3: Fast GrabCut fallback when edge strategies score poorly
    if best_score < 0.42:
        try:
            scale_gc = 300.0 / max(h, w)
            gc_w = max(40, round(w * scale_gc))
            gc_h = max(40, round(h * scale_gc))
            small_gc = cv2.resize(bgr_small, (gc_w, gc_h), interpolation=cv2.INTER_AREA)
            mask = np.zeros((gc_h, gc_w), np.uint8)
            rect = (
                max(2, int(gc_w * 0.06)),
                max(2, int(gc_h * 0.06)),
                max(10, int(gc_w * 0.88)),
                max(10, int(gc_h * 0.88)),
            )
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(small_gc, mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
            fg_mask = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
            fg_mask = cv2.resize(fg_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            for quad in _extract_quads_from_binary(fg_mask, min_area):
                s = _score_quad(quad, img_area, grad_mag, target_aspect)
                if s > best_score:
                    best_score = s
                    best_quad = quad
        except cv2.error:
            pass

    return best_quad, best_score


def _warp_quad(bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Warp 4-point quad in full-res image to a flat upright rectangle."""
    tl, tr, br, bl = order_quad_points(quad)
    width_a = float(np.linalg.norm(br - bl))
    width_b = float(np.linalg.norm(tr - tl))
    max_w = max(1, round(max(width_a, width_b)))

    height_a = float(np.linalg.norm(tr - br))
    height_b = float(np.linalg.norm(tl - bl))
    max_h = max(1, round(max(height_a, height_b)))

    dst = np.array(
        [
            [0.0, 0.0],
            [max_w - 1.0, 0.0],
            [max_w - 1.0, max_h - 1.0],
            [0.0, max_h - 1.0],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype=np.float32), dst)
    return cv2.warpPerspective(
        bgr,
        matrix,
        (max_w, max_h),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _trim_uniform_margin(bgr: np.ndarray, tol: int = 18) -> np.ndarray:
    """Gently trim solid white/black scanner margins around a pre-cropped image."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h < 40 or w < 40:
        return bgr
    corner_vals = [gray[0, 0], gray[0, -1], gray[-1, 0], gray[-1, -1]]
    bg_val = float(np.median(corner_vals))
    if not (bg_val > 235 or bg_val < 20):
        return bgr
    diff = np.abs(gray.astype(np.float32) - bg_val)
    mask = diff > tol
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return bgr
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    # Only trim if meaningful margin exists (>2%) and keeps >50% content
    if (y1 - y0) * (x1 - x0) < 0.45 * h * w:
        return bgr
    if (x0 > w * 0.02) or (y0 > h * 0.02) or ((w - x1) > w * 0.02) or ((h - y1) > h * 0.02):
        return bgr[y0:y1, x0:x1]
    return bgr


def _ensure_landscape_card(bgr: np.ndarray) -> np.ndarray:
    """CR80 ID cards are physically landscape (85.6 × 53.98 mm)."""
    h, w = bgr.shape[:2]
    if h > w:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    return bgr


def _is_already_cropped_card(bgr: np.ndarray, target_aspect: float) -> bool:
    """Check if image aspect ratio is already very close to a clean CR80 card."""
    h, w = bgr.shape[:2]
    aspect = max(w, h) / max(1, min(w, h))
    return abs(aspect - target_aspect) / target_aspect < 0.10


def detect_and_warp(
    bgr: np.ndarray,
    crop_mode: CropMode = CropMode.AUTO_PERSPECTIVE,
    is_id_card: bool = True,
) -> DetectionResult:
    """Detect card/document boundary, perspective-dewarp, and orient cleanly."""
    target_aspect = CR80_CARD.aspect_ratio if is_id_card else None

    if crop_mode in {CropMode.SMART_FIT, CropMode.E_AADHAAR_CUTOUT}:
        trimmed = _trim_uniform_margin(bgr)
        if is_id_card:
            trimmed = _ensure_landscape_card(trimmed)
        return DetectionResult(
            warped_bgr=trimmed,
            confidence=1.0,
            used_perspective_crop=False,
        )

    h, w = bgr.shape[:2]
    max_dim = max(h, w)
    scale = 1.0
    if max_dim > 1000:
        scale = 1000.0 / max_dim
        small = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = bgr

    best_quad, score = _find_best_quad(small, target_aspect=target_aspect)

    if best_quad is not None and score >= 0.45:
        full_quad = best_quad / scale
        warped = _warp_quad(bgr, full_quad)
        if is_id_card:
            warped = _ensure_landscape_card(warped)
        return DetectionResult(
            warped_bgr=warped,
            confidence=score,
            used_perspective_crop=True,
            quad_points=full_quad,
        )

    # If already shaped like a tightly cropped card, keep cleanly without mangling
    if is_id_card and _is_already_cropped_card(bgr, CR80_CARD.aspect_ratio):
        cleaned = _ensure_landscape_card(_trim_uniform_margin(bgr))
        return DetectionResult(
            warped_bgr=cleaned,
            confidence=0.80,
            used_perspective_crop=False,
        )

    cleaned = _trim_uniform_margin(bgr)
    if is_id_card:
        cleaned = _ensure_landscape_card(cleaned)
    return DetectionResult(
        warped_bgr=cleaned,
        confidence=score,
        used_perspective_crop=False,
    )
