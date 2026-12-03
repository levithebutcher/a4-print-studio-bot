from __future__ import annotations

import cv2
import numpy as np

from bot.config import CR80_CARD
from bot.models import CropMode
from bot.vision.detector import detect_and_warp, order_quad_points


def _make_synthetic_card_on_desk(
    canvas_w: int = 1400,
    canvas_h: int = 1050,
    tilt_deg: float = 12.0,
) -> np.ndarray:
    """Create a realistic tilted/perspective-warped ID card on a textured desk background."""
    rng = np.random.default_rng(42)
    # Textured warm wood-like desk
    desk = np.full((canvas_h, canvas_w, 3), (65, 92, 128), dtype=np.uint8)
    noise = rng.integers(-12, 13, size=(canvas_h, canvas_w, 3), dtype=np.int16)
    desk = np.clip(desk.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Crisp white CR80 card (856 x 540 px) with colored header & photo box
    cw, ch = 856, 540
    card = np.full((ch, cw, 3), 245, dtype=np.uint8)
    cv2.rectangle(card, (0, 0), (cw, 85), (40, 80, 190), -1)
    cv2.rectangle(card, (40, 130), (220, 360), (180, 140, 110), -1)
    cv2.putText(card, "IDENTITY CARD", (250, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (30, 30, 30), 3)
    cv2.putText(card, "1234 5678 9012", (250, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)

    # Perspective warp card onto desk
    src = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], dtype=np.float32)
    rad = np.deg2rad(tilt_deg)
    cx, cy = canvas_w / 2.0, canvas_h / 2.0
    rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]], dtype=np.float32)
    centered = src - np.array([cw / 2.0, ch / 2.0], dtype=np.float32)
    dst = (centered @ rot.T) + np.array([cx, cy], dtype=np.float32)
    # Add keystone perspective skew
    dst[0] += np.array([28.0, 18.0], dtype=np.float32)
    dst[1] += np.array([-22.0, 12.0], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src, dst)
    warped_card = cv2.warpPerspective(card, M, (canvas_w, canvas_h))
    mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst.astype(np.int32), 255)
    desk[mask == 255] = warped_card[mask == 255]
    return desk


def test_order_quad_points_consistent_clockwise() -> None:
    pts = np.array([[300, 200], [100, 100], [100, 200], [300, 100]], dtype=np.float32)
    ordered = order_quad_points(pts)
    assert np.allclose(ordered[0], [100, 100])
    assert np.allclose(ordered[1], [300, 100])
    assert np.allclose(ordered[2], [300, 200])
    assert np.allclose(ordered[3], [100, 200])


def test_detect_and_warp_tilted_card() -> None:
    scene = _make_synthetic_card_on_desk(tilt_deg=14.0)
    res = detect_and_warp(scene, crop_mode=CropMode.AUTO_PERSPECTIVE, is_id_card=True)
    assert res.used_perspective_crop is True
    assert res.confidence >= 0.45

    h, w = res.warped_bgr.shape[:2]
    assert w > h  # Landscape CR80 orientation
    aspect = w / h
    assert abs(aspect - CR80_CARD.aspect_ratio) < 0.18


def test_smart_fit_trims_white_margin_and_orients_landscape() -> None:
    # Portrait card (600x950) surrounded by solid white margins
    canvas = np.full((1100, 750, 3), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (75, 75), (675, 1025), (50, 70, 160), -1)
    res = detect_and_warp(canvas, crop_mode=CropMode.SMART_FIT, is_id_card=True)
    assert res.used_perspective_crop is False
    h, w = res.warped_bgr.shape[:2]
    assert w > h
    assert 900 <= w <= 960
    assert 580 <= h <= 620
