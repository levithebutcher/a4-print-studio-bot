from __future__ import annotations

import cv2
import numpy as np
import pytest

from bot.config import PASSPORT_35X45, PASSPORT_51X51
from bot.models import AttireStyle, PassportBgMode, PhotoFitMode
from bot.presets.registry import parse_custom_print_size_mm
from bot.vision.portrait import frame_passport_photo
from bot.vision.studio import (
    align_head_and_shoulders,
    extract_portrait_matte,
    harmonize_subject_for_studio,
    overlay_formal_attire,
)


def test_passport_framing_exact_aspect_ratios() -> None:
    img = np.full((800, 1200, 3), (180, 170, 160), dtype=np.uint8)

    res_35 = frame_passport_photo(img, PASSPORT_35X45, bg_mode=PassportBgMode.ORIGINAL)
    h1, w1 = res_35.bgr.shape[:2]
    assert (w1 / h1) == pytest.approx(35.0 / 45.0, abs=0.02)

    res_51 = frame_passport_photo(img, PASSPORT_51X51, bg_mode=PassportBgMode.ORIGINAL)
    h2, w2 = res_51.bgr.shape[:2]
    assert (w2 / h2) == pytest.approx(1.0, abs=0.02)


def test_passport_background_replacement_runs_cleanly_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure GrabCut + PyMatting fallback works cleanly even when rembg returns None
    import bot.vision.studio as studio_mod

    monkeypatch.setattr(studio_mod, "_extract_matte_rembg", lambda bgr: None)
    img = np.full((500, 400, 3), (90, 90, 120), dtype=np.uint8)
    img[150:380, 120:280] = (140, 160, 200)

    res = frame_passport_photo(img, PASSPORT_35X45, bg_mode=PassportBgMode.WHITE)
    assert res.bgr.shape[0] > 0 and res.bgr.shape[1] > 0
    # Top corners should be pushed toward pure white
    assert float(res.bgr[5, 5].mean()) > 235.0


def test_studio_harmonization_lifts_dim_yellow_face_for_white_bg() -> None:
    # Simulate genuinely underexposed & warm tungsten indoor portrait (L < 130, yellow B > 147)
    fg = np.full((300, 240, 3), (35, 72, 125), dtype=np.uint8)
    alpha = np.ones((300, 240), dtype=np.float32)
    face_box = (70, 50, 100, 120)

    out = harmonize_subject_for_studio(fg, alpha, face_box=face_box, bg_mode=PassportBgMode.WHITE)
    lab_in = cv2.cvtColor(fg, cv2.COLOR_BGR2LAB)
    lab_out = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    # Luminance lifted gently & extreme yellow cast reduced
    assert float(lab_out[:, :, 0].mean()) > float(lab_in[:, :, 0].mean()) + 4.0
    assert float(lab_out[:, :, 2].mean()) < float(lab_in[:, :, 2].mean())


def test_bg_original_never_creates_edge_halo(monkeypatch: pytest.MonkeyPatch) -> None:
    import bot.vision.studio as studio_mod

    monkeypatch.setattr(studio_mod, "_extract_matte_rembg", lambda bgr: None)
    img = np.full((400, 320, 3), (40, 45, 55), dtype=np.uint8)
    # Bright white shirt in middle on dark background
    img[220:, 80:240] = (240, 240, 240)
    res = frame_passport_photo(
        img,
        PASSPORT_35X45,
        bg_mode=PassportBgMode.ORIGINAL,
        fit_mode=PhotoFitMode.FILL_CENTER,
        studio_enhance=True,
        align_pose=False,
    )
    # Dark outer background pixels must remain dark (zero white halo smear)
    assert float(res.bgr[20, 20].max()) < 65.0


def test_eye_roll_leveling_preserves_face_without_shoulder_distortion(monkeypatch: pytest.MonkeyPatch) -> None:
    import bot.vision.studio as studio_mod

    called = {"rembg": False}

    def _fail_if_called(bgr):
        called["rembg"] = True
        return None

    monkeypatch.setattr(studio_mod, "_extract_matte_rembg", _fail_if_called)

    # BG=ORIGINAL must NEVER invoke neural segmentation
    img = np.full((480, 400, 3), (120, 130, 140), dtype=np.uint8)
    res_orig = frame_passport_photo(img, PASSPORT_35X45, bg_mode=PassportBgMode.ORIGINAL, align_pose=True)
    assert called["rembg"] is False
    assert res_orig.bgr.shape[0] > 0

    # Mild eye-roll (5 deg) rotates cleanly while tiny roll (< 2 deg) leaves pixels untouched
    alpha = np.ones((480, 400), dtype=np.float32)
    face_box = (150, 80, 100, 120)
    unchanged_bgr, _ = align_head_and_shoulders(img, alpha, face_box=face_box, eye_roll_deg=1.0, eye_center=(200.0, 130.0))
    assert np.array_equal(unchanged_bgr, img)

    rotated_bgr, rotated_a = align_head_and_shoulders(img, alpha, face_box=face_box, eye_roll_deg=5.0, eye_center=(200.0, 130.0))
    assert rotated_a is not None and rotated_bgr.shape == img.shape


def test_guided_edge_decontamination_and_legacy_attire(monkeypatch: pytest.MonkeyPatch) -> None:
    import bot.vision.studio as studio_mod

    monkeypatch.setattr(studio_mod, "_extract_matte_rembg", lambda bgr: None)
    img = np.full((450, 350, 3), (180, 190, 200), dtype=np.uint8)
    fg, alpha = extract_portrait_matte(img, use_rembg=False)
    assert fg.shape == img.shape and alpha.shape == (450, 350)

    face_box = (125, 70, 100, 120)
    suited = overlay_formal_attire(img, face_box=face_box, attire_style=AttireStyle.BLACK_BLAZER)
    assert float(suited[360, 80].mean()) < 70.0
    assert np.array_equal(suited[80:160, 140:210], img[80:160, 140:210])


def test_fit_whole_preserves_entire_photo_without_cropping() -> None:
    # Wide landscape photo with distinct left/right colored markers that must NOT be cropped
    img = np.full((400, 900, 3), (120, 140, 160), dtype=np.uint8)
    img[:, :40] = (0, 0, 255)    # Red marker on far left
    img[:, -40:] = (0, 255, 0)   # Green marker on far right

    res = frame_passport_photo(
        img,
        PASSPORT_35X45,
        bg_mode=PassportBgMode.ORIGINAL,
        fit_mode=PhotoFitMode.FIT_WHOLE,
    )
    h, w = res.bgr.shape[:2]
    assert (w / h) == pytest.approx(35.0 / 45.0, abs=0.02)
    # Top/bottom padded cleanly white, while left & right markers remain inside frame!
    assert float(res.bgr[5, w // 2].mean()) >= 250.0
    mid_row = res.bgr[h // 2]
    assert int(mid_row[10, 2]) > 200 and int(mid_row[10, 0]) < 30   # Red preserved on left
    assert int(mid_row[-10, 1]) > 200 and int(mid_row[-10, 0]) < 30 # Green preserved on right


def test_parse_custom_print_size_mm() -> None:
    s1 = parse_custom_print_size_mm("35x45mm")
    assert s1 is not None and (s1.width_mm, s1.height_mm) == (35.0, 45.0)
    s2 = parse_custom_print_size_mm("4x6in")
    assert s2 is not None and s2.width_mm == pytest.approx(101.6, abs=0.1)
    s3 = parse_custom_print_size_mm("3.5x4.5cm")
    assert s3 is not None and (s3.width_mm, s3.height_mm) == (35.0, 45.0)


def test_pan_buttons_move_subject_in_matching_direction() -> None:
    # Draw a bright red dot in the center of a dark scene so we can track pixel movement
    img = np.zeros((500, 500, 3), dtype=np.uint8)
    cv2.circle(img, (250, 250), 18, (0, 0, 255), -1)

    def _dot_center(bgr: np.ndarray) -> tuple[float, float]:
        ys, xs = np.where(bgr[:, :, 2] > 180)
        return float(xs.mean()), float(ys.mean())

    base = frame_passport_photo(img, PASSPORT_35X45, fit_mode=PhotoFitMode.FILL_CENTER, zoom_factor=1.35)
    bx, by = _dot_center(base.bgr)

    # Matching callbacks.py signs: up => +pan_y, down => -pan_y, left => +pan_x, right => -pan_x
    up = frame_passport_photo(img, PASSPORT_35X45, fit_mode=PhotoFitMode.FILL_CENTER, zoom_factor=1.35, pan_y=0.12)
    down = frame_passport_photo(img, PASSPORT_35X45, fit_mode=PhotoFitMode.FILL_CENTER, zoom_factor=1.35, pan_y=-0.12)
    left = frame_passport_photo(img, PASSPORT_35X45, fit_mode=PhotoFitMode.FILL_CENTER, zoom_factor=1.35, pan_x=0.12)
    right = frame_passport_photo(img, PASSPORT_35X45, fit_mode=PhotoFitMode.FILL_CENTER, zoom_factor=1.35, pan_x=-0.12)

    assert _dot_center(up.bgr)[1] < by - 5.0
    assert _dot_center(down.bgr)[1] > by + 5.0
    assert _dot_center(left.bgr)[0] < bx - 5.0
    assert _dot_center(right.bgr)[0] > bx + 5.0


def test_lowres_telegram_photo_guidance_warning() -> None:
    from bot.vision.quality import build_quality_warnings

    warns = build_quality_warnings(
        effective_dpi=140,
        blur_score=60.0,
        confidence=1.0,
        auto_cropped=False,
        uploaded_as_photo=True,
        src_min_dim=280,
        cropped_min_dim=180,
    )
    assert warns and "File (Document)" in warns[0]
