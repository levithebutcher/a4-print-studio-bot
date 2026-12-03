from __future__ import annotations

import numpy as np
import pytest

from bot.config import PASSPORT_35X45, PASSPORT_51X51
from bot.models import PassportBgMode, PhotoFitMode
from bot.presets.registry import parse_custom_print_size_mm
from bot.vision.portrait import frame_passport_photo


def test_passport_framing_exact_aspect_ratios() -> None:
    img = np.full((800, 1200, 3), (180, 170, 160), dtype=np.uint8)

    res_35 = frame_passport_photo(img, PASSPORT_35X45, bg_mode=PassportBgMode.ORIGINAL)
    h1, w1 = res_35.bgr.shape[:2]
    assert (w1 / h1) == pytest.approx(35.0 / 45.0, abs=0.02)

    res_51 = frame_passport_photo(img, PASSPORT_51X51, bg_mode=PassportBgMode.ORIGINAL)
    h2, w2 = res_51.bgr.shape[:2]
    assert (w2 / h2) == pytest.approx(1.0, abs=0.02)


def test_passport_background_replacement_runs_cleanly_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure GrabCut fallback works cleanly even when rembg returns None
    import bot.vision.portrait as portrait_mod

    monkeypatch.setattr(portrait_mod, "_replace_background_rembg", lambda bgr, bg: None)
    img = np.full((500, 400, 3), (90, 90, 120), dtype=np.uint8)
    img[150:380, 120:280] = (140, 160, 200)

    res = frame_passport_photo(img, PASSPORT_35X45, bg_mode=PassportBgMode.WHITE)
    assert res.bgr.shape[0] > 0 and res.bgr.shape[1] > 0
    # Top corners should be pushed toward pure white
    assert float(res.bgr[5, 5].mean()) > 235.0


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
