from __future__ import annotations

import numpy as np
import pytest

from bot.config import PASSPORT_35X45, PASSPORT_51X51
from bot.models import PassportBgMode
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
