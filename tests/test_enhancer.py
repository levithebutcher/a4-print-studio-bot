from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from bot.models import EnhancementMode
from bot.vision.enhancer import enhance_document
from bot.vision.quality import compute_effective_dpi, load_image_exif_clean, save_clean_image


def test_exif_orientation_applied_and_metadata_stripped(tmp_path: Path) -> None:
    # Create a 100x200 image with EXIF Orientation=6 (rotate 90 CW -> should become 200x100)
    raw = np.zeros((100, 200, 3), dtype=np.uint8)
    raw[:, :50] = (255, 0, 0)
    pil_img = Image.fromarray(raw)
    exif = pil_img.getexif()
    exif[274] = 6  # Orientation = 6 (90 CW)
    src_path = tmp_path / "with_exif.jpg"
    pil_img.save(src_path, exif=exif)

    loaded_bgr = load_image_exif_clean(src_path)
    assert loaded_bgr.shape[:2] == (200, 100)

    clean_path = tmp_path / "clean.jpg"
    save_clean_image(loaded_bgr, clean_path)
    with Image.open(clean_path) as check_img:
        assert len(check_img.getexif()) == 0


def test_scan_pro_and_bw_remove_shadow_gradient() -> None:
    h, w = 400, 600
    # Create uneven shadow gradient across white paper with dark text
    gradient = np.linspace(115, 245, w, dtype=np.float32)[None, :]
    paper = np.repeat(gradient, h, axis=0)
    bgr = np.stack([paper, paper * 0.96, paper * 0.88], axis=2).astype(np.uint8)
    cv2.putText(bgr, "CERTIFICATE", (80, 210), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (25, 25, 25), 4)

    scan = enhance_document(bgr, EnhancementMode.SCAN_PRO, is_id_card=False)
    bw = enhance_document(bgr, EnhancementMode.BW_PHOTOCOPY, is_id_card=False)

    # Left-side shadow should be lifted close to bright paper white
    left_mean = float(scan[:, :100].mean())
    assert left_mean > 195.0

    # B&W photocopy should be grayscale-neutral (R==G==B) with white background
    assert np.array_equal(bw[:, :, 0], bw[:, :, 1])
    assert float(np.percentile(bw, 85)) >= 245.0


def test_compute_effective_dpi_cr80() -> None:
    # 1011 x 638 px is ~300 DPI for 85.6 x 53.98 mm
    dpi = compute_effective_dpi(1011, 638, 85.6, 53.98)
    assert 298 <= dpi <= 302
