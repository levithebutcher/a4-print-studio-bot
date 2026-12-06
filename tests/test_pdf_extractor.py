from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from bot.pdf.extractor import (
    extract_eaadhaar_from_image,
    extract_eaadhaar_front_back,
    inspect_pdf,
    unlock_and_render_pdf,
)


def _create_synthetic_eaadhaar_pdf(pdf_path: Path, password: str | None = None) -> None:
    raw_pdf = pdf_path.with_suffix(".plain.pdf")
    c = canvas.Canvas(str(raw_pdf), pagesize=A4)
    w, h = A4
    # Header text that identifies Aadhaar letter
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, h - 60, "Unique Identification Authority of India - Aadhaar Letter")

    # Horizontal dashed cut line ~64% down page (y = 0.36 * h from bottom in ReportLab)
    cut_y = h * 0.36
    c.setDash(4, 3)
    c.line(40, cut_y, w - 40, cut_y)
    c.setDash()

    # Front card on bottom-left, Back card on bottom-right
    c.setStrokeColorRGB(0.1, 0.2, 0.6)
    c.rect(45, 45, 240, 155, stroke=1, fill=0)
    c.drawString(80, 120, "AADHAAR FRONT")

    c.rect(310, 45, 240, 155, stroke=1, fill=0)
    c.drawString(350, 120, "AADHAAR BACK")
    c.showPage()
    c.save()

    if password:
        with pymupdf.open(raw_pdf) as doc:
            doc.save(pdf_path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw=password)
        raw_pdf.unlink()
    else:
        raw_pdf.replace(pdf_path)


def test_encrypted_eaadhaar_unlock_and_split(tmp_path: Path) -> None:
    pdf_path = tmp_path / "eaadhaar.pdf"
    _create_synthetic_eaadhaar_pdf(pdf_path, password="RAVI1990")

    info = inspect_pdf(pdf_path)
    assert info.is_encrypted is True

    with pytest.raises(ValueError):
        unlock_and_render_pdf(pdf_path, password="WRONG")

    pages, is_eaadhaar = unlock_and_render_pdf(pdf_path, password="RAVI1990", dpi=200)
    assert is_eaadhaar is True
    assert len(pages) == 1

    pair = extract_eaadhaar_front_back(pages[0])
    assert pair is not None
    front, back = pair
    assert front.shape[0] > 100 and front.shape[1] > 200
    assert back.shape[0] > 100 and back.shape[1] > 200


def test_eaadhaar_image_screenshot_cut_and_non_false_positive() -> None:
    import cv2
    import numpy as np

    h, w = 800, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Vertical center dashed fold line
    for y in range(20, h - 10, 16):
        cv2.line(img, (w // 2, y), (w // 2, y + 8), (40, 40, 40), 2)
    # Horizontal dashed scissor line at y=490
    for x in range(30, w - 30, 18):
        cv2.line(img, (x, 490), (x + 9, 490), (40, 40, 40), 2)
    # Front and Back card content below scissor line
    cv2.rectangle(img, (40, 520), (w // 2 - 20, 780), (40, 80, 180), 3)
    cv2.rectangle(img, (w // 2 + 20, 520), (w - 40, 780), (40, 80, 180), 3)

    pair = extract_eaadhaar_from_image(img)
    assert pair is not None
    front, back = pair
    assert 220 <= front.shape[0] <= 290 and 400 <= front.shape[1] <= 470
    assert 220 <= back.shape[0] <= 290 and 400 <= back.shape[1] <= 470

    # Ordinary plain card/photo without dashed lines must return None
    plain = np.full((600, 900, 3), (200, 210, 220), dtype=np.uint8)
    cv2.rectangle(plain, (120, 90), (780, 510), (30, 50, 90), -1)
    assert extract_eaadhaar_from_image(plain) is None


def test_boxed_lowres_eaadhaar_image_and_cutout_mode() -> None:
    import cv2
    import numpy as np
    from bot.models import CropMode
    from bot.vision.detector import detect_and_warp

    # Low-res portrait boxed UIDAI e-Aadhaar letter (~20% white bottom footer)
    h, w = 516, 387
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Left & right outer panel boxes with double vertical center seam
    cv2.rectangle(img, (22, 16), (190, 407), (50, 50, 50), 1)
    cv2.rectangle(img, (196, 16), (365, 407), (50, 50, 50), 1)
    for y in range(20, 404, 4):
        cv2.line(img, (193, y), (193, y + 1), (185, 185, 185), 1)
    # Faint horizontal scissor row at y=302 and tricolor banner just 5px below
    for x in range(26, 360, 4):
        cv2.line(img, (x, 302), (x + 1, 302), (200, 200, 200), 1)
    cv2.rectangle(img, (60, 307), (180, 318), (40, 140, 220), -1)
    cv2.rectangle(img, (235, 307), (350, 318), (60, 160, 60), -1)
    # Photo + QR rectangles inside lower half cards
    cv2.rectangle(img, (32, 330), (64, 370), (70, 70, 70), -1)
    cv2.rectangle(img, (152, 365), (184, 396), (40, 40, 40), -1)

    pair = extract_eaadhaar_from_image(img)
    assert pair is not None
    front, back = pair
    assert 90 <= front.shape[0] <= 115 and 155 <= front.shape[1] <= 178
    assert 90 <= back.shape[0] <= 115 and 155 <= back.shape[1] <= 178

    # E_AADHAAR_CUTOUT must preserve the full card instead of cropping internal photo/QR boxes
    det = detect_and_warp(front, crop_mode=CropMode.E_AADHAAR_CUTOUT, is_id_card=True)
    assert det.used_perspective_crop is False
    assert det.warped_bgr.shape[1] >= front.shape[1] - 6
