from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from bot.config import PASSPORT_35X45
from bot.models import JobMode, PassportBgMode, SignatureInkMode, UserPreferences
from bot.presets.registry import PresetRegistry, get_preset_registry, parse_custom_spec
from bot.privacy import EphemeralSessionManager
from bot.service import (
    build_form_upload_output_sync,
    build_session_output_sync,
    process_raw_image_sync,
    reprocess_existing_asset_sync,
    resolve_form_slot,
)
from bot.vision.form_export import (
    clean_signature_or_stamp,
    encode_image_to_kb_range,
    fit_photo_to_pixels,
    fit_signature_to_canvas,
)
from bot.vision.portrait import frame_passport_photo


def test_preset_registry_loads_and_hot_reloads(tmp_path: Path) -> None:
    reg = get_preset_registry()
    assert len(reg.all_presets()) >= 10
    assert reg.get("ibps_sbi") is not None
    assert reg.search("cgl")[0].id == "ssc"
    assert reg.search("neet")[0].id == "nta_neet_jee"
    assert reg.search("uti")[0].id == "pan_utiitsl"

    # Test hot reload on JSON change
    src_json = Path("bot/presets/exam_presets.json").read_text(encoding="utf-8")
    copy_path = tmp_path / "presets.json"
    copy_path.write_text(src_json, encoding="utf-8")
    custom_reg = PresetRegistry(copy_path)
    assert custom_reg.get("ssc").slots["photo"].max_kb == 50

    data = json.loads(src_json)
    for item in data["presets"]:
        if item["id"] == "ssc":
            item["slots"]["photo"]["max_kb"] = 60
    copy_path.write_text(json.dumps(data), encoding="utf-8")
    # Bump mtime cleanly in case filesystem timestamp granularity is coarse
    now = time.time() + 2.0
    os.utime(copy_path, (now, now))
    assert custom_reg.reload_if_changed() is True
    assert custom_reg.get("ssc").slots["photo"].max_kb == 60


def test_parse_custom_spec_variants() -> None:
    s1 = parse_custom_spec("200x230 20-50kb")
    assert s1 is not None
    assert (s1.width_px, s1.height_px) == (200, 230)
    assert (s1.min_kb, s1.max_kb, s1.format) == (20.0, 50.0, "JPEG")

    s2 = parse_custom_spec("3.5x4.5cm 50kb 200dpi png")
    assert s2 is not None
    assert (s2.width_px, s2.height_px) == (276, 354)
    assert s2.format == "PNG" and s2.dpi == 200 and s2.max_kb == 50.0


def test_signature_cleaner_and_exact_kb_bounds(tmp_path: Path) -> None:
    # Create synthetic shadowed warm paper with a handwritten-style curved stroke
    h, w = 240, 520
    grad = np.linspace(145, 225, w, dtype=np.float32)[None, :]
    paper = np.repeat(grad, h, axis=0)
    bgr = np.stack([paper * 0.90, paper * 0.96, paper], axis=2).astype(np.uint8)
    pts = np.array([[90, 145], [150, 85], [210, 155], [280, 95], [360, 130], [420, 115]], np.int32)
    cv2.polylines(bgr, [pts], isClosed=False, color=(80, 45, 30), thickness=5)

    cleaned = clean_signature_or_stamp(bgr, ink_mode=SignatureInkMode.AUTO_BLACK)
    # Corners must be clean pure white
    assert float(cleaned[2, 2].mean()) >= 250.0
    # Ink strokes preserved dark
    assert int(cleaned.min()) < 80

    canvas = fit_signature_to_canvas(cleaned, 140, 60)
    assert canvas.shape == (60, 140, 3)

    # IBPS strict 10-20 KB JPEG @ 200 DPI
    out_sig = tmp_path / "ibps_sig.jpg"
    res = encode_image_to_kb_range(canvas, out_sig, fmt="JPEG", min_kb=10.0, max_kb=20.0, dpi=200)
    assert res.within_kb_bounds is True
    assert 10 * 1024 <= out_sig.stat().st_size <= 20 * 1024
    with Image.open(out_sig) as img:
        assert img.size == (140, 60)
        assert img.format == "JPEG"
        dpi_info = img.info.get("dpi")
        assert dpi_info is not None and round(dpi_info[0]) == 200


def test_signature_cleaner_strips_dark_table_corner_and_trims() -> None:
    h, w = 360, 640
    paper = np.full((h, w, 3), (222, 232, 238), dtype=np.uint8)
    for y in range(40, h, 38):
        cv2.line(paper, (0, y), (w, y), (225, 195, 165), 1)
    # Dark table corner touching (0, 0)
    cv2.fillPoly(paper, [np.array([[0, 0], [95, 0], [0, 65]], np.int32)], (35, 40, 45))
    # Actual signature in center
    cv2.line(paper, (200, 180), (440, 180), (140, 50, 30), 4)
    cv2.line(paper, (240, 140), (380, 220), (140, 50, 30), 4)

    cleaned = clean_signature_or_stamp(paper, ink_mode=SignatureInkMode.AUTO_BLACK)
    # Must trim tightly around signature (not keep 640px full frame with table corner!)
    assert cleaned.shape[1] < 400 and cleaned.shape[0] < 200
    assert float(cleaned[1, 1].mean()) >= 250.0


def test_dense_photo_exact_kb_and_png_bounds(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    dense_photo = rng.integers(30, 230, size=(700, 540, 3), dtype=np.uint8)
    fitted = fit_photo_to_pixels(dense_photo, 350, 450)
    assert fitted.shape == (450, 350, 3)

    # SSC photo 20-50 KB
    out_jpg = tmp_path / "ssc_photo.jpg"
    res = encode_image_to_kb_range(fitted, out_jpg, fmt="JPEG", min_kb=20.0, max_kb=50.0, dpi=254)
    assert res.within_kb_bounds is True
    assert 20 * 1024 <= out_jpg.stat().st_size <= 50 * 1024

    # PNG export bounds
    out_png = tmp_path / "custom.png"
    res_png = encode_image_to_kb_range(
        fit_photo_to_pixels(dense_photo, 180, 180),
        out_png,
        fmt="PNG",
        min_kb=15.0,
        max_kb=80.0,
        dpi=200,
    )
    assert res_png.within_kb_bounds is True
    assert 15 * 1024 <= out_png.stat().st_size <= 80 * 1024


def test_interactive_portrait_edits_and_end_to_end_flows(tmp_path: Path) -> None:
    portrait = np.full((600, 480, 3), (170, 175, 185), dtype=np.uint8)
    cv2.circle(portrait, (240, 220), 85, (145, 165, 200), -1)

    edited = frame_passport_photo(
        portrait,
        PASSPORT_35X45,
        bg_mode=PassportBgMode.ORIGINAL,
        zoom_factor=1.25,
        pan_x=0.05,
        pan_y=-0.06,
        brightness=15,
        contrast=1.1,
        name_date_strip="RAHUL | 03-12-2026",
    )
    # Bottom white strip added
    assert float(edited.bgr[-10:, 20:-20].mean()) > 190.0

    # End-to-end Passport Print Studio -> crossover to Form Upload
    mgr = EphemeralSessionManager()
    sess = mgr.create_session(chat_id=555, mode=JobMode.PASSPORT_PHOTO)
    try:
        raw_p = tmp_path / "person.png"
        cv2.imwrite(str(raw_p), portrait)
        asset = process_raw_image_sync(
            raw_p,
            sess.workspace_dir,
            JobMode.PASSPORT_PHOTO,
            passport_size_key="35x45",
            brightness=10,
            name_date_strip="ANITA | 03-12-2026",
        )
        sess.assets.append(asset)
        sess.passport_count = 5

        sheet_bundle = build_session_output_sync(
            sess,
            UserPreferences(),
            studio_composite_preview=True,
        )
        assert sheet_bundle.placed_count == 5
        assert sheet_bundle.preview_png_path.exists()
        assert sheet_bundle.pdf_path.exists()

        # Crossover to IBPS Photo upload using the same asset
        sess.mode = JobMode.FORM_UPLOAD
        sess.form_preset_id = "ibps_sbi"
        sess.form_slot_key = "photo"
        _, spec, _ = resolve_form_slot(sess)
        sess.assets[0] = reprocess_existing_asset_sync(sess.assets[0], sess)
        form_bundle = build_form_upload_output_sync(sess)
        assert form_bundle.export_result.width_px == spec.width_px
        assert form_bundle.export_result.height_px == spec.height_px
        assert form_bundle.export_result.within_kb_bounds is True
        assert form_bundle.preview_png_path.exists()
    finally:
        mgr.clear_all()
