from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest

from bot.models import CutGuideStyle, EnhancementMode, JobMode, UserPreferences
from bot.privacy import EphemeralSessionManager, anonymize_chat_id, secure_wipe_file
from bot.service import build_session_output_sync, process_raw_image_sync
from bot.storage import PreferencesStore


def test_ephemeral_session_wipe_and_ttl(tmp_path: Path) -> None:
    mgr = EphemeralSessionManager(ttl_seconds=60)
    sess = mgr.create_session(chat_id=987654321, mode=JobMode.ID_CARD)
    ws = sess.workspace_dir
    assert ws.exists()

    secret = ws / "secret_aadhaar.png"
    secret.write_bytes(b"SENSITIVE_BYTES_12345")
    assert secret.exists()

    # Simulate expiry
    sess.updated_at = datetime.now(timezone.utc) - timedelta(seconds=120)
    expired = mgr.purge_expired()
    assert expired == 1
    assert not secret.exists()
    assert not ws.exists()


def test_secure_wipe_file_removes_file(tmp_path: Path) -> None:
    f = tmp_path / "temp.bin"
    f.write_bytes(b"secret" * 100)
    secure_wipe_file(f)
    assert not f.exists()


@pytest.mark.asyncio
async def test_preferences_store_anonymized_key(tmp_path: Path) -> None:
    db_path = tmp_path / "prefs.sqlite3"
    store = PreferencesStore(db_path)
    await store.init()
    try:
        raw_chat_id = 123456789
        prefs = UserPreferences(
            default_dpi=600,
            default_enhance=EnhancementMode.SCAN_PRO,
            cut_guides=CutGuideStyle.CROP_MARKS,
            duplex_offset_x_mm=1.5,
            auto_delete_output_sec=300,
            also_send_png=True,
        )
        await store.save(raw_chat_id, prefs)
        loaded = await store.get(raw_chat_id)
        assert loaded.default_dpi == 600
        assert loaded.default_enhance == EnhancementMode.SCAN_PRO
        assert loaded.cut_guides == CutGuideStyle.CROP_MARKS
        assert loaded.duplex_offset_x_mm == 1.5
        assert loaded.auto_delete_output_sec == 300
        assert loaded.also_send_png is True

        # Ensure raw chat ID is NOT stored anywhere in SQLite file
        raw_bytes = db_path.read_bytes()
        assert str(raw_chat_id).encode() not in raw_bytes
        assert anonymize_chat_id(raw_chat_id).encode() in raw_bytes
    finally:
        await store.close()


def test_end_to_end_pipeline_id_pair_to_a4_pdf(tmp_path: Path) -> None:
    mgr = EphemeralSessionManager()
    sess = mgr.create_session(chat_id=111, mode=JobMode.ID_CARD)
    try:
        img1_path = tmp_path / "front.png"
        img2_path = tmp_path / "back.png"
        card = np.full((640, 1012, 3), 240, dtype=np.uint8)
        cv2.rectangle(card, (0, 0), (1012, 90), (40, 90, 200), -1)
        cv2.imwrite(str(img1_path), card)
        cv2.imwrite(str(img2_path), card)

        a1 = process_raw_image_sync(img1_path, sess.workspace_dir, JobMode.ID_CARD, label="Front")
        a2 = process_raw_image_sync(img2_path, sess.workspace_dir, JobMode.ID_CARD, label="Back")
        sess.assets.extend([a1, a2])

        bundle = build_session_output_sync(sess, UserPreferences(), include_hires_png=True)
        assert bundle.pdf_path.exists()
        assert bundle.preview_png_path.exists()
        assert len(bundle.hires_png_paths) == 1
        assert bundle.page_count == 1
        assert bundle.placed_count == 2
    finally:
        mgr.clear_all()
        assert not sess.workspace_dir.exists()
