from __future__ import annotations

from bot.config import Settings
from bot.keyboards import (
    custom_spec_prompt_keyboard,
    eaadhaar_choice_keyboard,
    form_preset_picker_keyboard,
    name_date_prompt_keyboard,
    output_followup_keyboard,
    passport_more_sizes_keyboard,
    session_editor_keyboard,
    settings_keyboard,
    start_menu_keyboard,
)
from bot.main import build_dispatcher
from bot.models import JobMode, PrintSession, ProcessedAsset, UserPreferences
from bot.privacy import EphemeralSessionManager
from bot.storage import PreferencesStore


def _check_markup_callback_lengths(markup) -> None:
    dumped = markup.model_dump(exclude_none=True)
    assert "inline_keyboard" in dumped
    for row in markup.inline_keyboard:
        for btn in row:
            if btn.callback_data is not None:
                assert len(btn.callback_data.encode("utf-8")) <= 64, (
                    f"Callback data too long: {btn.callback_data}"
                )


def test_all_keyboards_valid_callback_lengths(tmp_path) -> None:
    prefs = UserPreferences()
    _check_markup_callback_lengths(start_menu_keyboard())
    _check_markup_callback_lengths(eaadhaar_choice_keyboard())
    out_kb = output_followup_keyboard()
    _check_markup_callback_lengths(out_kb)
    out_callbacks = [b.callback_data for row in out_kb.inline_keyboard for b in row]
    assert "act:wipe_all" in out_callbacks
    _check_markup_callback_lengths(settings_keyboard(prefs))
    _check_markup_callback_lengths(form_preset_picker_keyboard("ssc"))
    _check_markup_callback_lengths(passport_more_sizes_keyboard("30x40"))
    _check_markup_callback_lengths(passport_more_sizes_keyboard("30x40", has_custom=True))

    spec_kb = custom_spec_prompt_keyboard()
    _check_markup_callback_lengths(spec_kb)
    assert any(b.copy_text is not None for row in spec_kb.inline_keyboard for b in row)

    nd_kb = name_date_prompt_keyboard()
    _check_markup_callback_lengths(nd_kb)
    assert any(b.copy_text is not None for row in nd_kb.inline_keyboard for b in row)

    for mode in JobMode:
        sess = PrintSession(session_id="test", chat_id=1, workspace_dir=tmp_path, mode=mode)
        sess.assets.append(
            ProcessedAsset(asset_id="a1", raw_path=tmp_path / "r.png", processed_path=tmp_path / "p.png")
        )
        _check_markup_callback_lengths(session_editor_keyboard(sess, prefs))
        if mode == JobMode.FORM_UPLOAD:
            sess.form_slot_key = "signature"
            _check_markup_callback_lengths(session_editor_keyboard(sess, prefs))


def test_dispatcher_builds_cleanly(tmp_path) -> None:
    settings = Settings(bot_token="123456:TEST", prefs_db_path=tmp_path / "prefs.sqlite3")
    mgr = EphemeralSessionManager()
    store = PreferencesStore(settings.prefs_db_path)
    dp = build_dispatcher(settings, mgr, store)
    assert dp is not None
    assert len(dp.sub_routers) == 3
