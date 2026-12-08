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
from bot.handlers.common import _create_studio_banner_png, build_studio_home_caption
from bot.main import MENU_COMMANDS, build_dispatcher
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
    assert set(JobMode) == {JobMode.ID_CARD, JobMode.PASSPORT_PHOTO, JobMode.FORM_UPLOAD}

    start_kb = start_menu_keyboard()
    _check_markup_callback_lengths(start_kb)
    start_cbs = [b.callback_data for row in start_kb.inline_keyboard for b in row]
    assert start_cbs == ["mode:id_card", "mode:passport_photo", "mode:form_upload"]
    assert "cfg:open" not in start_cbs and "cfg:privacy" not in start_cbs

    _check_markup_callback_lengths(start_menu_keyboard(JobMode.FORM_UPLOAD, "ssc"))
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
        ed_kb = session_editor_keyboard(sess, prefs)
        _check_markup_callback_lengths(ed_kb)
        first_row_cbs = [b.callback_data for b in ed_kb.inline_keyboard[0]]
        assert first_row_cbs == ["mode:id_card", "mode:passport_photo", "mode:form_upload"]
        last_row_cbs = [b.callback_data for b in ed_kb.inline_keyboard[-1]]
        if mode in {JobMode.ID_CARD, JobMode.PASSPORT_PHOTO}:
            assert last_row_cbs == ["act:print"]
        else:
            assert last_row_cbs == ["fm_exp:send"]
        all_cbs = [b.callback_data for row in ed_kb.inline_keyboard for b in row]
        assert "act:wipe" not in all_cbs
        assert "more:open" in all_cbs
        if mode == JobMode.PASSPORT_PHOTO:
            assert "ped:strip" in all_cbs

        # Verify More options drawer expands secondary tools cleanly
        sess.show_more_options = True
        more_kb = session_editor_keyboard(sess, prefs)
        _check_markup_callback_lengths(more_kb)
        more_cbs = [b.callback_data for row in more_kb.inline_keyboard for b in row]
        assert "more:close" in more_cbs

        if mode == JobMode.FORM_UPLOAD:
            sess.show_more_options = False
            sess.form_slot_key = "signature"
            _check_markup_callback_lengths(session_editor_keyboard(sess, prefs))
            sess.show_more_options = True
            _check_markup_callback_lengths(session_editor_keyboard(sess, prefs))

        banner = tmp_path / f"banner_{mode.value}.png"
        _create_studio_banner_png(banner, mode)
        assert banner.exists() and banner.stat().st_size > 1000
        assert build_studio_home_caption(sess)


def test_menu_commands_and_chat_tracking(tmp_path) -> None:
    assert [c.command for c in MENU_COMMANDS] == ["start", "settings", "privacy", "wipe"]
    mgr = EphemeralSessionManager()
    mgr.track_chat_message(42, 100)
    mgr.track_chat_message(42, 101)
    mgr.track_chat_message(42, 100)
    assert mgr.pop_chat_messages(42) == [100, 101]
    assert mgr.pop_chat_messages(42) == []

    settings = Settings(bot_token="123456:TEST", prefs_db_path=tmp_path / "prefs.sqlite3")
    store = PreferencesStore(settings.prefs_db_path)
    dp = build_dispatcher(settings, mgr, store)
    assert dp is not None
    assert len(dp.sub_routers) == 3
