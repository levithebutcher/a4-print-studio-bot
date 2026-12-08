from __future__ import annotations

import asyncio
import contextlib

from aiogram import F, Router
from aiogram.enums import ChatAction
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message

from bot.handlers.common import (
    PRIVACY_TEXT,
    cleanup_ephemeral_messages,
    export_and_send_form_file,
    export_and_send_print_files,
    send_ephemeral_status,
    send_or_update_preview,
    send_or_update_studio_home,
    track_chat_msg,
    track_ephemeral,
    try_react,
    wipe_entire_chat,
)
from bot.handlers.states import PrintBotStates
from bot.keyboards import (
    custom_spec_prompt_keyboard,
    form_preset_picker_keyboard,
    name_date_prompt_keyboard,
    passport_more_sizes_keyboard,
    session_editor_keyboard,
    settings_keyboard,
    start_menu_keyboard,
)
from bot.models import (
    AttireStyle,
    CropMode,
    CutGuideStyle,
    EnhancementMode,
    IdLayout,
    JobMode,
    PassportBgMode,
    PhotoFitMode,
    SignatureInkMode,
)
from bot.pdf.extractor import extract_eaadhaar_front_back
from bot.pdf.layouts import max_passport_capacity_auto
from bot.presets.registry import get_preset_registry, parse_custom_print_size_mm, parse_custom_spec
from bot.privacy import EphemeralSessionManager, secure_wipe_file
from bot.service import process_raw_image_sync, reprocess_existing_asset_sync, resolve_passport_size
from bot.storage import PreferencesStore
from bot.vision.quality import load_image_exif_clean, save_clean_image

router = Router(name="callbacks")

_ENHANCE_CYCLE = [
    EnhancementMode.AUTO,
    EnhancementMode.NATURAL,
    EnhancementMode.SCAN_PRO,
    EnhancementMode.BW_PHOTOCOPY,
    EnhancementMode.RAW,
]

_CUT_CYCLE = [
    CutGuideStyle.THIN_BORDER,
    CutGuideStyle.DASHED_BOX,
    CutGuideStyle.CROP_MARKS,
    CutGuideStyle.NONE,
]


@router.callback_query(F.data.startswith("mode:"))
async def cb_select_mode(
    call: CallbackQuery,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    await state.clear()
    chat_id = call.message.chat.id
    mode_val = call.data.split(":", 1)[1]
    mode = JobMode(mode_val)

    async with session_mgr.get_lock(chat_id):
        old_sess = session_mgr.get_session(chat_id)
        if old_sess is not None:
            await cleanup_ephemeral_messages(call.bot, chat_id, old_sess)
            # Seamless 1-tap mode switch when switching single-photo modes with an uploaded portrait
            if (
                old_sess.assets
                and {old_sess.mode, mode} <= {JobMode.PASSPORT_PHOTO, JobMode.FORM_UPLOAD}
                and old_sess.mode != mode
            ):
                old_sess.mode = mode
                old_sess.show_more_options = False
                if mode == JobMode.FORM_UPLOAD:
                    old_sess.form_slot_key = "photo"
                old_sess.studio_card_message_id = call.message.message_id
                await call.answer(f"Switched to {'Photo Sheet' if mode == JobMode.PASSPORT_PHOTO else 'Exam Form'}")
                old_sess.assets[-1] = await asyncio.to_thread(
                    reprocess_existing_asset_sync,
                    old_sess.assets[-1],
                    old_sess,
                )
                old_sess.touch()
                await send_or_update_preview(
                    bot=call.bot,
                    chat_id=chat_id,
                    session=old_sess,
                    prefs_store=prefs_store,
                    edit_message=call.message,
                    session_mgr=session_mgr,
                )
                return

        keep_mid = call.message.message_id
        sess = session_mgr.create_session(chat_id, mode=mode)
        sess.studio_card_message_id = keep_mid
        await call.answer()
        await send_or_update_studio_home(
            bot=call.bot,
            chat_id=chat_id,
            session=sess,
            session_mgr=session_mgr,
            edit_message=call.message,
        )


@router.callback_query(F.data.startswith("more:"))
async def cb_toggle_more_options(
    call: CallbackQuery,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    chat_id = call.message.chat.id
    session = session_mgr.get_session(chat_id)
    if session is None or not session.assets:
        await call.answer("Session expired — send a photo again.", show_alert=True)
        return
    action = call.data.split(":", 1)[1]
    session.show_more_options = action == "open"
    prefs = await prefs_store.get(chat_id)
    with contextlib.suppress(Exception):
        await call.message.edit_reply_markup(reply_markup=session_editor_keyboard(session, prefs))
    await call.answer()


@router.callback_query(F.data.startswith("cfg:"))
async def cb_settings(call: CallbackQuery, prefs_store: PreferencesStore) -> None:
    action = call.data.split(":", 1)[1]
    chat_id = call.message.chat.id

    if action == "privacy":
        await call.message.answer(PRIVACY_TEXT)
        await call.answer()
        return

    if action == "close":
        with contextlib.suppress(Exception):
            await call.message.delete()
        await call.answer("Saved")
        return

    prefs = await prefs_store.get(chat_id)
    if action == "open":
        await call.message.answer(
            "⚙️ <b>Print & Privacy Preferences</b>\nOnly your print preferences are saved — never your documents.",
            reply_markup=settings_keyboard(prefs),
        )
        await call.answer()
        return

    if action == "dpi":
        prefs.default_dpi = 600 if prefs.default_dpi == 300 else 300
    elif action == "cut":
        idx = (_CUT_CYCLE.index(prefs.cut_guides) + 1) % len(_CUT_CYCLE)
        prefs.cut_guides = _CUT_CYCLE[idx]
    elif action == "corners":
        prefs.rounded_corners = not prefs.rounded_corners
    elif action == "png":
        prefs.also_send_png = not prefs.also_send_png
    elif action == "autodel":
        cycle = [0, 300, 900]
        cur = prefs.auto_delete_output_sec if prefs.auto_delete_output_sec in cycle else 0
        prefs.auto_delete_output_sec = cycle[(cycle.index(cur) + 1) % len(cycle)]
    elif action == "dx_minus":
        prefs.duplex_offset_x_mm = round(max(-8.0, prefs.duplex_offset_x_mm - 0.5), 2)
    elif action == "dx_plus":
        prefs.duplex_offset_x_mm = round(min(8.0, prefs.duplex_offset_x_mm + 0.5), 2)
    elif action == "dy_minus":
        prefs.duplex_offset_y_mm = round(max(-8.0, prefs.duplex_offset_y_mm - 0.5), 2)
    elif action == "dy_plus":
        prefs.duplex_offset_y_mm = round(min(8.0, prefs.duplex_offset_y_mm + 0.5), 2)
    elif action == "dx_reset":
        prefs.duplex_offset_x_mm = 0.0
        prefs.duplex_offset_y_mm = 0.0

    await prefs_store.save(chat_id, prefs)
    with contextlib.suppress(Exception):
        await call.message.edit_reply_markup(reply_markup=settings_keyboard(prefs))
    await call.answer("Updated")


@router.callback_query(F.data.startswith("idlay:"))
async def cb_id_layout(
    call: CallbackQuery,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    async with session_mgr.get_lock(call.message.chat.id):
        session = session_mgr.get_session(call.message.chat.id)
        if session is None or not session.assets:
            await call.answer("Session expired — send a photo again.", show_alert=True)
            return

        layout_val = call.data.split(":", 1)[1]
        session.id_layout = IdLayout(layout_val)
        await call.answer("Updating layout...")
        await send_or_update_preview(
            bot=call.bot,
            chat_id=call.message.chat.id,
            session=session,
            prefs_store=prefs_store,
            edit_message=call.message,
        )


@router.callback_query(F.data.startswith("pp_more:"))
async def cb_passport_more_sizes(
    call: CallbackQuery,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    session = session_mgr.get_session(call.message.chat.id)
    if session is None:
        await call.answer("Session expired.", show_alert=True)
        return
    action = call.data.split(":", 1)[1]
    prefs = await prefs_store.get(call.message.chat.id)
    if action == "open":
        with contextlib.suppress(Exception):
            await call.message.edit_reply_markup(
                reply_markup=passport_more_sizes_keyboard(
                    session.passport_size_key,
                    has_custom=session.custom_print_size_mm is not None,
                )
            )
    else:
        with contextlib.suppress(Exception):
            await call.message.edit_reply_markup(
                reply_markup=session_editor_keyboard(session, prefs)
            )
    await call.answer()


@router.callback_query(F.data.startswith("pp_cust:"))
async def cb_passport_custom_size(
    call: CallbackQuery,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.set_state(PrintBotStates.waiting_custom_print_size)
    await call.answer()
    session = session_mgr.get_session(call.message.chat.id)
    sent = await call.message.answer(
        "✏️ <b>Enter Custom Print Photo Size</b>\n"
        "<blockquote>• <code>35x45mm</code> — Passport\n"
        "• <code>3.5x4.5cm</code> — Centimeters\n"
        "• <code>4x6in</code> or <code>5x7in</code> — Album Print\n"
        "• <code>50x70mm</code> — Custom Millimeters</blockquote>"
    )
    track_ephemeral(session, sent)


@router.message(PrintBotStates.waiting_custom_print_size, F.text)
async def handle_custom_print_size_reply(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    text = (message.text or "").strip()
    spec = parse_custom_print_size_mm(text)
    if spec is None:
        session = session_mgr.get_session(message.chat.id)
        sent = await message.answer(
            "⚠️ Could not parse size. Try e.g. <code>35x45mm</code>, <code>4x6in</code>, or <code>3.5x4.5cm</code>."
        )
        track_ephemeral(session, sent)
        return

    await state.clear()
    await try_react(message, "✅")
    async with session_mgr.get_lock(message.chat.id):
        session = session_mgr.get_session(message.chat.id)
        if session is None or not session.assets:
            await message.answer("⚠️ Session expired — send your photo again.")
            return
        await cleanup_ephemeral_messages(message.bot, message.chat.id, session)
        session.custom_print_size_mm = (spec.width_mm, spec.height_mm)
        cols, rows, _ = max_passport_capacity_auto(spec)
        max_fit = cols * rows
        if session.passport_count > max_fit and max_fit <= 4:
            session.passport_count = max_fit
        elif max_fit > 4 and session.passport_count < 4:
            session.passport_count = min(8, max_fit)
        if min(spec.width_mm, spec.height_mm) >= 90.0 and session.photo_fit_mode == PhotoFitMode.AUTO_FACE:
            session.photo_fit_mode = PhotoFitMode.FIT_WHOLE
        session.assets[0] = await asyncio.to_thread(reprocess_existing_asset_sync, session.assets[0], session)
        session.touch()
        await send_or_update_preview(
            bot=message.bot,
            chat_id=message.chat.id,
            session=session,
            prefs_store=prefs_store,
            reply_to_message=message,
        )


@router.callback_query(F.data.startswith("pfit:"))
async def cb_photo_fit_mode(
    call: CallbackQuery,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    async with session_mgr.get_lock(call.message.chat.id):
        session = session_mgr.get_session(call.message.chat.id)
        if session is None or not session.assets:
            await call.answer("Session expired — send a photo again.", show_alert=True)
            return
        session.photo_fit_mode = PhotoFitMode(call.data.split(":", 1)[1])
        session.photo_zoom = 1.0
        session.photo_pan_x = 0.0
        session.photo_pan_y = 0.0
        await call.answer("Updating framing...")
        session.assets[-1] = await asyncio.to_thread(reprocess_existing_asset_sync, session.assets[-1], session)
        session.touch()
        await send_or_update_preview(
            bot=call.bot,
            chat_id=call.message.chat.id,
            session=session,
            prefs_store=prefs_store,
            edit_message=call.message,
        )


@router.callback_query(F.data.startswith("pp_"))
async def cb_passport_controls(
    call: CallbackQuery,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    async with session_mgr.get_lock(call.message.chat.id):
        session = session_mgr.get_session(call.message.chat.id)
        if session is None or not session.assets:
            await call.answer("Session expired — send a photo again.", show_alert=True)
            return

        key, val = call.data.split(":", 1)
        await call.answer("Updating studio...")

        if key == "pp_sz":
            session.passport_size_key = val
            session.custom_print_size_mm = None
            spec = resolve_passport_size(session)
            cols, rows, _ = max_passport_capacity_auto(spec)
            max_fit = cols * rows
            if max_fit <= 4 and session.passport_count > max_fit:
                session.passport_count = max_fit
            elif max_fit > 4 and session.passport_count <= 2:
                session.passport_count = min(8, max_fit)
            if val in {"4x6", "5x7"} and session.photo_fit_mode == PhotoFitMode.AUTO_FACE:
                session.photo_fit_mode = PhotoFitMode.FIT_WHOLE
            elif val in {"35x45", "51x51", "25x35", "35x35"} and session.photo_fit_mode == PhotoFitMode.FIT_WHOLE:
                # Keep user's explicit choice unless coming from large print? Leave as user chose!
                pass
            updated = await asyncio.to_thread(reprocess_existing_asset_sync, session.assets[-1], session)
            session.assets[-1] = updated
        elif key == "pp_cnt":
            session.passport_count = int(val)
        elif key == "pp_bg":
            bg = PassportBgMode(val)
            session.passport_bg = bg
            updated = await asyncio.to_thread(
                reprocess_existing_asset_sync,
                session.assets[-1],
                session,
                passport_bg=bg,
            )
            session.assets[-1] = updated

        session.touch()
        await send_or_update_preview(
            bot=call.bot,
            chat_id=call.message.chat.id,
            session=session,
            prefs_store=prefs_store,
            edit_message=call.message,
        )


@router.callback_query(F.data.startswith("ped:"))
async def cb_photo_studio_edit(
    call: CallbackQuery,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    async with session_mgr.get_lock(call.message.chat.id):
        session = session_mgr.get_session(call.message.chat.id)
        if session is None or not session.assets:
            await call.answer("Session expired — send a photo again.", show_alert=True)
            return

        action = call.data.split(":", 1)[1]
        if action == "strip":
            if session.photo_name_date:
                session.photo_name_date = None
                await call.answer("Cleared Name/Date strip")
                session.assets[-1] = await asyncio.to_thread(
                    reprocess_existing_asset_sync,
                    session.assets[-1],
                    session,
                    name_date_strip=None,
                )
                session.touch()
                await send_or_update_preview(
                    bot=call.bot,
                    chat_id=call.message.chat.id,
                    session=session,
                    prefs_store=prefs_store,
                    edit_message=call.message,
                )
            else:
                await state.set_state(PrintBotStates.waiting_name_date_text)
                await state.update_data(preview_msg_id=call.message.message_id)
                await call.answer()
                sent = await call.message.answer(
                    "🏷️ <b>Add Name / Date Strip</b>\n"
                    "<blockquote>Reply with your Name (e.g. <code>RAHUL SHARMA</code>) or <code>NAME | DATE</code> "
                    "to print at the bottom of your photo:</blockquote>",
                    reply_markup=name_date_prompt_keyboard(),
                )
                track_ephemeral(session, sent, session_mgr=session_mgr)
            return

        if action == "zin":
            session.photo_zoom = round(min(1.75, session.photo_zoom + 0.15), 2)
        elif action == "zout":
            session.photo_zoom = round(max(0.55, session.photo_zoom - 0.15), 2)
        elif action == "up":
            session.photo_pan_y = round(min(0.36, session.photo_pan_y + 0.06), 2)
        elif action == "down":
            session.photo_pan_y = round(max(-0.36, session.photo_pan_y - 0.06), 2)
        elif action == "left":
            session.photo_pan_x = round(min(0.36, session.photo_pan_x + 0.06), 2)
        elif action == "right":
            session.photo_pan_x = round(max(-0.36, session.photo_pan_x - 0.06), 2)
        elif action == "bplus":
            session.photo_brightness = min(45, session.photo_brightness + 10)
        elif action == "bminus":
            session.photo_brightness = max(-45, session.photo_brightness - 10)
        elif action == "cplus":
            session.photo_contrast = round(min(1.45, session.photo_contrast + 0.12), 2)
        elif action == "cminus":
            session.photo_contrast = round(max(0.70, session.photo_contrast - 0.12), 2)
        elif action == "studio":
            session.studio_enhance = not session.studio_enhance
        elif action == "align":
            session.align_pose = not session.align_pose
        elif action == "attire":
            session.attire_style = AttireStyle.NONE
        elif action == "reset":
            session.photo_zoom = 1.0
            session.photo_pan_x = 0.0
            session.photo_pan_y = 0.0
            session.photo_brightness = 0
            session.photo_contrast = 1.0
            session.photo_name_date = None
            session.passport_bg = PassportBgMode.ORIGINAL
            session.studio_enhance = True
            session.align_pose = True
            session.attire_style = AttireStyle.NONE

        await call.answer("Updating...")
        session.assets[-1] = await asyncio.to_thread(
            reprocess_existing_asset_sync,
            session.assets[-1],
            session,
            passport_bg=session.passport_bg,
            name_date_strip=session.photo_name_date,
        )
        session.touch()
        await send_or_update_preview(
            bot=call.bot,
            chat_id=call.message.chat.id,
            session=session,
            prefs_store=prefs_store,
            edit_message=call.message,
        )


@router.message(PrintBotStates.waiting_name_date_text, F.text)
async def handle_name_date_reply(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    text = (message.text or "").strip()
    await state.clear()
    await try_react(message, "✅")
    with contextlib.suppress(Exception):
        await message.delete()
    async with session_mgr.get_lock(message.chat.id):
        session = session_mgr.get_session(message.chat.id)
        if session is None or not session.assets:
            await message.answer("⚠️ Session expired — send your photo again.")
            return
        await cleanup_ephemeral_messages(message.bot, message.chat.id, session)

        session.photo_name_date = text[:48]
        session.assets[-1] = await asyncio.to_thread(
            reprocess_existing_asset_sync,
            session.assets[-1],
            session,
            name_date_strip=session.photo_name_date,
        )
        session.touch()
        await send_or_update_preview(
            bot=message.bot,
            chat_id=message.chat.id,
            session=session,
            prefs_store=prefs_store,
            session_mgr=session_mgr,
        )


@router.callback_query(F.data.startswith("fm_"))
async def cb_form_upload_controls(
    call: CallbackQuery,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    chat_id = call.message.chat.id
    async with session_mgr.get_lock(chat_id):
        session = session_mgr.get_or_create_session(chat_id, default_mode=JobMode.FORM_UPLOAD)
        prefix, val = call.data.split(":", 1)
        prefs = await prefs_store.get(chat_id)

        if prefix == "fm_pick":
            if val == "open":
                with contextlib.suppress(Exception):
                    await call.message.edit_reply_markup(
                        reply_markup=form_preset_picker_keyboard(session.form_preset_id)
                    )
                await call.answer()
            else:
                if session.assets:
                    with contextlib.suppress(Exception):
                        await call.message.edit_reply_markup(
                            reply_markup=session_editor_keyboard(session, prefs)
                        )
                else:
                    with contextlib.suppress(Exception):
                        await call.message.edit_reply_markup(
                            reply_markup=start_menu_keyboard(session.mode, session.form_preset_id)
                        )
                await call.answer()
            return

        if prefix == "fm_cust":
            await state.set_state(PrintBotStates.waiting_custom_form_spec)
            await call.answer()
            sent = await call.message.answer(
                "✏️ <b>Enter Custom Dimensions &amp; KB Limit</b>\n"
                "<blockquote>• <code>200x230 20-50kb</code> — Exam Portrait\n"
                "• <code>140x60 10-20kb jpg</code> — Signature\n"
                "• <code>3.5x4.5cm 50kb 200dpi</code> — Centimeters\n"
                "• <code>600x600 100kb png</code> — Square PNG</blockquote>\n"
                "<i>Tap a quick template below to copy &amp; edit:</i>",
                reply_markup=custom_spec_prompt_keyboard(),
            )
            track_ephemeral(session, sent, session_mgr=session_mgr)
            return

        if prefix == "fm_srch":
            await state.set_state(PrintBotStates.waiting_preset_search)
            await call.answer()
            sent = await call.message.answer(
                "🔍 <b>Search Exam / Portal Preset</b>\n"
                "<blockquote>Type the portal name (e.g. <code>ssc</code>, <code>neet</code>, <code>pan</code>, <code>upsc</code>, <code>ibps</code>).</blockquote>"
            )
            track_ephemeral(session, sent, session_mgr=session_mgr)
            return

        if prefix == "fm_pre":
            session.mode = JobMode.FORM_UPLOAD
            session.form_preset_id = val
            session.custom_slot_spec_json = None
            session.studio_card_message_id = call.message.message_id
            reg = get_preset_registry()
            preset = reg.get(val)
            if preset and session.form_slot_key not in preset.slots:
                session.form_slot_key = next(iter(preset.slots.keys()))
            if not session.assets:
                await call.answer(f"Selected {preset.short_name if preset else val}")
                await send_or_update_studio_home(
                    bot=call.bot,
                    chat_id=chat_id,
                    session=session,
                    session_mgr=session_mgr,
                    edit_message=call.message,
                )
                return
            await call.answer(f"Switched to {preset.short_name if preset else val}")
            session.assets[-1] = await asyncio.to_thread(reprocess_existing_asset_sync, session.assets[-1], session)
            session.touch()
            await send_or_update_preview(
                bot=call.bot,
                chat_id=chat_id,
                session=session,
                prefs_store=prefs_store,
                edit_message=call.message,
            )
            return

        if not session.assets:
            await call.answer("Send a photo or signature first.", show_alert=True)
            return

        if prefix == "fm_slot":
            session.form_slot_key = val
            await call.answer(f"Switched to {val}")
            session.assets[-1] = await asyncio.to_thread(reprocess_existing_asset_sync, session.assets[-1], session)
            session.touch()
            await send_or_update_preview(
                bot=call.bot,
                chat_id=chat_id,
                session=session,
                prefs_store=prefs_store,
                edit_message=call.message,
            )
            return

        if prefix == "fm_ink":
            ink = SignatureInkMode(val)
            session.signature_ink_mode = ink
            await call.answer(f"Ink: {ink.value.replace('_', ' ')}")
            session.assets[-1] = await asyncio.to_thread(
                reprocess_existing_asset_sync,
                session.assets[-1],
                session,
                ink_mode=ink,
            )
            session.touch()
            await send_or_update_preview(
                bot=call.bot,
                chat_id=chat_id,
                session=session,
                prefs_store=prefs_store,
                edit_message=call.message,
            )
            return

        if prefix == "fm_exp":
            await call.answer("Generating exact-KB upload file...")
            with contextlib.suppress(Exception):
                await call.bot.send_chat_action(chat_id=chat_id, action=ChatAction.UPLOAD_DOCUMENT)
            await export_and_send_form_file(
                bot=call.bot,
                chat_id=chat_id,
                session=session,
                prefs_store=prefs_store,
                session_mgr=session_mgr,
            )
            await cleanup_ephemeral_messages(call.bot, chat_id, session)


@router.message(PrintBotStates.waiting_custom_form_spec, F.text)
async def handle_custom_form_spec_reply(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    text = (message.text or "").strip()
    session = session_mgr.get_or_create_session(message.chat.id, default_mode=JobMode.FORM_UPLOAD)
    is_sig = session.form_slot_key in {"signature", "thumb", "declaration"}
    spec = parse_custom_spec(text, is_signature=is_sig)
    if spec is None:
        sent = await message.answer(
            "⚠️ Could not read dimensions. Try e.g. <code>200x230 20-50kb</code> or <code>3.5x4.5cm 50kb</code>."
        )
        track_ephemeral(session, sent)
        return

    await state.clear()
    await try_react(message, "✅")
    with contextlib.suppress(Exception):
        await message.delete()
    await cleanup_ephemeral_messages(message.bot, message.chat.id, session)
    session.mode = JobMode.FORM_UPLOAD
    session.custom_slot_spec_json = spec.model_dump_json()

    if not session.assets:
        await send_or_update_studio_home(
            bot=message.bot,
            chat_id=message.chat.id,
            session=session,
            session_mgr=session_mgr,
            custom_caption=(
                f"✅ <b>Custom Rule Applied:</b> <code>{spec.hint}</code>\n"
                "<blockquote>Now send your <b>photo or signature</b> below!</blockquote>"
            ),
        )
        return

    session.assets[-1] = await asyncio.to_thread(reprocess_existing_asset_sync, session.assets[-1], session)
    await send_or_update_preview(
        bot=message.bot,
        chat_id=message.chat.id,
        session=session,
        prefs_store=prefs_store,
        session_mgr=session_mgr,
    )


@router.message(PrintBotStates.waiting_preset_search, F.text)
async def handle_preset_search_reply(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    query = (message.text or "").strip()
    reg = get_preset_registry()
    matches = reg.search(query)
    await state.clear()
    with contextlib.suppress(Exception):
        await message.delete()
    session = session_mgr.get_or_create_session(message.chat.id, default_mode=JobMode.FORM_UPLOAD)
    await cleanup_ephemeral_messages(message.bot, message.chat.id, session)
    if not matches:
        sent = await message.answer(
            f"🔍 No built-in preset matched <b>{query}</b>.\n"
            "<blockquote>Pick one below or tap ✏️ Custom:</blockquote>",
            reply_markup=form_preset_picker_keyboard(),
        )
        track_ephemeral(session, sent, session_mgr=session_mgr)
        return

    await try_react(message, "✅")
    best = matches[0]
    session.mode = JobMode.FORM_UPLOAD
    session.form_preset_id = best.id
    session.custom_slot_spec_json = None
    if session.form_slot_key not in best.slots:
        session.form_slot_key = next(iter(best.slots.keys()))

    if not session.assets:
        await send_or_update_studio_home(
            bot=message.bot,
            chat_id=message.chat.id,
            session=session,
            session_mgr=session_mgr,
        )
        return

    session.assets[-1] = await asyncio.to_thread(reprocess_existing_asset_sync, session.assets[-1], session)
    await send_or_update_preview(
        bot=message.bot,
        chat_id=message.chat.id,
        session=session,
        prefs_store=prefs_store,
        session_mgr=session_mgr,
    )


@router.callback_query(F.data.startswith("enh:"))
async def cb_set_enhance(
    call: CallbackQuery,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    session = session_mgr.get_session(call.message.chat.id)
    if session is None or not session.assets:
        await call.answer("Session expired.", show_alert=True)
        return
    mode = EnhancementMode(call.data.split(":", 1)[1])
    session.enhance_override = mode
    await call.answer(f"Applying {mode.value}...")
    new_assets = []
    for asset in session.assets:
        new_assets.append(
            await asyncio.to_thread(reprocess_existing_asset_sync, asset, session, enhance_mode=mode)
        )
    session.assets = new_assets
    await send_or_update_preview(
        bot=call.bot,
        chat_id=call.message.chat.id,
        session=session,
        prefs_store=prefs_store,
        edit_message=call.message,
    )


@router.callback_query(F.data.startswith("act:"))
async def cb_actions(
    call: CallbackQuery,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    chat_id = call.message.chat.id
    action = call.data.split(":", 1)[1]

    async with session_mgr.get_lock(chat_id):
        if action in {"wipe", "wipe_all"}:
            await state.clear()
            await wipe_entire_chat(
                call.bot,
                chat_id,
                session_mgr,
                extra_message_ids=[call.message.message_id],
            )
            await call.answer("Chat & files wiped clean!", show_alert=False)
            sent = await call.bot.send_message(
                chat_id=chat_id,
                text="🔒 <b>Chat &amp; Workspace Wiped Clean</b>",
            )
            async def _wipe_toast(msg: Message) -> None:
                await asyncio.sleep(3.5)
                with contextlib.suppress(Exception):
                    await msg.delete()
            asyncio.create_task(_wipe_toast(sent))
            return

        session = session_mgr.get_session(chat_id)
        if session is None or not session.assets:
            await call.answer("Session expired — send a photo again.", show_alert=True)
            return

        if action == "print":
            await call.answer("Generating calibrated A4 PDF...")
            with contextlib.suppress(Exception):
                await call.bot.send_chat_action(chat_id=chat_id, action=ChatAction.UPLOAD_DOCUMENT)
            await export_and_send_print_files(
                bot=call.bot,
                chat_id=chat_id,
                session=session,
                prefs_store=prefs_store,
                session_mgr=session_mgr,
            )
            await cleanup_ephemeral_messages(call.bot, chat_id, session)
            return

        if action == "print_pin":
            await state.set_state(PrintBotStates.waiting_output_pin)
            await call.answer()
            sent = await call.message.answer(
                "🔐 <b>PDF Lock PIN</b>\n"
                "<blockquote>Reply with a 4–12 character PIN/password to encrypt your output A4 PDF.</blockquote>"
            )
            track_ephemeral(session, sent, session_mgr=session_mgr)
            return

        if action == "add_back":
            await state.set_state(PrintBotStates.waiting_back_side)
            await call.answer()
            sent = await call.message.answer(
                "📸 <b>Add Card Back Side</b>\n"
                "<blockquote>Send the <b>Back Side</b> photo of your ID card now.</blockquote>"
            )
            track_ephemeral(session, sent, session_mgr=session_mgr)
            return
        elif action == "swap" and len(session.assets) >= 2:
            session.assets[0], session.assets[1] = session.assets[1], session.assets[0]
            await call.answer("Swapped Front & Back")
        elif action == "rotate":
            target = session.active_asset
            if target is not None:
                new_rot = (target.rotation_deg + 90) % 360
                updated = await asyncio.to_thread(
                    reprocess_existing_asset_sync,
                    target,
                    session,
                    rotation_deg=new_rot,
                )
                session.assets[-1] = updated
            await call.answer("Rotated 90°")
        elif action == "toggle_crop":
            target = session.active_asset
            if target is not None:
                next_crop = (
                    CropMode.SMART_FIT
                    if target.crop_mode == CropMode.AUTO_PERSPECTIVE
                    else CropMode.AUTO_PERSPECTIVE
                )
                updated = await asyncio.to_thread(
                    reprocess_existing_asset_sync,
                    target,
                    session,
                    crop_mode=next_crop,
                )
                session.assets[-1] = updated
            await call.answer("Switched crop mode")
        elif action == "enh_cycle":
            cur = session.active_asset.enhance_mode if session.active_asset else EnhancementMode.AUTO
            next_enh = _ENHANCE_CYCLE[(_ENHANCE_CYCLE.index(cur) + 1) % len(_ENHANCE_CYCLE)]
            session.enhance_override = next_enh
            new_assets = []
            for asset in session.assets:
                new_assets.append(
                    await asyncio.to_thread(reprocess_existing_asset_sync, asset, session, enhance_mode=next_enh)
                )
            session.assets = new_assets
            await call.answer(f"Enhance: {next_enh.value}")
        elif action == "cut_cycle":
            prefs = await prefs_store.get(chat_id)
            cur = session.cut_guides_override or prefs.cut_guides
            session.cut_guides_override = _CUT_CYCLE[(_CUT_CYCLE.index(cur) + 1) % len(_CUT_CYCLE)]
            await call.answer(f"Cut guides: {session.cut_guides_override.value}")
        else:
            await call.answer()
            return

        session.touch()
        await send_or_update_preview(
            bot=call.bot,
            chat_id=chat_id,
            session=session,
            prefs_store=prefs_store,
            edit_message=call.message,
        )


@router.message(PrintBotStates.waiting_output_pin, F.text)
async def handle_output_pin_reply(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    pin = (message.text or "").strip()
    await state.clear()
    await try_react(message, "🔐")
    with contextlib.suppress(Exception):
        await message.delete()
    session = session_mgr.get_session(message.chat.id)
    if session is None or not session.assets:
        await message.answer("⚠️ Session expired — please send your photo again.")
        return
    await cleanup_ephemeral_messages(message.bot, message.chat.id, session)
    if len(pin) < 3:
        sent = await message.answer("⚠️ PIN too short (use at least 3 characters). Sending unlocked PDF instead.")
        track_ephemeral(session, sent, session_mgr=session_mgr)
        pin = None

    with contextlib.suppress(Exception):
        await message.bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.UPLOAD_DOCUMENT)

    await export_and_send_print_files(
        bot=message.bot,
        chat_id=message.chat.id,
        session=session,
        prefs_store=prefs_store,
        session_mgr=session_mgr,
        pdf_password=pin,
    )
    await cleanup_ephemeral_messages(message.bot, message.chat.id, session)


@router.callback_query(F.data.startswith("pdf_opt:"))
async def cb_pdf_options(
    call: CallbackQuery,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    choice = call.data.split(":", 1)[1]
    session = session_mgr.get_session(call.message.chat.id)
    if session is None or not session.assets:
        await call.answer("Session expired.", show_alert=True)
        return

    if choice == "full":
        with contextlib.suppress(Exception):
            await call.message.delete()
        await call.answer("Kept full page")
        return

    first_raw = session.assets[0].raw_path
    page_bgr = await asyncio.to_thread(load_image_exif_clean, first_raw)
    pair = await asyncio.to_thread(extract_eaadhaar_front_back, page_bgr)
    if pair is None:
        await call.answer("Could not detect e-Aadhaar card cutout on page 1.", show_alert=True)
        return

    session.mode = JobMode.ID_CARD
    session.assets.clear()
    for lbl, bgr in (("Front", pair[0]), ("Back", pair[1])):
        tmp = session.workspace_dir / f"ea_{lbl.lower()}.png"
        await asyncio.to_thread(save_clean_image, bgr, tmp)
        asset = await asyncio.to_thread(
            process_raw_image_sync,
            raw_path=tmp,
            workspace_dir=session.workspace_dir,
            mode=JobMode.ID_CARD,
            enhance_mode=EnhancementMode.NATURAL,
            crop_mode=CropMode.SMART_FIT,
            label=lbl,
        )
        session.assets.append(asset)
        secure_wipe_file(tmp)

    with contextlib.suppress(Exception):
        await call.message.delete()
    await call.answer("Extracted Front + Back cards!")
    await send_or_update_preview(
        bot=call.bot,
        chat_id=call.message.chat.id,
        session=session,
        prefs_store=prefs_store,
        reply_to_message=call.message,
    )
