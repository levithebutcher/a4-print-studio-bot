from __future__ import annotations

import asyncio
import contextlib
import logging

from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter
from aiogram.types import FSInputFile, InputMediaPhoto, Message, ReactionTypeEmoji

from bot.keyboards import output_followup_keyboard, session_editor_keyboard
from bot.models import JobMode, PrintSession
from bot.privacy import EphemeralSessionManager, secure_wipe_file
from bot.service import build_form_upload_output_sync, build_session_output_sync, resolve_form_slot
from bot.storage import PreferencesStore

logger = logging.getLogger(__name__)

PRIVACY_TEXT = (
    "🔒 <b>Privacy &amp; Zero-Retention Guarantee</b>\n"
    "<blockquote>• <b>100% Local Processing:</b> Photos, ID cards, signatures &amp; PDFs never leave this server or go to external AI clouds.\n"
    "• <b>Zero Disk Retention:</b> Uploaded files and passwords live only in an isolated temp workspace and wipe automatically.\n"
    "• <b>Metadata Stripped:</b> EXIF/GPS tags &amp; PDF author info are erased before export.</blockquote>\n"
    "<blockquote expandable>🛡️ <b>Cyber Cafe Safety Controls</b>\n"
    "• Turn on <i>Auto-Delete Bot Output</i> in /settings (5m or 15m) on shared PCs.\n"
    "• Tap <b>🗑️ Delete Output &amp; Wipe Session</b> on any delivered file, or run /wipe anytime to clear previews, prompts &amp; temp files.</blockquote>"
)


async def try_react(message: Message | None, emoji: str = "⚡") -> None:
    """Best-effort emoji reaction to acknowledge user input without cluttering chat."""
    if message is None:
        return
    with contextlib.suppress(Exception):
        await message.react([ReactionTypeEmoji(emoji=emoji)])


def track_ephemeral(session: PrintSession | None, msg: Message | None) -> None:
    """Track temporary prompt/status messages so they can be auto-cleaned cleanly."""
    if session is not None and msg is not None and msg.message_id not in session.ephemeral_message_ids:
        session.ephemeral_message_ids.append(msg.message_id)


async def cleanup_ephemeral_messages(bot: Bot, chat_id: int, session: PrintSession | None) -> None:
    """Delete tracked temporary prompts/progress cards from the chat."""
    if session is None or not session.ephemeral_message_ids:
        return
    ids = list(session.ephemeral_message_ids)
    session.ephemeral_message_ids.clear()
    for mid in ids:
        with contextlib.suppress(Exception):
            await bot.delete_message(chat_id=chat_id, message_id=mid)


async def cleanup_preview_messages(
    bot: Bot,
    chat_id: int,
    session: PrintSession | None,
    keep_message_id: int | None = None,
) -> None:
    """Delete older preview cards in this session to keep the chat clean."""
    if session is None or not session.preview_message_ids:
        return
    remaining: list[int] = []
    for mid in session.preview_message_ids:
        if keep_message_id is not None and mid == keep_message_id:
            remaining.append(mid)
            continue
        with contextlib.suppress(Exception):
            await bot.delete_message(chat_id=chat_id, message_id=mid)
    session.preview_message_ids = remaining


async def send_ephemeral_status(
    bot: Bot,
    chat_id: int,
    session: PrintSession | None,
    text: str,
    reply_to_message: Message | None = None,
) -> Message | None:
    """Send a temporary progress/prompt card and track it for automatic cleanup."""
    try:
        if reply_to_message is not None:
            sent = await reply_to_message.answer(text)
        else:
            sent = await bot.send_message(chat_id=chat_id, text=text)
        track_ephemeral(session, sent)
        return sent
    except Exception:
        return None


async def send_or_update_preview(
    bot: Bot,
    chat_id: int,
    session: PrintSession,
    prefs_store: PreferencesStore,
    reply_to_message: Message | None = None,
    edit_message: Message | None = None,
) -> None:
    """Render an updated preview (A4 sheet or Form Upload studio card) and edit or send it."""
    prefs = await prefs_store.get(chat_id)
    markup = session_editor_keyboard(session, prefs)

    if session.mode == JobMode.FORM_UPLOAD:
        form_bundle = await asyncio.to_thread(build_form_upload_output_sync, session)
        preview_path = form_bundle.preview_png_path
        temp_extra = form_bundle.export_result.file_path
        caption = (
            f"{form_bundle.summary_text}\n"
            "<i>Use the controls below to tune framing, background, or KB/px target, then tap Download.</i>"
        )
        pdf_temp = None
    else:
        bundle = await asyncio.to_thread(
            build_session_output_sync,
            session,
            prefs,
            False,
            None,
            session.mode == JobMode.PASSPORT_PHOTO,
        )
        preview_path = bundle.preview_png_path
        pdf_temp = bundle.pdf_path
        temp_extra = None
        caption = (
            f"{bundle.summary_text}\n"
            "<i>Print PDF at <b>Actual Size (100%)</b> on A4 for exact millimeter accuracy.</i>"
        )

    try:
        if edit_message is not None:
            try:
                await edit_message.edit_media(
                    media=InputMediaPhoto(
                        media=FSInputFile(preview_path),
                        caption=caption,
                    ),
                    reply_markup=markup,
                )
                await cleanup_ephemeral_messages(bot, chat_id, session)
                return
            except TelegramBadRequest as exc:
                if "message is not modified" in str(exc).lower():
                    await cleanup_ephemeral_messages(bot, chat_id, session)
                    return
                logger.debug("edit_media fallback to new message: %s", exc)

        photo_file = FSInputFile(preview_path)
        if reply_to_message is not None:
            sent = await reply_to_message.answer_photo(photo=photo_file, caption=caption, reply_markup=markup)
        else:
            sent = await bot.send_photo(chat_id=chat_id, photo=photo_file, caption=caption, reply_markup=markup)
        old_keep = sent.message_id
        session.preview_message_ids.append(sent.message_id)
        await cleanup_ephemeral_messages(bot, chat_id, session)
        await cleanup_preview_messages(bot, chat_id, session, keep_message_id=old_keep)
    except TelegramRetryAfter as exc:
        await asyncio.sleep(exc.retry_after)
    finally:
        if pdf_temp is not None:
            secure_wipe_file(pdf_temp)
        if temp_extra is not None:
            secure_wipe_file(temp_extra)
        secure_wipe_file(preview_path)


async def _schedule_message_autodelete(bot: Bot, chat_id: int, message_ids: list[int], delay_sec: int) -> None:
    if delay_sec <= 0 or not message_ids:
        return
    await asyncio.sleep(delay_sec)
    for mid in message_ids:
        with contextlib.suppress(Exception):
            await bot.delete_message(chat_id=chat_id, message_id=mid)


async def export_and_send_form_file(
    bot: Bot,
    chat_id: int,
    session: PrintSession,
    prefs_store: PreferencesStore,
) -> None:
    """Export and send the exact-pixel, exact-KB form photo/signature as a Document (no Telegram re-compression)."""
    prefs = await prefs_store.get(chat_id)
    preset_name, slot_spec, _ = resolve_form_slot(session)
    form_bundle = await asyncio.to_thread(build_form_upload_output_sync, session)
    res = form_bundle.export_result

    ext = "png" if res.format == "PNG" else "jpg"
    safe_prefix = "Signature" if session.form_slot_key in {"signature", "thumb", "declaration"} else "Photo"
    filename = f"{safe_prefix}_{res.width_px}x{res.height_px}_{round(res.size_kb)}KB.{ext}"

    caption = (
        f"✅ <b>Upload-Ready {slot_spec.label}</b>\n"
        f"<blockquote>🏛️ <b>Portal:</b> {preset_name}\n"
        f"📐 <b>Dimensions:</b> {res.width_px} × {res.height_px} px ({res.dpi} DPI)\n"
        f"📦 <b>File Size:</b> {res.size_kb:.1f} KB (Target: {slot_spec.min_kb:g}–{slot_spec.max_kb:g} KB {res.format})</blockquote>\n"
        "<i>Sent uncompressed as a Document so dimensions and KB stay exact for portal upload.</i>"
    )
    if res.warnings:
        warn_lines = "\n".join(f"⚠️ {w}" for w in res.warnings)
        caption += f"\n<blockquote expandable>{warn_lines}</blockquote>"

    try:
        doc_msg = await bot.send_document(
            chat_id=chat_id,
            document=FSInputFile(res.file_path, filename=filename),
            caption=caption,
            reply_markup=output_followup_keyboard(),
        )
        if prefs.auto_delete_output_sec > 0:
            asyncio.create_task(
                _schedule_message_autodelete(bot, chat_id, [doc_msg.message_id], prefs.auto_delete_output_sec)
            )
    finally:
        secure_wipe_file(res.file_path)
        secure_wipe_file(form_bundle.preview_png_path)


async def export_and_send_print_files(
    bot: Bot,
    chat_id: int,
    session: PrintSession,
    prefs_store: PreferencesStore,
    session_mgr: EphemeralSessionManager,
    pdf_password: str | None = None,
) -> None:
    """Build final print-ready PDF (and optional 300 DPI PNG), send to user, and wipe output files."""
    prefs = await prefs_store.get(chat_id)
    bundle = await asyncio.to_thread(
        build_session_output_sync,
        session,
        prefs,
        prefs.also_send_png,
        pdf_password,
        False,
    )

    filename_map = {
        JobMode.ID_CARD: "A4_ID_Card_Print.pdf",
        JobMode.PASSPORT_PHOTO: "A4_Passport_Photos.pdf",
        JobMode.BATCH_SHEET: "A4_Batch_Cards_Sheet.pdf",
        JobMode.DOCUMENT: "A4_Document_Print.pdf",
    }
    pdf_name = filename_map.get(session.mode, "A4_Print_Ready.pdf")
    sent_ids: list[int] = []

    caption = (
        f"✅ <b>Print-Ready A4 PDF</b>\n"
        f"{bundle.summary_text}\n"
        "<blockquote>🖨️ <b>Print Setting:</b> Select <b>A4</b> paper and <b>Actual Size / 100% Scale</b> (turn off Fit to Page).</blockquote>"
    )
    if pdf_password:
        caption += "\n🔐 <i>Protected with your custom PDF PIN.</i>"

    try:
        doc_msg = await bot.send_document(
            chat_id=chat_id,
            document=FSInputFile(bundle.pdf_path, filename=pdf_name),
            caption=caption,
            reply_markup=output_followup_keyboard(),
        )
        sent_ids.append(doc_msg.message_id)

        for idx, png_path in enumerate(bundle.hires_png_paths, start=1):
            png_msg = await bot.send_document(
                chat_id=chat_id,
                document=FSInputFile(png_path, filename=f"A4_Page_{idx}_{prefs.default_dpi}dpi.png"),
                caption=f"🖼️ Page {idx} ({prefs.default_dpi} DPI lossless PNG)",
            )
            sent_ids.append(png_msg.message_id)

        if prefs.auto_delete_output_sec > 0:
            asyncio.create_task(
                _schedule_message_autodelete(bot, chat_id, sent_ids, prefs.auto_delete_output_sec)
            )
    finally:
        secure_wipe_file(bundle.pdf_path)
        secure_wipe_file(bundle.preview_png_path)
        for p in bundle.hires_png_paths:
            secure_wipe_file(p)
