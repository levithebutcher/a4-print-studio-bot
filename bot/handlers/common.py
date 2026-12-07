from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path

from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter
from aiogram.types import FSInputFile, InlineKeyboardMarkup, InputMediaPhoto, Message, ReactionTypeEmoji
from PIL import Image, ImageDraw, ImageFont

from bot.keyboards import output_followup_keyboard, session_editor_keyboard, start_menu_keyboard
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
    "<blockquote expandable>🛡️ <b>Safety Controls</b>\n"
    "• Turn on <i>Auto-Delete Bot Output</i> in /settings (5m or 15m) on shared PCs.\n"
    "• Use /wipe anytime to erase your entire chat history, previews, delivered PDFs &amp; temp files.</blockquote>"
)


def _load_banner_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "LiberationSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _create_studio_banner_png(out_path: Path, active_mode: JobMode) -> None:
    """Render a crisp 900x360 single-card studio banner highlighting the active tab."""
    w, h = 900, 360
    img = Image.new("RGB", (w, h), (15, 23, 42))
    draw = ImageDraw.Draw(img)

    # Subtle top accent gradient bar matching active mode
    accent_map = {
        JobMode.ID_CARD: (59, 130, 246),
        JobMode.PASSPORT_PHOTO: (14, 165, 233),
        JobMode.FORM_UPLOAD: (16, 185, 129),
    }
    accent = accent_map.get(active_mode, (59, 130, 246))
    draw.rectangle([0, 0, w, 8], fill=accent)
    draw.rounded_rectangle([32, 30, w - 32, h - 30], radius=20, fill=(22, 33, 56), outline=(51, 65, 85), width=2)

    title_font = _load_banner_font(38)
    sub_font = _load_banner_font(20)
    pill_font = _load_banner_font(21)

    draw.text((64, 62), "PrintReady Studio", fill=(248, 250, 252), font=title_font)
    draw.text((64, 114), "Single-Card Workspace  •  300 DPI Calibrated A4 & Exam Exports", fill=(148, 163, 184), font=sub_font)

    tabs = [
        (JobMode.ID_CARD, "ID Card (CR80)"),
        (JobMode.PASSPORT_PHOTO, "Photo Print Sheet"),
        (JobMode.FORM_UPLOAD, "Exam / Form"),
    ]
    pill_w = 248
    gap = 20
    start_x = 64
    py = 176
    ph = 68
    for idx, (mode, label) in enumerate(tabs):
        px = start_x + idx * (pill_w + gap)
        is_active = mode == active_mode
        fill_col = accent if is_active else (30, 41, 59)
        outline_col = (248, 250, 252) if is_active else (71, 85, 105)
        txt_col = (255, 255, 255) if is_active else (148, 163, 184)
        draw.rounded_rectangle([px, py, px + pill_w, py + ph], radius=14, fill=fill_col, outline=outline_col, width=2)
        bbox = draw.textbbox((0, 0), label, font=pill_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((px + (pill_w - tw) / 2 - bbox[0], py + (ph - th) / 2 - bbox[1]), label, fill=txt_col, font=pill_font)

    hint_map = {
        JobMode.ID_CARD: "Upload Front / Back photo or e-Aadhaar PDF below",
        JobMode.PASSPORT_PHOTO: "Upload a portrait photo — Name + Date & A4 sheet ready",
        JobMode.FORM_UPLOAD: "Pick an exam preset below & upload photo or signature",
    }
    draw.text((64, 276), hint_map.get(active_mode, "Upload photo or PDF below"), fill=(203, 213, 225), font=sub_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", compress_level=4)


def build_studio_home_caption(session: PrintSession) -> str:
    """Build concise HTML caption for the Option-B single studio card before upload."""
    if session.mode == JobMode.PASSPORT_PHOTO:
        return (
            "🖼️ <b>Photo Print Sheet Studio</b>\n"
            "<blockquote>Send a portrait photo — frame cleanly, switch white/blue/gray backdrop, "
            "add your <b>Name / Date</b>, and export calibrated A4 sheets.</blockquote>\n"
            "👇 <i>Drop your photo now or switch tabs above anytime.</i>"
        )
    if session.mode == JobMode.FORM_UPLOAD:
        preset_name, slot_spec, _ = resolve_form_slot(session)
        return (
            f"📝 <b>Exam &amp; Govt Form Formatter</b>\n"
            f"<blockquote>🏛️ <b>Active Portal:</b> {preset_name} ({slot_spec.label})\n"
            f"📐 <b>Target:</b> <code>{slot_spec.width_px}×{slot_spec.height_px} px</code> • "
            f"<code>{slot_spec.min_kb:g}–{slot_spec.max_kb:g} KB {slot_spec.format}</code></blockquote>\n"
            "👇 <i>Pick an exam below or upload your photo / signature now.</i>"
        )
    return (
        "🪪 <b>ID Card Studio</b> <i>(CR80: 85.6 × 54 mm)</i>\n"
        "<blockquote>Send Front photo, Front + Back album, or an <b>e-Aadhaar / e-PAN PDF or image</b> "
        "— auto-crops cards to exact millimeter print size.</blockquote>\n"
        "👇 <i>Drop your card photo/PDF now or switch tabs above anytime.</i>"
    )


async def try_react(message: Message | None, emoji: str = "⚡") -> None:
    """Best-effort emoji reaction to acknowledge user input without cluttering chat."""
    if message is None:
        return
    with contextlib.suppress(Exception):
        await message.react([ReactionTypeEmoji(emoji=emoji)])


def track_chat_msg(
    session_mgr: EphemeralSessionManager | None,
    chat_id: int,
    msg_or_id: Message | int | None,
) -> None:
    """Record message ID in manager so /wipe can clear the whole chat cleanly."""
    if session_mgr is None or msg_or_id is None:
        return
    mid = msg_or_id.message_id if isinstance(msg_or_id, Message) else int(msg_or_id)
    session_mgr.track_chat_message(chat_id, mid)


def track_ephemeral(
    session: PrintSession | None,
    msg: Message | None,
    session_mgr: EphemeralSessionManager | None = None,
) -> None:
    """Track temporary prompt/status messages so they can be auto-cleaned cleanly."""
    if msg is None:
        return
    if session is not None and msg.message_id not in session.ephemeral_message_ids:
        session.ephemeral_message_ids.append(msg.message_id)
        track_chat_msg(session_mgr, session.chat_id, msg.message_id)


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


async def wipe_entire_chat(
    bot: Bot,
    chat_id: int,
    session_mgr: EphemeralSessionManager,
    extra_message_ids: list[int] | None = None,
) -> bool:
    """Erase all tracked chat messages (studio card, uploads, commands, PDFs) & wipe temp workspace."""
    session = session_mgr.get_session(chat_id)
    mids: set[int] = set(session_mgr.pop_chat_messages(chat_id))
    if session is not None:
        mids.update(session.ephemeral_message_ids)
        mids.update(session.preview_message_ids)
        if session.studio_card_message_id is not None:
            mids.add(session.studio_card_message_id)
    if extra_message_ids:
        mids.update(extra_message_ids)

    wiped = session_mgr.clear_session(chat_id)
    for mid in sorted(mids, reverse=True):
        with contextlib.suppress(Exception):
            await bot.delete_message(chat_id=chat_id, message_id=mid)
    return wiped


async def send_ephemeral_status(
    bot: Bot,
    chat_id: int,
    session: PrintSession | None,
    text: str,
    reply_to_message: Message | None = None,
    session_mgr: EphemeralSessionManager | None = None,
) -> Message | None:
    """Update studio card caption in place when available; otherwise send an ephemeral status note."""
    if session is not None and session.studio_card_message_id is not None:
        with contextlib.suppress(Exception):
            await bot.edit_message_caption(
                chat_id=chat_id,
                message_id=session.studio_card_message_id,
                caption=text,
            )
            return None
    try:
        if reply_to_message is not None:
            sent = await reply_to_message.answer(text)
        else:
            sent = await bot.send_message(chat_id=chat_id, text=text)
        track_ephemeral(session, sent, session_mgr=session_mgr)
        return sent
    except Exception:
        return None


async def send_or_update_studio_home(
    bot: Bot,
    chat_id: int,
    session: PrintSession,
    session_mgr: EphemeralSessionManager | None = None,
    reply_to_message: Message | None = None,
    edit_message: Message | None = None,
    custom_caption: str | None = None,
    custom_markup: InlineKeyboardMarkup | None = None,
) -> None:
    """Render or update the single /start studio Photo Card in place (zero chat clutter)."""
    banner_path = session.workspace_dir / f"studio_banner_{session.mode.value}.png"
    await asyncio.to_thread(_create_studio_banner_png, banner_path, session.mode)
    caption = custom_caption or build_studio_home_caption(session)
    markup = custom_markup or start_menu_keyboard(session.mode, session.form_preset_id)

    target_mid = edit_message.message_id if edit_message is not None else session.studio_card_message_id
    try:
        if target_mid is not None:
            try:
                await bot.edit_message_media(
                    chat_id=chat_id,
                    message_id=target_mid,
                    media=InputMediaPhoto(media=FSInputFile(banner_path), caption=caption),
                    reply_markup=markup,
                )
                session.studio_card_message_id = target_mid
                track_chat_msg(session_mgr, chat_id, target_mid)
                await cleanup_ephemeral_messages(bot, chat_id, session)
                return
            except TelegramBadRequest as exc:
                if "message is not modified" in str(exc).lower():
                    await cleanup_ephemeral_messages(bot, chat_id, session)
                    return
                logger.debug("studio card edit_media fallback: %s", exc)

        if reply_to_message is not None:
            sent = await reply_to_message.answer_photo(
                photo=FSInputFile(banner_path),
                caption=caption,
                reply_markup=markup,
            )
        else:
            sent = await bot.send_photo(
                chat_id=chat_id,
                photo=FSInputFile(banner_path),
                caption=caption,
                reply_markup=markup,
            )
        old_mid = session.studio_card_message_id
        session.studio_card_message_id = sent.message_id
        track_chat_msg(session_mgr, chat_id, sent.message_id)
        if old_mid is not None and old_mid != sent.message_id:
            with contextlib.suppress(Exception):
                await bot.delete_message(chat_id=chat_id, message_id=old_mid)
        await cleanup_ephemeral_messages(bot, chat_id, session)
    except TelegramRetryAfter as exc:
        await asyncio.sleep(exc.retry_after)
    finally:
        secure_wipe_file(banner_path)


async def send_or_update_preview(
    bot: Bot,
    chat_id: int,
    session: PrintSession,
    prefs_store: PreferencesStore,
    reply_to_message: Message | None = None,
    edit_message: Message | None = None,
    session_mgr: EphemeralSessionManager | None = None,
) -> None:
    """Render an updated preview (A4 sheet or Form Upload studio card) into the single studio card."""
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

    target_mid = edit_message.message_id if edit_message is not None else session.studio_card_message_id
    try:
        if target_mid is not None:
            try:
                await bot.edit_message_media(
                    chat_id=chat_id,
                    message_id=target_mid,
                    media=InputMediaPhoto(
                        media=FSInputFile(preview_path),
                        caption=caption,
                    ),
                    reply_markup=markup,
                )
                session.studio_card_message_id = target_mid
                track_chat_msg(session_mgr, chat_id, target_mid)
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
        session.studio_card_message_id = sent.message_id
        track_chat_msg(session_mgr, chat_id, sent.message_id)
        session.preview_message_ids.append(sent.message_id)
        await cleanup_ephemeral_messages(bot, chat_id, session)
        await cleanup_preview_messages(bot, chat_id, session, keep_message_id=sent.message_id)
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
    session_mgr: EphemeralSessionManager | None = None,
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
        track_chat_msg(session_mgr, chat_id, doc_msg.message_id)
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
        track_chat_msg(session_mgr, chat_id, doc_msg.message_id)

        for idx, png_path in enumerate(bundle.hires_png_paths, start=1):
            png_msg = await bot.send_document(
                chat_id=chat_id,
                document=FSInputFile(png_path, filename=f"A4_Page_{idx}_{prefs.default_dpi}dpi.png"),
                caption=f"🖼️ Page {idx} ({prefs.default_dpi} DPI lossless PNG)",
            )
            sent_ids.append(png_msg.message_id)
            track_chat_msg(session_mgr, chat_id, png_msg.message_id)

        if prefs.auto_delete_output_sec > 0:
            asyncio.create_task(
                _schedule_message_autodelete(bot, chat_id, sent_ids, prefs.auto_delete_output_sec)
            )
    finally:
        secure_wipe_file(bundle.pdf_path)
        secure_wipe_file(bundle.preview_png_path)
        for p in bundle.hires_png_paths:
            secure_wipe_file(p)
