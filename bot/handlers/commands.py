from __future__ import annotations

from aiogram import Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import Message

from bot.handlers.common import (
    PRIVACY_TEXT,
    cleanup_ephemeral_messages,
    cleanup_preview_messages,
    track_ephemeral,
    try_react,
)
from bot.keyboards import form_preset_picker_keyboard, settings_keyboard, start_menu_keyboard
from bot.models import JobMode
from bot.presets.registry import get_preset_registry
from bot.privacy import EphemeralSessionManager
from bot.storage import PreferencesStore

router = Router(name="commands")


@router.message(Command("start", "help"))
async def cmd_start(message: Message, state: FSMContext) -> None:
    await state.clear()
    await try_react(message, "👋")
    await message.answer(
        "✨ <b>PrintReady Studio • Pro Document &amp; Photo Bot</b>\n"
        "<blockquote>Send any <b>photo, album (Front + Back), or PDF</b> — I automatically level mild tilt, balance lighting, "
        "deskew ID cards, and export millimeter-accurate A4 sheets or exam portal files.</blockquote>\n"
        "<blockquote expandable>⚡ <b>Quick Capabilities</b>\n"
        "• <b>🪪 ID Card Sheet:</b> Aadhaar, PAN, DL, Voter, ATM at exact 85.6×54 mm on A4\n"
        "• <b>🖼️ Photo Print Sheet:</b> Passport 35×45 mm, 2×2\", Stamp with crisp studio backdrop &amp; natural tones\n"
        "• <b>📝 Govt Exam &amp; Forms:</b> UPSC, SSC, IBPS, NEET, RRB, GATE, PAN in exact px &amp; KB\n"
        "• <b>✍️ Signature Cleaner &amp; Doc Scan:</b> Shadow removal, pure white ink &amp; A4 fit\n"
        "• <b>🔒 Zero-Retention Privacy:</b> Auto-wiping temp workspace + 1-tap chat cleanup</blockquote>\n"
        "👇 <i>Pick a studio mode below or simply drop a photo:</i>",
        reply_markup=start_menu_keyboard(),
    )


@router.message(Command("id"))
async def cmd_id_mode(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    await try_react(message, "🪪")
    sess = session_mgr.create_session(message.chat.id, mode=JobMode.ID_CARD)
    sent = await message.answer(
        "🪪 <b>ID Card Mode Ready</b> <i>(CR80: 85.6 × 54 mm)</i>\n"
        "<blockquote>Send the <b>Front</b> photo (or select Front + Back together), or upload an <b>e-Aadhaar / e-PAN PDF</b>.</blockquote>"
    )
    track_ephemeral(sess, sent)


@router.message(Command("passport", "photo"))
async def cmd_passport_mode(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    await try_react(message, "🖼️")
    sess = session_mgr.create_session(message.chat.id, mode=JobMode.PASSPORT_PHOTO)
    sent = await message.answer(
        "🖼️ <b>Photo Print Sheet Studio Ready</b>\n"
        "<blockquote>Send a portrait photo — I will frame your head &amp; shoulders cleanly, keep your natural likeness, "
        "and build an editable close-up + A4 sheet preview.</blockquote>"
    )
    track_ephemeral(sess, sent)


@router.message(Command("exam", "form"))
async def cmd_exam_mode(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    await try_react(message, "📝")
    sess = session_mgr.create_session(message.chat.id, mode=JobMode.FORM_UPLOAD)
    sess.form_slot_key = "photo"
    sent = await message.answer(
        "📝 <b>Exam &amp; Govt Form Formatter</b>\n"
        "<blockquote>Pick an exam/portal below or send your photo right away to customize pixels, KB &amp; Name+Date strip.</blockquote>",
        reply_markup=form_preset_picker_keyboard(sess.form_preset_id),
    )
    track_ephemeral(sess, sent)


@router.message(Command("signature", "sign"))
async def cmd_signature_mode(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    await try_react(message, "✍️")
    sess = session_mgr.create_session(message.chat.id, mode=JobMode.FORM_UPLOAD)
    sess.form_slot_key = "signature"
    sent = await message.answer(
        "✍️ <b>Signature &amp; Thumb Cleaner Ready</b>\n"
        "<blockquote>Send a photo of your signature on plain paper — I will strip shadows, sharpen ink on pure white, "
        "and hit exact exam portal pixel &amp; KB limits.</blockquote>\n"
        "👇 <i>Choose portal below or drop your signature photo now:</i>",
        reply_markup=form_preset_picker_keyboard(sess.form_preset_id),
    )
    track_ephemeral(sess, sent)


@router.message(Command("presets"))
async def cmd_presets(message: Message) -> None:
    reg = get_preset_registry()
    reg.reload_if_changed()
    lines = [f"📚 <b>Supported Exam &amp; Form Presets</b> <i>(v{reg.version})</i>", "<blockquote expandable>"]
    for p in reg.all_presets():
        slot_summaries = ", ".join(
            f"{s.label}: {s.width_px}×{s.height_px}px ({s.min_kb:g}–{s.max_kb:g}KB)"
            for s in p.slots.values()
        )
        lines.append(f"• <b>{p.name}</b> — <code>{slot_summaries}</code>")
    lines.append("</blockquote>\n<i>Use /exam or /sign to format photos &amp; signatures, or enter any custom W×H &amp; KB rule.</i>")
    await message.answer("\n".join(lines))


@router.message(Command("doc"))
async def cmd_doc_mode(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    await try_react(message, "📄")
    sess = session_mgr.create_session(message.chat.id, mode=JobMode.DOCUMENT)
    sent = await message.answer(
        "📄 <b>Document Scan Mode Ready</b>\n"
        "<blockquote>Send photos or a PDF of certificates, bills, or forms — I will perspective-correct, remove shadows &amp; fit A4 cleanly.</blockquote>"
    )
    track_ephemeral(sess, sent)


@router.message(Command("batch"))
async def cmd_batch_mode(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    await try_react(message, "📦")
    sess = session_mgr.create_session(message.chat.id, mode=JobMode.BATCH_SHEET)
    sent = await message.answer(
        "📦 <b>Cyber Cafe / CSC Batch Sheet Mode</b>\n"
        "<blockquote>Send multiple card photos (one by one or as an album) — up to 8 cards per A4 page at 85.6×54 mm!</blockquote>"
    )
    track_ephemeral(sess, sent)


@router.message(Command("settings"))
async def cmd_settings(message: Message, prefs_store: PreferencesStore) -> None:
    prefs = await prefs_store.get(message.chat.id)
    await message.answer(
        "⚙️ <b>Print &amp; Privacy Preferences</b>\n"
        "<blockquote>Only your print preferences are remembered — uploaded documents &amp; photos are never stored.</blockquote>",
        reply_markup=settings_keyboard(prefs),
    )


@router.message(Command("privacy"))
async def cmd_privacy(message: Message) -> None:
    await message.answer(PRIVACY_TEXT)


@router.message(Command("wipe"))
async def cmd_wipe(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    session = session_mgr.get_session(message.chat.id)
    if session is not None:
        await cleanup_ephemeral_messages(message.bot, message.chat.id, session)
        await cleanup_preview_messages(message.bot, message.chat.id, session)
    wiped = session_mgr.clear_session(message.chat.id)
    await try_react(message, "🔒")
    if wiped:
        await message.answer(
            "🔒 <b>Session Wiped Clean</b>\n"
            "<blockquote>All previews, temporary prompts &amp; local files have been securely erased.</blockquote>"
        )
    else:
        await message.answer(
            "🔒 <b>Storage Already Clean</b>\n"
            "<blockquote>No active session files remain on disk.</blockquote>"
        )
