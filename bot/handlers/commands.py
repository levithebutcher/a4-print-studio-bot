from __future__ import annotations

import contextlib

from aiogram import Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import Message

from bot.handlers.common import PRIVACY_TEXT
from bot.keyboards import form_preset_picker_keyboard, settings_keyboard, start_menu_keyboard
from bot.models import JobMode
from bot.presets.registry import get_preset_registry
from bot.privacy import EphemeralSessionManager
from bot.storage import PreferencesStore

router = Router(name="commands")


@router.message(Command("start", "help"))
async def cmd_start(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer(
        "🖨️ <b>A4 Print & Photo Studio Bot</b>\n\n"
        "Send a <b>photo, album (Front + Back), or PDF</b> — I format:\n"
        "• <b>ID Cards</b> (Aadhaar, PAN, DL, Voter, ATM) at exact 85.6×54 mm on A4\n"
        "• <b>Photo Print Sheets</b> (35×45 mm, 2×2\", 4×6\") with 4/5/8/25 copies on A4 + interactive editing\n"
        "• <b>Govt Exam & Form Uploads</b> (UPSC, SSC, IBPS, NEET, RRB, GATE, PAN) in exact px & KB\n"
        "• <b>Document Scans</b> with shadow removal & A4 fitting\n\n"
        "Choose a mode below or just drop a photo:",
        reply_markup=start_menu_keyboard(),
    )


@router.message(Command("id"))
async def cmd_id_mode(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    session_mgr.create_session(message.chat.id, mode=JobMode.ID_CARD)
    await message.answer(
        "🪪 <b>ID Card Mode Ready (CR80: 85.6 × 54 mm)</b>\n"
        "Send the <b>Front</b> photo (or select both Front & Back together), or upload an <b>e-Aadhaar / e-PAN PDF</b>."
    )


@router.message(Command("passport", "photo"))
async def cmd_passport_mode(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    session_mgr.create_session(message.chat.id, mode=JobMode.PASSPORT_PHOTO)
    await message.answer(
        "🖼️ <b>Photo Print Sheet Studio Ready</b>\n"
        "Send a portrait photo. I will auto-frame the face, show a close-up + A4 sheet preview, "
        "and let you edit crop/position, background, brightness, Name+Date strip, and copy count (4, 5, 8, 12, Max)."
    )


@router.message(Command("exam", "form"))
async def cmd_exam_mode(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    sess = session_mgr.create_session(message.chat.id, mode=JobMode.FORM_UPLOAD)
    sess.form_slot_key = "photo"
    await message.answer(
        "📝 <b>Exam & Govt Form Photo/Signature Formatter</b>\n\n"
        "Pick an exam/portal below (or just send your photo now and choose later):",
        reply_markup=form_preset_picker_keyboard(sess.form_preset_id),
    )


@router.message(Command("signature", "sign"))
async def cmd_signature_mode(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    sess = session_mgr.create_session(message.chat.id, mode=JobMode.FORM_UPLOAD)
    sess.form_slot_key = "signature"
    await message.answer(
        "✍️ <b>Signature & Thumb Cleaner Ready</b>\n\n"
        "Take a photo of your signature on plain paper and send it here.\n"
        "I will remove paper shadows, whiten the background to pure white, sharpen the ink, "
        "and resize to exact portal pixel & KB limits!\n\n"
        "Pick your target portal below or send your signature photo directly:",
        reply_markup=form_preset_picker_keyboard(sess.form_preset_id),
    )


@router.message(Command("presets"))
async def cmd_presets(message: Message) -> None:
    reg = get_preset_registry()
    reg.reload_if_changed()
    lines = [f"📚 <b>Supported Exam & Form Presets (v{reg.version})</b>\n"]
    for p in reg.all_presets():
        slot_summaries = ", ".join(
            f"{s.label}: {s.width_px}×{s.height_px}px ({s.min_kb:g}–{s.max_kb:g}KB)"
            for s in p.slots.values()
        )
        lines.append(f"• <b>{p.name}</b>\n  <code>{slot_summaries}</code>")
    lines.append("\nUse /exam or /sign to format a photo or signature, or enter any custom W×H & KB rule!")
    await message.answer("\n".join(lines))


@router.message(Command("doc"))
async def cmd_doc_mode(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    session_mgr.create_session(message.chat.id, mode=JobMode.DOCUMENT)
    await message.answer(
        "📄 <b>Document Scan Mode Ready</b>\n"
        "Send photos or a PDF of certificates, bills, or forms. I will perspective-correct, remove shadows, and fit neatly on A4."
    )


@router.message(Command("batch"))
async def cmd_batch_mode(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    session_mgr.create_session(message.chat.id, mode=JobMode.BATCH_SHEET)
    await message.answer(
        "📦 <b>Cyber Cafe / CSC Batch Sheet Mode</b>\n"
        "Send multiple card photos one by one or in albums (up to 8 cards per A4 page). "
        "Each card will be auto-cropped to 85.6 × 54 mm and packed tightly to save paper!"
    )


@router.message(Command("settings"))
async def cmd_settings(message: Message, prefs_store: PreferencesStore) -> None:
    prefs = await prefs_store.get(message.chat.id)
    await message.answer(
        "⚙️ <b>Print & Privacy Preferences</b>\n"
        "Only your print preferences are saved — never your documents.",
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
        for mid in session.preview_message_ids:
            with contextlib.suppress(Exception):
                await message.bot.delete_message(chat_id=message.chat.id, message_id=mid)
    wiped = session_mgr.clear_session(message.chat.id)
    if wiped:
        await message.answer("🔒 Session cleared and all temporary files securely wiped from server.")
    else:
        await message.answer("🔒 No active session files exist — server storage is clean.")
