from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from pathlib import Path

from aiogram import Bot, F, Router
from aiogram.enums import ChatAction
from aiogram.fsm.context import FSMContext
from aiogram.types import Message

from bot.config import Settings
from bot.handlers.common import (
    cleanup_ephemeral_messages,
    send_ephemeral_status,
    send_or_update_preview,
    track_ephemeral,
    try_react,
)
from bot.handlers.states import PrintBotStates
from bot.keyboards import eaadhaar_choice_keyboard
from bot.models import CropMode, EnhancementMode, JobMode
from bot.pdf.extractor import (
    extract_eaadhaar_from_image,
    extract_eaadhaar_front_back,
    inspect_pdf,
    unlock_and_render_pdf,
)
from bot.privacy import EphemeralSessionManager, secure_wipe_file
from bot.service import process_raw_image_sync, resolve_form_slot
from bot.storage import PreferencesStore
from bot.vision.quality import load_image_exif_clean, save_clean_image

logger = logging.getLogger(__name__)

router = Router(name="media")

_SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# In-memory album debounce buffer: media_group_id -> list[(Message, Path)]
_ALBUM_BUFFERS: dict[str, list[tuple[Message, Path]]] = {}
_ALBUM_TASKS: dict[str, asyncio.Task[None]] = {}


async def _download_telegram_file(bot: Bot, file_id: str, dest_path: Path, max_mb: int) -> bool:
    tg_file = await bot.get_file(file_id)
    if tg_file.file_size and tg_file.file_size > max_mb * 1024 * 1024:
        return False
    await bot.download_file(tg_file.file_path, destination=dest_path)
    return True


async def _ingest_images_into_session(
    bot: Bot,
    chat_id: int,
    image_paths: list[Path],
    reply_msg: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
    settings: Settings | None = None,
    uploaded_as_photo: bool = False,
) -> None:
    prefs = await prefs_store.get(chat_id)
    async with session_mgr.get_lock(chat_id):
        current_state = await state.get_state()
        session = session_mgr.get_session(chat_id)

        if session is None:
            session = session_mgr.create_session(chat_id, mode=JobMode.ID_CARD)
        elif current_state == PrintBotStates.waiting_back_side.state:
            await state.clear()
        elif session.mode not in {JobMode.BATCH_SHEET, JobMode.DOCUMENT} and len(session.assets) >= 2:
            # Starting a fresh ID card / passport job automatically wipes previous cards
            mode_keep = session.mode
            session = session_mgr.create_session(chat_id, mode=mode_keep)
        elif session.mode == JobMode.ID_CARD and len(session.assets) == 1 and current_state != PrintBotStates.waiting_back_side.state:
            # If user sent a single photo, then sends another directly without clicking Add Back,
            # treat the 2nd photo cleanly as Back side if <2 assets!
            pass

        if session.mode in {JobMode.PASSPORT_PHOTO, JobMode.FORM_UPLOAD} and len(image_paths) >= 1:
            # Single-photo studio & form upload modes replace active photo cleanly
            session.assets.clear()

        await cleanup_ephemeral_messages(bot, chat_id, session)
        status_hint = {
            JobMode.PASSPORT_PHOTO: "Framing portrait &amp; preparing studio preview...",
            JobMode.FORM_UPLOAD: "Formatting exact portal dimensions &amp; KB target...",
            JobMode.DOCUMENT: "Deskewing page &amp; removing shadows...",
            JobMode.BATCH_SHEET: "Auto-cropping card to 85.6×54 mm &amp; packing sheet...",
        }.get(session.mode, "Detecting card corners &amp; preparing A4 layout...")
        await send_ephemeral_status(
            bot=bot,
            chat_id=chat_id,
            session=session,
            text=f"⚡ <b>Processing in Studio...</b>\n<blockquote>{status_hint}</blockquote>",
            reply_to_message=reply_msg,
        )

        slot_spec = None
        if session.mode == JobMode.FORM_UPLOAD:
            _, slot_spec, _ = resolve_form_slot(session)

        # Auto-split e-Aadhaar letter/cutout screenshots uploaded directly as an image in ID_CARD mode
        if session.mode == JobMode.ID_CARD and len(image_paths) == 1 and len(session.assets) == 0:
            raw_bgr = await asyncio.to_thread(load_image_exif_clean, image_paths[0])
            ea_pair = await asyncio.to_thread(extract_eaadhaar_from_image, raw_bgr)
            if ea_pair is not None:
                front_bgr, back_bgr = ea_pair
                f_path = session.workspace_dir / f"tmp_ea_img_f_{uuid.uuid4().hex[:6]}.png"
                b_path = session.workspace_dir / f"tmp_ea_img_b_{uuid.uuid4().hex[:6]}.png"
                await asyncio.to_thread(save_clean_image, front_bgr, f_path)
                await asyncio.to_thread(save_clean_image, back_bgr, b_path)
                for lbl, p_half in (("Front", f_path), ("Back", b_path)):
                    asset = await asyncio.to_thread(
                        process_raw_image_sync,
                        raw_path=p_half,
                        workspace_dir=session.workspace_dir,
                        mode=JobMode.ID_CARD,
                        enhance_mode=EnhancementMode.NATURAL,
                        crop_mode=CropMode.SMART_FIT,
                        label=lbl,
                        uploaded_as_photo=uploaded_as_photo,
                    )
                    session.assets.append(asset)
                    secure_wipe_file(p_half)
                secure_wipe_file(image_paths[0])
                await send_or_update_preview(
                    bot=bot,
                    chat_id=chat_id,
                    session=session,
                    prefs_store=prefs_store,
                    reply_to_message=reply_msg,
                )
                return

        max_batch = settings.max_batch_cards if settings is not None else 24
        for idx, img_path in enumerate(image_paths):
            if session.mode == JobMode.BATCH_SHEET and len(session.assets) >= max_batch:
                await reply_msg.answer(f"⚠️ Batch queue capped at {max_batch} cards. Tap Print Batch PDF first.")
                break

            label = f"Card {len(session.assets) + 1}"
            if session.mode == JobMode.ID_CARD:
                label = "Front" if len(session.assets) == 0 else "Back"
            elif session.mode == JobMode.PASSPORT_PHOTO:
                label = "Portrait"
            elif session.mode == JobMode.FORM_UPLOAD:
                label = slot_spec.label if slot_spec else "Form Upload"
            elif session.mode == JobMode.DOCUMENT:
                label = f"Page {len(session.assets) + 1}"

            enh = session.enhance_override or prefs.default_enhance
            if session.mode == JobMode.DOCUMENT and enh == EnhancementMode.AUTO:
                enh = EnhancementMode.SCAN_PRO

            asset = await asyncio.to_thread(
                process_raw_image_sync,
                raw_path=img_path,
                workspace_dir=session.workspace_dir,
                mode=session.mode,
                enhance_mode=enh,
                crop_mode=CropMode.AUTO_PERSPECTIVE,
                rotation_deg=0,
                passport_size_key=session.passport_size_key,
                passport_bg=session.passport_bg,
                label=label,
                zoom_factor=session.photo_zoom,
                fit_mode=session.photo_fit_mode,
                custom_print_size_mm=session.custom_print_size_mm,
                studio_enhance=session.studio_enhance,
                align_pose=session.align_pose,
                attire_style=session.attire_style,
                pan_x=session.photo_pan_x,
                pan_y=session.photo_pan_y,
                brightness=session.photo_brightness,
                contrast=session.photo_contrast,
                name_date_strip=session.photo_name_date,
                ink_mode=session.signature_ink_mode,
                form_slot_spec=slot_spec,
                form_slot_key=session.form_slot_key,
                uploaded_as_photo=uploaded_as_photo,
            )
            session.assets.append(asset)
            # Wipe initial download copy; raw_<id>.png holds clean metadata-free raw copy
            secure_wipe_file(img_path)

        await send_or_update_preview(
            bot=bot,
            chat_id=chat_id,
            session=session,
            prefs_store=prefs_store,
            reply_to_message=reply_msg,
        )


async def _flush_album(
    media_group_id: str,
    bot: Bot,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
    settings: Settings | None = None,
) -> None:
    await asyncio.sleep(0.85)
    items = _ALBUM_BUFFERS.pop(media_group_id, [])
    _ALBUM_TASKS.pop(media_group_id, None)
    if not items:
        return
    items.sort(key=lambda pair: pair[0].message_id)
    first_msg = items[0][0]
    paths = [p for _, p in items]
    with contextlib.suppress(Exception):
        await bot.send_chat_action(chat_id=first_msg.chat.id, action=ChatAction.UPLOAD_PHOTO)
    await _ingest_images_into_session(
        bot=bot,
        chat_id=first_msg.chat.id,
        image_paths=paths,
        reply_msg=first_msg,
        state=state,
        session_mgr=session_mgr,
        prefs_store=prefs_store,
        settings=settings,
        uploaded_as_photo=bool(first_msg.photo),
    )


async def _handle_pdf_file(
    message: Message,
    pdf_path: Path,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
    settings: Settings,
) -> None:
    session = session_mgr.get_or_create_session(message.chat.id, default_mode=JobMode.ID_CARD)
    info = await asyncio.to_thread(inspect_pdf, pdf_path)

    if info.is_encrypted:
        session.pdf_password_protected_path = pdf_path
        await state.set_state(PrintBotStates.waiting_pdf_password)
        sent = await message.answer(
            "🔐 <b>Password-Protected PDF Detected</b>\n"
            "<blockquote>Reply with the PDF password to unlock in memory.\n"
            "<i>e-Aadhaar tip: First 4 letters of Name (CAPS) + Birth Year, e.g. <code>RAVI1990</code></i></blockquote>\n"
            "<i>Your password is never saved or logged.</i>"
        )
        track_ephemeral(session, sent)
        return

    await _process_unlocked_pdf(
        message=message,
        pdf_path=pdf_path,
        password=None,
        session_mgr=session_mgr,
        prefs_store=prefs_store,
        settings=settings,
    )


async def _process_unlocked_pdf(
    message: Message,
    pdf_path: Path,
    password: str | None,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
    settings: Settings,
) -> None:
    session = session_mgr.get_or_create_session(message.chat.id, default_mode=JobMode.ID_CARD)
    await send_ephemeral_status(
        bot=message.bot,
        chat_id=message.chat.id,
        session=session,
        text="📄 <b>Analyzing PDF...</b>\n<blockquote>Rendering high-DPI pages &amp; checking for e-Aadhaar cutout.</blockquote>",
        reply_to_message=message,
    )
    try:
        pages, is_eaadhaar = await asyncio.to_thread(
            unlock_and_render_pdf,
            pdf_path,
            password,
            350,
            settings.max_pdf_pages,
        )
    except ValueError:
        await cleanup_ephemeral_messages(message.bot, message.chat.id, session)
        sent = await message.answer("❌ <b>Wrong PDF password.</b> Reply again with the correct password, or send /wipe to cancel.")
        track_ephemeral(session, sent)
        return

    if not pages:
        secure_wipe_file(pdf_path)
        await message.answer("⚠️ The PDF contained no readable pages.")
        return

    # Check if we can cleanly split an e-Aadhaar front+back cutout from Page 1
    eaadhaar_pair = await asyncio.to_thread(extract_eaadhaar_front_back, pages[0]) if is_eaadhaar else None

    if eaadhaar_pair is not None and session.mode == JobMode.ID_CARD:
        front_bgr, back_bgr = eaadhaar_pair
        # Save temporary PNGs in session workspace and let user extract or choose full page
        f_path = session.workspace_dir / f"tmp_ea_f_{uuid.uuid4().hex[:6]}.png"
        b_path = session.workspace_dir / f"tmp_ea_b_{uuid.uuid4().hex[:6]}.png"
        full_paths: list[Path] = []
        await asyncio.to_thread(save_clean_image, front_bgr, f_path)
        await asyncio.to_thread(save_clean_image, back_bgr, b_path)
        for idx, p_bgr in enumerate(pages):
            fp = session.workspace_dir / f"tmp_pdf_p{idx}_{uuid.uuid4().hex[:6]}.png"
            await asyncio.to_thread(save_clean_image, p_bgr, fp)
            full_paths.append(fp)

        # Store choices temporarily in session (by wiping previous assets first)
        session.assets.clear()
        prefs = await prefs_store.get(message.chat.id)
        for lbl, p in (("Front", f_path), ("Back", b_path)):
            asset = await asyncio.to_thread(
                process_raw_image_sync,
                raw_path=p,
                workspace_dir=session.workspace_dir,
                mode=JobMode.ID_CARD,
                enhance_mode=EnhancementMode.NATURAL,
                crop_mode=CropMode.SMART_FIT,
                label=lbl,
            )
            session.assets.append(asset)
            secure_wipe_file(p)
        for fp in full_paths:
            secure_wipe_file(fp)
        secure_wipe_file(pdf_path)

        await send_or_update_preview(
            bot=message.bot,
            chat_id=message.chat.id,
            session=session,
            prefs_store=prefs_store,
            reply_to_message=message,
        )
        return

    # Otherwise ingest PDF pages as images (either Document pages or Card detection)
    temp_imgs: list[Path] = []
    for idx, p_bgr in enumerate(pages):
        fp = session.workspace_dir / f"tmp_pdf_{idx}_{uuid.uuid4().hex[:6]}.png"
        await asyncio.to_thread(save_clean_image, p_bgr, fp)
        temp_imgs.append(fp)
    secure_wipe_file(pdf_path)

    if len(pages) > 1 and session.mode == JobMode.ID_CARD:
        session.mode = JobMode.DOCUMENT

    # Wait: if single-page e-Aadhaar was detected without ID_CARD mode, offer choice; else ingest directly
    if is_eaadhaar and session.mode == JobMode.DOCUMENT:
        await message.answer(
            "📄 <b>Aadhaar PDF Detected</b> — processing pages. Use /id if you want CR80 card extraction.",
            reply_markup=eaadhaar_choice_keyboard(),
        )

    prefs = await prefs_store.get(message.chat.id)
    for idx, img_p in enumerate(temp_imgs):
        asset = await asyncio.to_thread(
            process_raw_image_sync,
            raw_path=img_p,
            workspace_dir=session.workspace_dir,
            mode=session.mode,
            enhance_mode=EnhancementMode.SCAN_PRO if session.mode == JobMode.DOCUMENT else prefs.default_enhance,
            crop_mode=CropMode.SMART_FIT if session.mode == JobMode.DOCUMENT else CropMode.AUTO_PERSPECTIVE,
            label=f"Page {idx + 1}",
        )
        session.assets.append(asset)
        secure_wipe_file(img_p)

    await send_or_update_preview(
        bot=message.bot,
        chat_id=message.chat.id,
        session=session,
        prefs_store=prefs_store,
        reply_to_message=message,
    )


@router.message(PrintBotStates.waiting_pdf_password, F.text)
async def handle_pdf_password_reply(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
    settings: Settings,
) -> None:
    session = session_mgr.get_session(message.chat.id)
    if session is None or session.pdf_password_protected_path is None:
        await state.clear()
        await message.answer("⚠️ No pending PDF to unlock. Send a PDF or photo first.")
        return

    pw = (message.text or "").strip()
    pdf_path = session.pdf_password_protected_path
    await state.clear()
    session.pdf_password_protected_path = None
    await try_react(message, "🔓")
    await cleanup_ephemeral_messages(message.bot, message.chat.id, session)

    with contextlib.suppress(Exception):
        await message.bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.UPLOAD_DOCUMENT)

    await _process_unlocked_pdf(
        message=message,
        pdf_path=pdf_path,
        password=pw,
        session_mgr=session_mgr,
        prefs_store=prefs_store,
        settings=settings,
    )


@router.message(F.photo)
async def handle_photo(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
    settings: Settings,
) -> None:
    if not message.photo:
        return

    await try_react(message, "⚡")
    session = session_mgr.get_or_create_session(message.chat.id, default_mode=JobMode.ID_CARD)
    largest = message.photo[-1]
    dl_path = session.workspace_dir / f"dl_{uuid.uuid4().hex[:10]}.jpg"

    ok = await _download_telegram_file(message.bot, largest.file_id, dl_path, settings.max_upload_mb)
    if not ok:
        await message.answer(f"⚠️ File exceeds maximum {settings.max_upload_mb} MB limit.")
        return

    if message.media_group_id:
        mgid = str(message.media_group_id)
        _ALBUM_BUFFERS.setdefault(mgid, []).append((message, dl_path))
        old_task = _ALBUM_TASKS.get(mgid)
        if old_task is not None and not old_task.done():
            old_task.cancel()
        _ALBUM_TASKS[mgid] = asyncio.create_task(
            _flush_album(mgid, message.bot, state, session_mgr, prefs_store, settings)
        )
        return

    with contextlib.suppress(Exception):
        await message.bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.UPLOAD_PHOTO)

    await _ingest_images_into_session(
        bot=message.bot,
        chat_id=message.chat.id,
        image_paths=[dl_path],
        reply_msg=message,
        state=state,
        session_mgr=session_mgr,
        prefs_store=prefs_store,
        settings=settings,
        uploaded_as_photo=True,
    )


@router.message(F.document)
async def handle_document(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
    settings: Settings,
) -> None:
    doc = message.document
    if doc is None:
        return

    fname = (doc.file_name or "").lower()
    ext = Path(fname).suffix
    mime = (doc.mime_type or "").lower()
    is_pdf = ext == ".pdf" or mime == "application/pdf"
    is_img = ext in _SUPPORTED_IMAGE_EXTS or mime.startswith("image/")

    if not is_pdf and not is_img:
        await message.answer(
            "⚠️ Unsupported file type. Please send an image (JPG, PNG, WEBP) or a PDF document."
        )
        return

    await try_react(message, "⚡")
    session = session_mgr.get_or_create_session(message.chat.id, default_mode=JobMode.ID_CARD)
    dl_ext = ".pdf" if is_pdf else (ext or ".png")
    dl_path = session.workspace_dir / f"dl_{uuid.uuid4().hex[:10]}{dl_ext}"

    ok = await _download_telegram_file(message.bot, doc.file_id, dl_path, settings.max_upload_mb)
    if not ok:
        await message.answer(f"⚠️ File exceeds maximum {settings.max_upload_mb} MB limit.")
        return

    if is_pdf:
        with contextlib.suppress(Exception):
            await message.bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
        await _handle_pdf_file(message, dl_path, state, session_mgr, prefs_store, settings)
        return

    if message.media_group_id:
        mgid = str(message.media_group_id)
        _ALBUM_BUFFERS.setdefault(mgid, []).append((message, dl_path))
        old_task = _ALBUM_TASKS.get(mgid)
        if old_task is not None and not old_task.done():
            old_task.cancel()
        _ALBUM_TASKS[mgid] = asyncio.create_task(
            _flush_album(mgid, message.bot, state, session_mgr, prefs_store, settings)
        )
        return

    with contextlib.suppress(Exception):
        await message.bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.UPLOAD_PHOTO)

    await _ingest_images_into_session(
        bot=message.bot,
        chat_id=message.chat.id,
        image_paths=[dl_path],
        reply_msg=message,
        state=state,
        session_mgr=session_mgr,
        prefs_store=prefs_store,
        settings=settings,
        uploaded_as_photo=False,
    )
