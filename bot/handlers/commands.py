from __future__ import annotations

import asyncio
import contextlib

from aiogram import Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import Message

from bot.handlers.common import (
    PRIVACY_TEXT,
    send_or_update_studio_home,
    track_chat_msg,
    try_react,
    wipe_entire_chat,
)
from bot.keyboards import settings_keyboard
from bot.models import JobMode
from bot.privacy import EphemeralSessionManager
from bot.storage import PreferencesStore

router = Router(name="commands")


async def _auto_delete_after(msg: Message, delay_sec: float = 3.5) -> None:
    await asyncio.sleep(delay_sec)
    with contextlib.suppress(Exception):
        await msg.delete()


@router.message(Command("start", "help"))
async def cmd_start(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    await try_react(message, "👋")
    chat_id = message.chat.id
    # Clean older clutter from prior runs so /start always leaves one clean studio card
    await wipe_entire_chat(message.bot, chat_id, session_mgr, extra_message_ids=[message.message_id])
    sess = session_mgr.create_session(chat_id, mode=JobMode.ID_CARD)
    await send_or_update_studio_home(
        bot=message.bot,
        chat_id=chat_id,
        session=sess,
        session_mgr=session_mgr,
    )


@router.message(Command("settings"))
async def cmd_settings(
    message: Message,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> None:
    chat_id = message.chat.id
    track_chat_msg(session_mgr, chat_id, message.message_id)
    prefs = await prefs_store.get(chat_id)
    sent = await message.answer(
        "⚙️ <b>Print &amp; Privacy Preferences</b>\n"
        "<blockquote>Only your print preferences are remembered — uploaded documents &amp; photos are never stored.</blockquote>",
        reply_markup=settings_keyboard(prefs),
    )
    track_chat_msg(session_mgr, chat_id, sent.message_id)


@router.message(Command("privacy"))
async def cmd_privacy(
    message: Message,
    session_mgr: EphemeralSessionManager,
) -> None:
    chat_id = message.chat.id
    track_chat_msg(session_mgr, chat_id, message.message_id)
    sent = await message.answer(PRIVACY_TEXT)
    track_chat_msg(session_mgr, chat_id, sent.message_id)


@router.message(Command("wipe"))
async def cmd_wipe(
    message: Message,
    state: FSMContext,
    session_mgr: EphemeralSessionManager,
) -> None:
    await state.clear()
    chat_id = message.chat.id
    await wipe_entire_chat(
        message.bot,
        chat_id,
        session_mgr,
        extra_message_ids=[message.message_id],
    )
    sent = await message.bot.send_message(
        chat_id=chat_id,
        text="🔒 <b>Chat &amp; Workspace Wiped Clean</b>",
    )
    asyncio.create_task(_auto_delete_after(sent, delay_sec=3.5))
