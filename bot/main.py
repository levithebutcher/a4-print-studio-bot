from __future__ import annotations

import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BotCommand
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from aiohttp import web

from bot.config import Settings
from bot.handlers import callbacks, commands, media
from bot.privacy import EphemeralSessionManager, cleanup_stale_root_dirs
from bot.storage import PreferencesStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def _register_commands(bot: Bot) -> None:
    cmds = [
        BotCommand(command="start", description="Open print & photo mode menu"),
        BotCommand(command="id", description="ID Card mode (Aadhaar, PAN, DL, ATM)"),
        BotCommand(command="photo", description="Photo Print Sheet Studio (4-25 copies on A4)"),
        BotCommand(command="exam", description="Exam / Govt Form photo & sign (exact px & KB)"),
        BotCommand(command="sign", description="Signature & thumb cleaner (exact KB/px)"),
        BotCommand(command="presets", description="List all supported exam & portal presets"),
        BotCommand(command="doc", description="Document & certificate A4 scan"),
        BotCommand(command="batch", description="Cyber Cafe batch sheet (8 cards/A4)"),
        BotCommand(command="settings", description="Print DPI, cut guides, duplex nudge, privacy"),
        BotCommand(command="privacy", description="Zero-retention privacy guarantee"),
        BotCommand(command="wipe", description="Clear session & wipe temporary files now"),
    ]
    await bot.set_my_commands(cmds)


def build_dispatcher(
    settings: Settings,
    session_mgr: EphemeralSessionManager,
    prefs_store: PreferencesStore,
) -> Dispatcher:
    dp = Dispatcher()
    dp["settings"] = settings
    dp["session_mgr"] = session_mgr
    dp["prefs_store"] = prefs_store

    dp.include_router(commands.router)
    dp.include_router(callbacks.router)
    dp.include_router(media.router)
    return dp


async def run_bot() -> None:
    settings = Settings()
    if not settings.bot_token or settings.bot_token == "your_telegram_bot_token_here":
        logger.error("BOT_TOKEN is missing. Copy .env.example to .env and set your Telegram BOT_TOKEN.")
        sys.exit(1)

    cleanup_stale_root_dirs()
    session_mgr = EphemeralSessionManager(ttl_seconds=settings.session_ttl_seconds)
    prefs_store = PreferencesStore(settings.prefs_db_path)
    await prefs_store.init()
    session_mgr.start_reaper(interval_seconds=60)

    bot = Bot(
        token=settings.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = build_dispatcher(settings, session_mgr, prefs_store)

    try:
        await _register_commands(bot)
        if settings.webhook_url:
            await bot.set_webhook(
                url=settings.webhook_url,
                secret_token=settings.webhook_secret or None,
                drop_pending_updates=True,
            )
            app = web.Application()
            SimpleRequestHandler(
                dispatcher=dp,
                bot=bot,
                secret_token=settings.webhook_secret or None,
            ).register(app, path="/webhook")
            setup_application(app, dp, bot=bot)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, host=settings.webhook_host, port=settings.webhook_port)
            await site.start()
            logger.info("Bot running via webhook on %s:%s", settings.webhook_host, settings.webhook_port)
            await asyncio.Event().wait()
        else:
            await bot.delete_webhook(drop_pending_updates=True)
            logger.info("Bot started via long polling")
            await dp.start_polling(bot)
    finally:
        await session_mgr.stop_reaper()
        await prefs_store.close()
        await bot.session.close()


def main() -> None:
    asyncio.run(run_bot())


if __name__ == "__main__":
    main()
