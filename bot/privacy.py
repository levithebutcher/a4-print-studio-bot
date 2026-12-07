from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import shutil
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bot.models import JobMode, PrintSession

logger = logging.getLogger(__name__)

_BASE_TEMP_ROOT = Path(tempfile.gettempdir()) / "a4print_ephemeral"


def anonymize_chat_id(chat_id: int, salt: str = "a4print-prefs") -> str:
    """One-way hash for preference lookup keys so raw Telegram IDs need not be stored."""
    return hashlib.sha256(f"{salt}:{chat_id}".encode("utf-8")).hexdigest()[:24]


def secure_wipe_file(path: Path) -> None:
    """Overwrite file contents with zeros before unlinking to prevent trivial local recovery."""
    try:
        if not path.exists() or not path.is_file():
            return
        size = path.stat().st_size
        if 0 < size <= 64 * 1024 * 1024:
            with open(path, "r+b") as fh:
                chunk = b"\x00" * min(size, 65536)
                remaining = size
                while remaining > 0:
                    to_write = min(remaining, len(chunk))
                    fh.write(chunk[:to_write])
                    remaining -= to_write
                fh.flush()
                with contextlib.suppress(OSError):
                    os.fsync(fh.fileno())
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.debug("Failed to wipe file %s: %s", path.name, exc)
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def secure_wipe_directory(directory: Path) -> None:
    """Recursively wipe all files inside a workspace directory and remove it."""
    if not directory.exists():
        return
    try:
        for root, dirs, files in os.walk(directory, topdown=False):
            root_path = Path(root)
            for name in files:
                secure_wipe_file(root_path / name)
            for name in dirs:
                with contextlib.suppress(OSError):
                    (root_path / name).rmdir()
        with contextlib.suppress(OSError):
            directory.rmdir()
    except OSError as exc:
        logger.debug("Directory cleanup fallback for %s: %s", directory.name, exc)
        shutil.rmtree(directory, ignore_errors=True)


def cleanup_stale_root_dirs() -> None:
    """Remove any leftover temp directories from an unclean prior shutdown."""
    if not _BASE_TEMP_ROOT.exists():
        return
    for item in _BASE_TEMP_ROOT.iterdir():
        if item.is_dir():
            secure_wipe_directory(item)


class EphemeralSessionManager:
    """Manages isolated per-chat ephemeral sessions with automatic TTL expiration."""

    def __init__(self, ttl_seconds: int = 600) -> None:
        self._ttl = timedelta(seconds=max(60, ttl_seconds))
        self._sessions: dict[int, PrintSession] = {}
        self._locks: dict[int, asyncio.Lock] = {}
        self._chat_messages: dict[int, list[int]] = {}
        self._reaper_task: asyncio.Task[None] | None = None
        _BASE_TEMP_ROOT.mkdir(parents=True, exist_ok=True)

    def track_chat_message(self, chat_id: int, message_id: int | None) -> None:
        """Record any message ID in this chat so /wipe can clean the entire chat."""
        if message_id is None:
            return
        ids = self._chat_messages.setdefault(chat_id, [])
        if message_id not in ids:
            ids.append(message_id)

    def pop_chat_messages(self, chat_id: int) -> list[int]:
        """Return and clear all tracked message IDs for this chat."""
        return self._chat_messages.pop(chat_id, [])

    def get_lock(self, chat_id: int) -> asyncio.Lock:
        lock = self._locks.get(chat_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[chat_id] = lock
        return lock

    def get_session(self, chat_id: int) -> PrintSession | None:
        session = self._sessions.get(chat_id)
        if session is not None:
            session.touch()
        return session

    def get_or_create_session(
        self,
        chat_id: int,
        default_mode: JobMode = JobMode.ID_CARD,
    ) -> PrintSession:
        existing = self._sessions.get(chat_id)
        if existing is not None:
            existing.touch()
            return existing
        return self.create_session(chat_id, mode=default_mode)

    def create_session(
        self,
        chat_id: int,
        mode: JobMode = JobMode.ID_CARD,
    ) -> PrintSession:
        # Wipe any previous session for this chat first
        self.clear_session(chat_id)
        session_id = uuid.uuid4().hex
        workspace = _BASE_TEMP_ROOT / session_id
        workspace.mkdir(parents=True, exist_ok=True)
        session = PrintSession(
            session_id=session_id,
            chat_id=chat_id,
            workspace_dir=workspace,
            mode=mode,
        )
        self._sessions[chat_id] = session
        return session

    def clear_session(self, chat_id: int) -> bool:
        session = self._sessions.pop(chat_id, None)
        if session is None:
            return False
        secure_wipe_directory(session.workspace_dir)
        return True

    def clear_all(self) -> int:
        chat_ids = list(self._sessions.keys())
        count = 0
        for cid in chat_ids:
            if self.clear_session(cid):
                count += 1
        cleanup_stale_root_dirs()
        return count

    def purge_expired(self) -> int:
        now = datetime.now(timezone.utc)
        expired_ids = [
            cid
            for cid, sess in self._sessions.items()
            if (now - sess.updated_at) > self._ttl
        ]
        for cid in expired_ids:
            self.clear_session(cid)
            logger.info("Expired ephemeral session wiped (count=1)")
        return len(expired_ids)

    def start_reaper(self, interval_seconds: int = 60) -> None:
        if self._reaper_task is not None and not self._reaper_task.done():
            return

        async def _reap_loop() -> None:
            while True:
                await asyncio.sleep(interval_seconds)
                try:
                    self.purge_expired()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Reaper error: %s", exc)

        self._reaper_task = asyncio.create_task(_reap_loop(), name="session_ttl_reaper")

    async def stop_reaper(self) -> None:
        if self._reaper_task is not None:
            self._reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper_task
            self._reaper_task = None
        self.clear_all()
