from __future__ import annotations

import json
from pathlib import Path

import aiosqlite

from bot.models import CutGuideStyle, EnhancementMode, UserPreferences
from bot.privacy import anonymize_chat_id


class PreferencesStore:
    """Stores ONLY non-sensitive print preferences keyed by one-way hashed chat ID."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def init(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self._db_path)
        await self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_prefs (
                chat_key TEXT PRIMARY KEY,
                prefs_json TEXT NOT NULL
            )
            """
        )
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def get(self, chat_id: int) -> UserPreferences:
        if self._conn is None:
            return UserPreferences()
        key = anonymize_chat_id(chat_id)
        async with self._conn.execute(
            "SELECT prefs_json FROM user_prefs WHERE chat_key = ?",
            (key,),
        ) as cursor:
            row = await cursor.fetchone()
        if not row:
            return UserPreferences()
        try:
            data = json.loads(row[0])
            return UserPreferences(
                default_dpi=int(data.get("default_dpi", 300)),
                default_enhance=EnhancementMode(data.get("default_enhance", EnhancementMode.AUTO.value)),
                cut_guides=CutGuideStyle(data.get("cut_guides", CutGuideStyle.DASHED_BOX.value)),
                duplex_offset_x_mm=float(data.get("duplex_offset_x_mm", 0.0)),
                duplex_offset_y_mm=float(data.get("duplex_offset_y_mm", 0.0)),
                auto_delete_output_sec=int(data.get("auto_delete_output_sec", 0)),
                also_send_png=bool(data.get("also_send_png", False)),
                rounded_corners=bool(data.get("rounded_corners", True)),
            )
        except Exception:  # noqa: BLE001
            return UserPreferences()

    async def save(self, chat_id: int, prefs: UserPreferences) -> None:
        if self._conn is None:
            return
        key = anonymize_chat_id(chat_id)
        payload = json.dumps(
            {
                "default_dpi": prefs.default_dpi,
                "default_enhance": prefs.default_enhance.value,
                "cut_guides": prefs.cut_guides.value,
                "duplex_offset_x_mm": round(prefs.duplex_offset_x_mm, 2),
                "duplex_offset_y_mm": round(prefs.duplex_offset_y_mm, 2),
                "auto_delete_output_sec": prefs.auto_delete_output_sec,
                "also_send_png": prefs.also_send_png,
                "rounded_corners": prefs.rounded_corners,
            }
        )
        await self._conn.execute(
            """
            INSERT INTO user_prefs (chat_key, prefs_json)
            VALUES (?, ?)
            ON CONFLICT(chat_key) DO UPDATE SET prefs_json = excluded.prefs_json
            """,
            (key, payload),
        )
        await self._conn.commit()
