from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from bot.config import MM_PER_INCH, PhysicalSize

DEFAULT_PRESETS_PATH = Path(__file__).resolve().parent / "exam_presets.json"


class FormSlotSpec(BaseModel):
    """Exact pixel, KB, format, and DPI specification for an uploadable slot."""

    label: str
    width_px: int = Field(ge=20, le=6000)
    height_px: int = Field(ge=20, le=6000)
    min_kb: float = Field(default=1.0, ge=0.5, le=10240.0)
    max_kb: float = Field(default=200.0, ge=1.0, le=10240.0)
    format: Literal["JPEG", "PNG"] = "JPEG"
    dpi: int = Field(default=200, ge=72, le=1200)
    allow_name_date_strip: bool = False
    hint: str = ""


class ExamPreset(BaseModel):
    """One exam, job portal, or government form preset."""

    id: str
    name: str
    short_name: str
    category: Literal["exam", "govt_form", "custom"] = "exam"
    tags: list[str] = Field(default_factory=list)
    last_verified: str = ""
    notes: str = ""
    slots: dict[str, FormSlotSpec]


class PresetCatalog(BaseModel):
    version: str
    updated_at: str
    presets: list[ExamPreset]


class PresetRegistry:
    """Hot-reloadable registry backed by JSON so rules can be updated without code edits."""

    def __init__(self, json_path: Path = DEFAULT_PRESETS_PATH) -> None:
        self._path = json_path
        self._mtime_ns: int = -1
        self._catalog: PresetCatalog | None = None
        self._by_id: dict[str, ExamPreset] = {}
        self.reload()

    def reload(self) -> None:
        stat = self._path.stat()
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        catalog = PresetCatalog.model_validate(raw)
        self._catalog = catalog
        self._by_id = {p.id: p for p in catalog.presets}
        self._mtime_ns = stat.st_mtime_ns

    def reload_if_changed(self) -> bool:
        try:
            stat = self._path.stat()
            if stat.st_mtime_ns != self._mtime_ns:
                self.reload()
                return True
        except OSError:
            pass
        return False

    @property
    def version(self) -> str:
        self.reload_if_changed()
        return self._catalog.version if self._catalog else "unknown"

    def all_presets(self) -> list[ExamPreset]:
        self.reload_if_changed()
        return list(self._catalog.presets) if self._catalog else []

    def get(self, preset_id: str) -> ExamPreset | None:
        self.reload_if_changed()
        return self._by_id.get(preset_id)

    def search(self, query: str) -> list[ExamPreset]:
        self.reload_if_changed()
        q = query.strip().lower()
        if not q:
            return self.all_presets()
        tokens = [t for t in re.split(r"[\s,/]+", q) if t]
        matches: list[tuple[int, ExamPreset]] = []
        for preset in self.all_presets():
            hay = " ".join([preset.id, preset.name, preset.short_name, *preset.tags]).lower()
            score = 0
            for tok in tokens:
                if tok == preset.id or tok in preset.tags:
                    score += 3
                elif tok in hay:
                    score += 1
            if score > 0:
                matches.append((score, preset))
        matches.sort(key=lambda item: item[0], reverse=True)
        return [p for _, p in matches]


def parse_custom_spec(text: str, is_signature: bool = False) -> FormSlotSpec | None:
    """Parse flexible user spec strings like:
      - '200x230 20-50kb'
      - '140x60 10-20kb jpg'
      - '3.5x4.5cm 50kb'
      - '35x45mm 20-100kb png 300dpi'
      - '600x600 100kb'
    """
    cleaned = text.strip().lower()
    if not cleaned:
        return None

    dim_match = re.search(
        r"(\d+(?:\.\d+)?)\s*[x×*]\s*(\d+(?:\.\d+)?)\s*(px|mm|cm)?",
        cleaned,
    )
    if not dim_match:
        return None

    raw_w = float(dim_match.group(1))
    raw_h = float(dim_match.group(2))
    unit = dim_match.group(3) or "px"

    dpi_match = re.search(r"(\d{2,4})\s*dpi", cleaned)
    dpi = int(dpi_match.group(1)) if dpi_match else 200
    dpi = max(72, min(1200, dpi))

    if unit == "cm":
        w_px = round((raw_w * 10.0) * dpi / MM_PER_INCH)
        h_px = round((raw_h * 10.0) * dpi / MM_PER_INCH)
    elif unit == "mm":
        w_px = round(raw_w * dpi / MM_PER_INCH)
        h_px = round(raw_h * dpi / MM_PER_INCH)
    else:
        w_px = round(raw_w)
        h_px = round(raw_h)

    if not (20 <= w_px <= 6000 and 20 <= h_px <= 6000):
        return None

    # Parse KB range (e.g. '20-50kb', '10 to 20 kb', or single cap '50kb')
    min_kb = 4.0 if is_signature else 10.0
    max_kb = 50.0
    range_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*k?b?", cleaned)
    if range_match:
        a = float(range_match.group(1))
        b = float(range_match.group(2))
        min_kb, max_kb = min(a, b), max(a, b)
    else:
        single_kb = re.search(r"(?:max|under|<=|<)?\s*(\d+(?:\.\d+)?)\s*kb", cleaned)
        if single_kb:
            max_kb = float(single_kb.group(1))
            min_kb = max(1.0, min(min_kb, max_kb * 0.25))

    min_kb = max(0.5, min_kb)
    max_kb = max(min_kb + 1.0, min(10240.0, max_kb))

    fmt: Literal["JPEG", "PNG"] = "PNG" if "png" in cleaned else "JPEG"
    label = "Custom Signature" if is_signature else "Custom Photo"

    return FormSlotSpec(
        label=label,
        width_px=w_px,
        height_px=h_px,
        min_kb=min_kb,
        max_kb=max_kb,
        format=fmt,
        dpi=dpi,
        allow_name_date_strip=not is_signature,
        hint=f"{w_px}×{h_px} px, {min_kb:g}–{max_kb:g} KB {fmt} @ {dpi} DPI",
    )


def parse_custom_print_size_mm(text: str) -> PhysicalSize | None:
    """Parse print photo size in mm, cm, or inches (e.g. '35x45mm', '4x6in', '3.5x4.5cm', '50x70')."""
    cleaned = text.strip().lower()
    if not cleaned:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*[x×*]\s*(\d+(?:\.\d+)?)\s*(mm|cm|in|inch|inches|\")?", cleaned)
    if not m:
        return None
    w_val = float(m.group(1))
    h_val = float(m.group(2))
    unit = m.group(3) or "mm"

    if unit == "cm":
        w_mm, h_mm = w_val * 10.0, h_val * 10.0
    elif unit in {"in", "inch", "inches", '"'}:
        w_mm, h_mm = w_val * MM_PER_INCH, h_val * MM_PER_INCH
    else:
        # Heuristic: if both numbers <= 10 and no unit, e.g. "4x6" or "5x7", treat <=8 as inches?
        # Keep explicit default mm unless <= 10 and user typed standard inch pair like 4x6 / 5x7 / 2x2
        if m.group(3) is None and max(w_val, h_val) <= 10.0:
            w_mm, h_mm = w_val * MM_PER_INCH, h_val * MM_PER_INCH
        else:
            w_mm, h_mm = w_val, h_val

    if not (12.0 <= w_mm <= 200.0 and 12.0 <= h_mm <= 285.0):
        return None

    return PhysicalSize(
        name=f"Custom {w_mm:g}×{h_mm:g} mm",
        width_mm=round(w_mm, 2),
        height_mm=round(h_mm, 2),
        description="Custom photo print size",
    )


_DEFAULT_REGISTRY: PresetRegistry | None = None


def get_preset_registry() -> PresetRegistry:
    global _DEFAULT_REGISTRY  # noqa: PLW0603
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = PresetRegistry()
    return _DEFAULT_REGISTRY
