from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# Exact ISO 216 A4 dimensions in millimeters
A4_WIDTH_MM: float = 210.0
A4_HEIGHT_MM: float = 297.0
MM_PER_INCH: float = 25.4
POINTS_PER_INCH: float = 72.0


def mm_to_pt(mm: float) -> float:
    """Convert millimeters to PDF points (1/72 inch)."""
    return mm * POINTS_PER_INCH / MM_PER_INCH


def pt_to_mm(pt: float) -> float:
    """Convert PDF points to millimeters."""
    return pt * MM_PER_INCH / POINTS_PER_INCH


def mm_to_px(mm: float, dpi: int = 300) -> int:
    """Convert millimeters to pixel count at a target DPI."""
    return max(1, round(mm * dpi / MM_PER_INCH))


@dataclass(frozen=True)
class PhysicalSize:
    """Exact real-world physical print size in millimeters."""

    name: str
    width_mm: float
    height_mm: float
    corner_radius_mm: float = 0.0
    description: str = ""

    @property
    def aspect_ratio(self) -> float:
        return self.width_mm / self.height_mm


# Standard real-world print sizes
CR80_CARD = PhysicalSize(
    name="CR80 ID Card",
    width_mm=85.60,
    height_mm=53.98,
    corner_radius_mm=3.18,
    description="ISO/IEC 7810 ID-1 (Aadhaar, PAN, DL, Voter ID, ATM/Debit)",
)

VISITING_CARD = PhysicalSize(
    name="Visiting Card",
    width_mm=89.0,
    height_mm=51.0,
    corner_radius_mm=1.5,
    description="Standard business/visiting card",
)

PASSPORT_35X45 = PhysicalSize(
    name="Passport 35×45 mm",
    width_mm=35.0,
    height_mm=45.0,
    description="India, UK, EU, Schengen Passport & Visa",
)

PASSPORT_51X51 = PhysicalSize(
    name="Passport 51×51 mm (2×2 in)",
    width_mm=51.0,
    height_mm=51.0,
    description="US Visa, OCI, 2×2 inch square photo",
)

PHOTO_25X35 = PhysicalSize(
    name="Stamp / PAN 25×35 mm",
    width_mm=25.0,
    height_mm=35.0,
    description="PAN card / exam admit / stamp size",
)

PHOTO_4X6 = PhysicalSize(
    name="Postcard 4×6 in",
    width_mm=101.6,
    height_mm=152.4,
    description="4×6 inch joint / postcard photo",
)

PASSPORT_35X35 = PhysicalSize(
    name="Square 35×35 mm",
    width_mm=35.0,
    height_mm=35.0,
    description="Square passport / ID / school photo",
)

PHOTO_30X40 = PhysicalSize(
    name="Photo 30×40 mm",
    width_mm=30.0,
    height_mm=40.0,
    description="College / EU / miniature portrait",
)

PHOTO_40X50 = PhysicalSize(
    name="Visa 40×50 mm",
    width_mm=40.0,
    height_mm=50.0,
    description="Large visa / studio portrait",
)

PHOTO_5X7 = PhysicalSize(
    name="Studio 5×7 in",
    width_mm=127.0,
    height_mm=177.8,
    description="5×7 inch studio print",
)

PASSPORT_SIZES: dict[str, PhysicalSize] = {
    "35x45": PASSPORT_35X45,
    "51x51": PASSPORT_51X51,
    "25x35": PHOTO_25X35,
    "35x35": PASSPORT_35X35,
    "30x40": PHOTO_30X40,
    "40x50": PHOTO_40X50,
    "4x6": PHOTO_4X6,
    "5x7": PHOTO_5X7,
}


class Settings(BaseSettings):
    """Application runtime configuration loaded from environment or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    bot_token: str = ""
    default_dpi: int = 300
    max_upload_mb: int = 20
    session_ttl_seconds: int = 600
    auto_delete_output_seconds: int = 0
    prefs_db_path: Path = Path("data/prefs.sqlite3")

    # Optional owner & webhook deployment
    owner_id: str = ""
    webhook_url: str = ""
    webhook_secret: str = ""
    webhook_host: str = "0.0.0.0"
    webhook_port: int = 8080

    # Safety bounds
    max_batch_cards: int = 24
    max_pdf_pages: int = 20
