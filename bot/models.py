from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Literal


class JobMode(str, Enum):
    ID_CARD = "id_card"
    PASSPORT_PHOTO = "passport_photo"
    FORM_UPLOAD = "form_upload"


class EnhancementMode(str, Enum):
    AUTO = "auto"
    NATURAL = "natural"
    SCAN_PRO = "scan_pro"
    BW_PHOTOCOPY = "bw_photocopy"
    RAW = "raw"


class CropMode(str, Enum):
    AUTO_PERSPECTIVE = "auto_perspective"
    SMART_FIT = "smart_fit"
    E_AADHAAR_CUTOUT = "e_aadhaar_cutout"


class IdLayout(str, Enum):
    SIDE_BY_SIDE = "side_by_side"
    STACKED_FOLD = "stacked_fold"
    DUPLEX_LONG_EDGE = "duplex_long"
    DUPLEX_SHORT_EDGE = "duplex_short"
    MULTI_COPY_4 = "multi_4"
    MULTI_COPY_8 = "multi_8"
    MULTI_COPY_10 = "multi_10"
    SINGLE_CARD = "single_card"


class CutGuideStyle(str, Enum):
    DASHED_BOX = "dashed_box"
    THIN_BORDER = "thin_border"
    CROP_MARKS = "crop_marks"
    NONE = "none"


class PassportBgMode(str, Enum):
    ORIGINAL = "original"
    WHITE = "white"
    LIGHT_BLUE = "light_blue"
    SOFT_GRAY = "soft_gray"


class SignatureInkMode(str, Enum):
    AUTO_BLACK = "auto_black"
    BLUE_INK = "blue_ink"
    CLEAN_ORIGINAL = "clean_original"


class PhotoFitMode(str, Enum):
    AUTO_FACE = "auto_face"
    FIT_WHOLE = "fit_whole"
    FILL_CENTER = "fill_center"


class AttireStyle(str, Enum):
    NONE = "none"
    BLACK_BLAZER = "black_blazer"
    NAVY_BLAZER = "navy_blazer"
    WHITE_SHIRT = "white_shirt"


class DocMarginPreset(str, Enum):
    COMPACT = "compact"      # 5 mm margin
    STANDARD = "standard"    # 10 mm margin
    BORDERLESS = "borderless"  # 0 mm margin


@dataclass
class UserPreferences:
    """Non-sensitive user preferences (contains zero document or personal data)."""

    default_dpi: int = 300
    default_enhance: EnhancementMode = EnhancementMode.AUTO
    cut_guides: CutGuideStyle = CutGuideStyle.DASHED_BOX
    duplex_offset_x_mm: float = 0.0
    duplex_offset_y_mm: float = 0.0
    auto_delete_output_sec: int = 0
    also_send_png: bool = False
    rounded_corners: bool = True


@dataclass
class ProcessedAsset:
    """Represents one processed image/page in an active ephemeral session."""

    asset_id: str
    raw_path: Path
    processed_path: Path
    label: str = "Card"
    crop_mode: CropMode = CropMode.AUTO_PERSPECTIVE
    enhance_mode: EnhancementMode = EnhancementMode.AUTO
    rotation_deg: int = 0
    width_px: int = 0
    height_px: int = 0
    effective_dpi: int = 300
    card_confidence: float = 0.0
    face_detected: bool = False
    passport_bg: PassportBgMode = PassportBgMode.ORIGINAL
    zoom_factor: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    brightness: int = 0
    contrast: float = 1.0
    name_date_strip: str | None = None
    ink_mode: SignatureInkMode = SignatureInkMode.AUTO_BLACK
    warnings: list[str] = field(default_factory=list)


@dataclass
class PrintSession:
    """Ephemeral per-chat working session, automatically wiped on completion or TTL."""

    session_id: str
    chat_id: int
    workspace_dir: Path
    mode: JobMode = JobMode.ID_CARD
    assets: list[ProcessedAsset] = field(default_factory=list)
    id_layout: IdLayout = IdLayout.SIDE_BY_SIDE
    passport_size_key: str = "35x45"
    passport_count: int = 8
    passport_bg: PassportBgMode = PassportBgMode.ORIGINAL
    # Interactive photo studio edits
    photo_fit_mode: PhotoFitMode = PhotoFitMode.AUTO_FACE
    custom_print_size_mm: tuple[float, float] | None = None
    studio_enhance: bool = True
    align_pose: bool = True
    attire_style: AttireStyle = AttireStyle.NONE
    photo_zoom: float = 1.0
    photo_pan_x: float = 0.0
    photo_pan_y: float = 0.0
    photo_brightness: int = 0
    photo_contrast: float = 1.0
    photo_name_date: str | None = None
    # Online Exam / Govt Form Upload state
    form_preset_id: str = "ssc"
    form_slot_key: str = "photo"
    custom_slot_spec_json: str | None = None
    signature_ink_mode: SignatureInkMode = SignatureInkMode.AUTO_BLACK
    # Document scan state
    doc_margin: DocMarginPreset = DocMarginPreset.STANDARD
    enhance_override: EnhancementMode | None = None
    cut_guides_override: CutGuideStyle | None = None
    pdf_password_protected_path: Path | None = None
    show_more_options: bool = False
    studio_card_message_id: int | None = None
    preview_message_ids: list[int] = field(default_factory=list)
    ephemeral_message_ids: list[int] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc)

    @property
    def active_asset(self) -> ProcessedAsset | None:
        return self.assets[-1] if self.assets else None


# Type alias for output formats
OutputFormat = Literal["pdf", "png"]
