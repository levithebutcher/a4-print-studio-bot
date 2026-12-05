from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bot.config import A4_HEIGHT_MM, A4_WIDTH_MM, CR80_CARD, PASSPORT_SIZES, PhysicalSize
from bot.models import (
    AttireStyle,
    CropMode,
    CutGuideStyle,
    EnhancementMode,
    IdLayout,
    JobMode,
    PassportBgMode,
    PhotoFitMode,
    PrintSession,
    ProcessedAsset,
    SignatureInkMode,
    UserPreferences,
)
from bot.pdf.engine import generate_a4_pdf, render_pdf_preview_png
from bot.pdf.layouts import (
    PlacedItem,
    compute_batch_sheet_layout,
    compute_document_fit_layout,
    compute_id_card_layout,
    compute_passport_grid_layout,
)
from bot.presets.registry import FormSlotSpec, get_preset_registry
from bot.vision.detector import detect_and_warp
from bot.vision.enhancer import enhance_document
from bot.vision.form_export import (
    FormExportResult,
    clean_signature_or_stamp,
    encode_image_to_kb_range,
    fit_photo_to_pixels,
    fit_signature_to_canvas,
)
from bot.vision.portrait import frame_passport_photo
from bot.vision.quality import (
    build_quality_warnings,
    compute_effective_dpi,
    estimate_blur_score,
    load_image_exif_clean,
    rotate_image_90,
    save_clean_image,
)


@dataclass
class RenderBundle:
    pdf_path: Path
    preview_png_path: Path
    page_count: int
    placed_count: int
    summary_text: str
    hires_png_paths: list[Path]


@dataclass
class FormRenderBundle:
    export_result: FormExportResult
    preview_png_path: Path
    summary_text: str


def resolve_passport_size(session: PrintSession) -> PhysicalSize:
    """Resolve active print photo size from custom_print_size_mm or PASSPORT_SIZES."""
    if session.custom_print_size_mm is not None:
        w_mm, h_mm = session.custom_print_size_mm
        return PhysicalSize(
            name=f"Custom {w_mm:g}×{h_mm:g} mm",
            width_mm=w_mm,
            height_mm=h_mm,
        )
    return PASSPORT_SIZES.get(session.passport_size_key, PASSPORT_SIZES["35x45"])


def resolve_form_slot(session: PrintSession) -> tuple[str, FormSlotSpec, str]:
    """Resolve the active ExamPreset name, FormSlotSpec, and guidance note."""
    if session.custom_slot_spec_json:
        spec = FormSlotSpec.model_validate_json(session.custom_slot_spec_json)
        return "Custom Form Spec", spec, "Custom pixel & KB rules"

    reg = get_preset_registry()
    preset = reg.get(session.form_preset_id) or reg.all_presets()[0]
    slot = preset.slots.get(session.form_slot_key)
    if slot is None:
        first_key = next(iter(preset.slots.keys()))
        session.form_slot_key = first_key
        slot = preset.slots[first_key]
    return preset.name, slot, preset.notes


def _is_signature_slot(slot_key: str) -> bool:
    return slot_key in {"signature", "thumb", "declaration"}


def _target_mm_for_mode(session: PrintSession) -> tuple[float, float]:
    if session.mode in {JobMode.ID_CARD, JobMode.BATCH_SHEET}:
        return CR80_CARD.width_mm, CR80_CARD.height_mm
    if session.mode == JobMode.PASSPORT_PHOTO:
        spec = PASSPORT_SIZES.get(session.passport_size_key, PASSPORT_SIZES["35x45"])
        return spec.width_mm, spec.height_mm
    return A4_WIDTH_MM - 20.0, A4_HEIGHT_MM - 20.0


def process_raw_image_sync(
    raw_path: Path,
    workspace_dir: Path,
    mode: JobMode,
    enhance_mode: EnhancementMode = EnhancementMode.AUTO,
    crop_mode: CropMode = CropMode.AUTO_PERSPECTIVE,
    rotation_deg: int = 0,
    passport_size_key: str = "35x45",
    passport_bg: PassportBgMode = PassportBgMode.ORIGINAL,
    label: str = "Card",
    asset_id: str | None = None,
    *,
    fit_mode: PhotoFitMode = PhotoFitMode.AUTO_FACE,
    custom_print_size_mm: tuple[float, float] | None = None,
    studio_enhance: bool = True,
    align_pose: bool = True,
    attire_style: AttireStyle = AttireStyle.NONE,
    zoom_factor: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    brightness: int = 0,
    contrast: float = 1.0,
    name_date_strip: str | None = None,
    ink_mode: SignatureInkMode = SignatureInkMode.AUTO_BLACK,
    form_slot_spec: FormSlotSpec | None = None,
    form_slot_key: str = "photo",
    uploaded_as_photo: bool = False,
) -> ProcessedAsset:
    """Run CV detection/framing/enhancement synchronously (intended for asyncio.to_thread)."""
    aid = asset_id or uuid.uuid4().hex[:10]
    clean_raw_path = workspace_dir / f"raw_{aid}.png"
    processed_path = workspace_dir / f"proc_{aid}.png"

    bgr = load_image_exif_clean(raw_path)
    src_h, src_w = bgr.shape[:2]
    src_min_dim = min(src_h, src_w)
    if not clean_raw_path.exists():
        save_clean_image(bgr, clean_raw_path)

    if rotation_deg % 360 != 0:
        bgr = rotate_image_90(bgr, rotation_deg)

    confidence = 1.0
    used_crop = False
    face_detected = False
    cropped_min_dim = 0

    if mode == JobMode.PASSPORT_PHOTO:
        if custom_print_size_mm is not None:
            spec = PhysicalSize(
                name=f"Custom {custom_print_size_mm[0]:g}×{custom_print_size_mm[1]:g} mm",
                width_mm=custom_print_size_mm[0],
                height_mm=custom_print_size_mm[1],
            )
        else:
            spec = PASSPORT_SIZES.get(passport_size_key, PASSPORT_SIZES["35x45"])
        portrait = frame_passport_photo(
            bgr,
            spec,
            bg_mode=passport_bg,
            fit_mode=fit_mode,
            studio_enhance=studio_enhance,
            align_pose=align_pose,
            attire_style=attire_style,
            zoom_factor=zoom_factor,
            pan_x=pan_x,
            pan_y=pan_y,
            brightness=brightness,
            contrast=contrast,
            name_date_strip=name_date_strip,
        )
        out_bgr = portrait.bgr
        face_detected = portrait.face_detected
        if enhance_mode not in {EnhancementMode.RAW, EnhancementMode.AUTO}:
            out_bgr = enhance_document(out_bgr, mode=enhance_mode, is_id_card=True)
        target_w_mm, target_h_mm = spec.width_mm, spec.height_mm
    elif mode == JobMode.FORM_UPLOAD:
        target_w = form_slot_spec.width_px if form_slot_spec else 350
        target_h = form_slot_spec.height_px if form_slot_spec else 450
        if _is_signature_slot(form_slot_key):
            cleaned = clean_signature_or_stamp(
                bgr,
                ink_mode=ink_mode,
                brightness=brightness,
                contrast=contrast,
                is_thumb_or_declaration=form_slot_key in {"thumb", "declaration"},
            )
            out_bgr = fit_signature_to_canvas(cleaned, target_w, target_h)
        else:
            portrait = frame_passport_photo(
                bgr,
                bg_mode=passport_bg,
                target_aspect=target_w / max(1, target_h),
                fit_mode=fit_mode,
                studio_enhance=studio_enhance,
                align_pose=align_pose,
                attire_style=attire_style,
                zoom_factor=zoom_factor,
                pan_x=pan_x,
                pan_y=pan_y,
                brightness=brightness,
                contrast=contrast,
                name_date_strip=(
                    name_date_strip
                    if (form_slot_spec is None or form_slot_spec.allow_name_date_strip)
                    else None
                ),
            )
            face_detected = portrait.face_detected
            cropped_min_dim = min(portrait.bgr.shape[0], portrait.bgr.shape[1])
            out_bgr = fit_photo_to_pixels(portrait.bgr, target_w, target_h)
        dpi_val = form_slot_spec.dpi if form_slot_spec else 200
        target_w_mm = target_w * 25.4 / dpi_val
        target_h_mm = target_h * 25.4 / dpi_val
    else:
        is_card = mode in {JobMode.ID_CARD, JobMode.BATCH_SHEET}
        det = detect_and_warp(bgr, crop_mode=crop_mode, is_id_card=is_card)
        confidence = det.confidence
        used_crop = det.used_perspective_crop
        out_bgr = enhance_document(det.warped_bgr, mode=enhance_mode, is_id_card=is_card)
        if is_card:
            target_w_mm, target_h_mm = CR80_CARD.width_mm, CR80_CARD.height_mm
        else:
            target_w_mm, target_h_mm = A4_WIDTH_MM - 20.0, A4_HEIGHT_MM - 20.0

    workspace_dir.mkdir(parents=True, exist_ok=True)
    save_clean_image(out_bgr, processed_path)
    h, w = out_bgr.shape[:2]
    if cropped_min_dim == 0:
        cropped_min_dim = min(h, w)
    eff_dpi = compute_effective_dpi(w, h, target_w_mm, target_h_mm)
    blur = estimate_blur_score(out_bgr)
    warnings = build_quality_warnings(
        eff_dpi,
        blur,
        confidence,
        used_crop,
        uploaded_as_photo=uploaded_as_photo,
        src_min_dim=src_min_dim,
        cropped_min_dim=cropped_min_dim,
    )

    return ProcessedAsset(
        asset_id=aid,
        raw_path=clean_raw_path,
        processed_path=processed_path,
        label=label,
        crop_mode=crop_mode,
        enhance_mode=enhance_mode,
        rotation_deg=rotation_deg % 360,
        width_px=w,
        height_px=h,
        effective_dpi=eff_dpi,
        card_confidence=confidence,
        face_detected=face_detected,
        passport_bg=passport_bg,
        zoom_factor=zoom_factor,
        pan_x=pan_x,
        pan_y=pan_y,
        brightness=brightness,
        contrast=contrast,
        name_date_strip=name_date_strip,
        ink_mode=ink_mode,
        warnings=warnings,
    )


def reprocess_existing_asset_sync(
    asset: ProcessedAsset,
    session: PrintSession,
    crop_mode: CropMode | None = None,
    enhance_mode: EnhancementMode | None = None,
    rotation_deg: int | None = None,
    passport_bg: PassportBgMode | None = None,
    zoom_factor: float | None = None,
    pan_x: float | None = None,
    pan_y: float | None = None,
    brightness: int | None = None,
    contrast: float | None = None,
    name_date_strip: str | None = ...,
    ink_mode: SignatureInkMode | None = None,
) -> ProcessedAsset:
    """Re-run processing from the clean raw image with updated user controls."""
    slot_spec = None
    if session.mode == JobMode.FORM_UPLOAD:
        _, slot_spec, _ = resolve_form_slot(session)

    strip_val = asset.name_date_strip if name_date_strip is ... else name_date_strip
    return process_raw_image_sync(
        raw_path=asset.raw_path,
        workspace_dir=session.workspace_dir,
        mode=session.mode,
        enhance_mode=enhance_mode if enhance_mode is not None else asset.enhance_mode,
        crop_mode=crop_mode if crop_mode is not None else asset.crop_mode,
        rotation_deg=rotation_deg if rotation_deg is not None else asset.rotation_deg,
        passport_size_key=session.passport_size_key,
        passport_bg=passport_bg if passport_bg is not None else asset.passport_bg,
        label=asset.label,
        asset_id=asset.asset_id,
        zoom_factor=zoom_factor if zoom_factor is not None else session.photo_zoom,
        fit_mode=session.photo_fit_mode,
        custom_print_size_mm=session.custom_print_size_mm,
        studio_enhance=session.studio_enhance,
        align_pose=session.align_pose,
        attire_style=session.attire_style,
        pan_x=pan_x if pan_x is not None else session.photo_pan_x,
        pan_y=pan_y if pan_y is not None else session.photo_pan_y,
        brightness=brightness if brightness is not None else session.photo_brightness,
        contrast=contrast if contrast is not None else session.photo_contrast,
        name_date_strip=strip_val if strip_val is not None else session.photo_name_date,
        ink_mode=ink_mode if ink_mode is not None else session.signature_ink_mode,
        form_slot_spec=slot_spec,
        form_slot_key=session.form_slot_key,
    )


def _compute_placed_items(session: PrintSession, assets_bgr: list[np.ndarray], prefs: UserPreferences) -> list[PlacedItem]:
    if session.mode == JobMode.ID_CARD:
        return compute_id_card_layout(
            asset_count=len(assets_bgr),
            layout=session.id_layout,
            card_spec=CR80_CARD,
            duplex_offset_x_mm=prefs.duplex_offset_x_mm,
            duplex_offset_y_mm=prefs.duplex_offset_y_mm,
        )
    if session.mode == JobMode.BATCH_SHEET:
        return compute_batch_sheet_layout(len(assets_bgr), card_spec=CR80_CARD)
    if session.mode == JobMode.PASSPORT_PHOTO:
        spec = resolve_passport_size(session)
        return compute_passport_grid_layout(spec, count=session.passport_count)
    # DOCUMENT mode
    dims = [(img.shape[1], img.shape[0]) for img in assets_bgr]
    return compute_document_fit_layout(dims, margin_preset=session.doc_margin)


def _create_passport_studio_composite(
    single_bgr: np.ndarray,
    sheet_png_path: Path,
    out_path: Path,
    subtitle: str = "A4 Sheet Layout",
) -> None:
    """Create a sleek dark-header side-by-side studio card: Close-Up Photo (left) + A4 Sheet (right)."""
    sheet_bgr = load_image_exif_clean(sheet_png_path)
    sh, sw = sheet_bgr.shape[:2]

    header_h = 54
    target_h = max(780, sh + header_h + 44)
    inner_sh = target_h - header_h - 44
    inner_sw = max(1, round(sw * (inner_sh / sh)))
    sheet_resized = cv2.resize(sheet_bgr, (inner_sw, inner_sh), interpolation=cv2.INTER_AREA)

    right_w = inner_sw + 48
    right_panel = np.full((target_h, right_w, 3), (242, 238, 234), dtype=np.uint8)
    sx, sy = 24, header_h + 22
    # Soft drop shadow + crisp card frame
    cv2.rectangle(right_panel, (sx + 4, sy + 4), (sx + inner_sw + 4, sy + inner_sh + 4), (212, 208, 202), -1)
    cv2.rectangle(right_panel, (sx - 1, sy - 1), (sx + inner_sw + 1, sy + inner_sh + 1), (168, 176, 188), 2)
    right_panel[sy : sy + inner_sh, sx : sx + inner_sw] = sheet_resized

    left_w = max(410, round(target_h * 0.60))
    panel_bg = np.full((target_h, left_w, 3), (247, 244, 241), dtype=np.uint8)
    ph, pw = single_bgr.shape[:2]
    max_pw = left_w - 56
    max_ph = target_h - header_h - 52
    scale = min(1.6, max_pw / max(1, pw), max_ph / max(1, ph))
    rw, rh = max(1, round(pw * scale)), max(1, round(ph * scale))
    portrait_res = cv2.resize(
        single_bgr,
        (rw, rh),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4,
    )
    ox = (left_w - rw) // 2
    oy = header_h + 22 + (max_ph - rh) // 2
    cv2.rectangle(panel_bg, (ox + 4, oy + 4), (ox + rw + 4, oy + rh + 4), (212, 208, 202), -1)
    cv2.rectangle(panel_bg, (ox - 1, oy - 1), (ox + rw + 1, oy + rh + 1), (168, 176, 188), 2)
    panel_bg[oy : oy + rh, ox : ox + rw] = portrait_res

    divider = np.full((target_h, 4, 3), (216, 220, 226), dtype=np.uint8)
    combined = np.hstack([panel_bg, divider, right_panel])
    # Sleek dark slate header bar across top
    combined[:header_h, :] = (42, 26, 15)  # #0F172A BGR

    pil = Image.fromarray(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arialbd.ttf", 21)
    except OSError:
        font = ImageFont.load_default()
    draw.text((24, 15), "CLOSE-UP PREVIEW", fill=(241, 245, 249), font=font)
    draw.text((left_w + 26, 15), subtitle, fill=(147, 197, 253), font=font)
    pil.save(out_path, format="PNG", compress_level=4)


def build_session_output_sync(
    session: PrintSession,
    prefs: UserPreferences,
    include_hires_png: bool = False,
    pdf_password: str | None = None,
    studio_composite_preview: bool = False,
) -> RenderBundle:
    """Generate the calibrated A4 PDF and preview PNG for the current session."""
    assets_bgr = [load_image_exif_clean(a.processed_path) for a in session.assets]
    placed = _compute_placed_items(session, assets_bgr, prefs)
    if session.cut_guides_override is not None:
        cut_guides = session.cut_guides_override
    elif session.mode == JobMode.PASSPORT_PHOTO and prefs.cut_guides == CutGuideStyle.DASHED_BOX:
        cut_guides = CutGuideStyle.THIN_BORDER
    else:
        cut_guides = prefs.cut_guides

    out_id = uuid.uuid4().hex[:8]
    pdf_path = session.workspace_dir / f"A4_Print_{out_id}.pdf"
    preview_path = session.workspace_dir / f"Preview_{out_id}.png"

    generate_a4_pdf(
        assets_bgr=assets_bgr,
        placed_items=placed,
        output_pdf_path=pdf_path,
        dpi=prefs.default_dpi,
        cut_guides=cut_guides,
        rounded_corners=prefs.rounded_corners,
        job_mode=session.mode,
        pdf_password=pdf_password,
    )
    render_pdf_preview_png(pdf_path, preview_path, page_index=0, dpi=140)

    if studio_composite_preview and session.mode == JobMode.PASSPORT_PHOTO and assets_bgr:
        comp_path = session.workspace_dir / f"StudioPreview_{out_id}.png"
        spec = resolve_passport_size(session)
        subtitle = f"A4 SHEET  •  {session.passport_count}x  ({spec.width_mm:g}×{spec.height_mm:g} mm)"
        _create_passport_studio_composite(assets_bgr[0], preview_path, comp_path, subtitle=subtitle)
        preview_path.unlink(missing_ok=True)
        preview_path = comp_path

    page_count = (max((p.page_index for p in placed), default=0)) + 1
    hires_pngs: list[Path] = []
    if include_hires_png:
        for pidx in range(page_count):
            hp = session.workspace_dir / f"A4_Print_{out_id}_p{pidx + 1}.png"
            render_pdf_preview_png(pdf_path, hp, page_index=pidx, dpi=prefs.default_dpi)
            hires_pngs.append(hp)

    summary = _build_summary(session, page_count, len(placed), cut_guides, prefs.default_dpi)
    return RenderBundle(
        pdf_path=pdf_path,
        preview_png_path=preview_path,
        page_count=page_count,
        placed_count=len(placed),
        summary_text=summary,
        hires_png_paths=hires_pngs,
    )


def _create_form_preview_image(formatted_bgr: np.ndarray, header_text: str, out_path: Path) -> None:
    """Render a sleek dark-header studio inspection card around the formatted pixel-exact asset."""
    fh, fw = formatted_bgr.shape[:2]
    header_h = 56
    canvas_w, canvas_h = 860, 700
    scale = min(560.0 / max(1, fw), 480.0 / max(1, fh))
    disp_w = max(80, round(fw * scale))
    disp_h = max(80, round(fh * scale))
    interp = cv2.INTER_NEAREST if scale > 2.2 else (cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4)
    disp = cv2.resize(formatted_bgr, (disp_w, disp_h), interpolation=interp)

    bg = np.full((canvas_h, canvas_w, 3), (242, 238, 234), dtype=np.uint8)
    bg[:header_h, :] = (42, 26, 15)  # #0F172A BGR
    ox = (canvas_w - disp_w) // 2
    oy = header_h + (canvas_h - header_h - disp_h) // 2
    cv2.rectangle(bg, (ox + 4, oy + 4), (ox + disp_w + 4, oy + disp_h + 4), (210, 206, 200), -1)
    cv2.rectangle(bg, (ox - 1, oy - 1), (ox + disp_w + 1, oy + disp_h + 1), (160, 170, 182), 2)
    bg[oy : oy + disp_h, ox : ox + disp_w] = disp

    pil = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arialbd.ttf", 21)
    except OSError:
        font = ImageFont.load_default()
    draw.text((26, 16), header_text, fill=(241, 245, 249), font=font)
    pil.save(out_path, format="PNG", compress_level=4)


def build_form_upload_output_sync(session: PrintSession) -> FormRenderBundle:
    """Build exact-pixel, exact-KB upload file + studio inspection preview for exams/portals."""
    preset_name, slot_spec, notes = resolve_form_slot(session)
    asset = session.assets[-1]
    formatted_bgr = load_image_exif_clean(asset.processed_path)

    ext = ".png" if slot_spec.format == "PNG" else ".jpg"
    out_id = uuid.uuid4().hex[:8]
    out_file = session.workspace_dir / f"Form_{session.form_slot_key}_{out_id}{ext}"
    preview_file = session.workspace_dir / f"FormPreview_{out_id}.png"

    export_res = encode_image_to_kb_range(
        bgr=formatted_bgr,
        out_path=out_file,
        fmt=slot_spec.format,
        min_kb=slot_spec.min_kb,
        max_kb=slot_spec.max_kb,
        dpi=slot_spec.dpi,
    )
    badge = f"{preset_name}  •  {slot_spec.width_px}×{slot_spec.height_px} px  •  {export_res.size_kb:.1f} KB"
    _create_form_preview_image(formatted_bgr, badge, preview_file)

    status_icon = "✅" if export_res.within_kb_bounds else "⚠️"
    card_lines = [
        f"📐 <b>Dimensions:</b> <code>{export_res.width_px} × {export_res.height_px} px</code> ({export_res.dpi} DPI)",
        f"{status_icon} <b>File Size:</b> <code>{export_res.size_kb:.1f} KB</code>  (Target: {slot_spec.min_kb:g}–{slot_spec.max_kb:g} KB {export_res.format})",
    ]
    lines = [
        f"📝 <b>{preset_name}</b> — <b>{slot_spec.label}</b>",
        f"<blockquote>" + "\n".join(card_lines) + "</blockquote>",
    ]
    extra_notes: list[str] = []
    if notes:
        extra_notes.append(f"ℹ️ {notes}")
    for w in asset.warnings:
        if w not in extra_notes:
            extra_notes.append(f"⚠️ {w}")
    for w in export_res.warnings:
        extra_notes.append(f"⚠️ {w}")
    if asset.warnings or export_res.warnings:
        lines.append("<blockquote>" + "\n".join(extra_notes) + "</blockquote>")
    elif extra_notes:
        lines.append("<blockquote expandable>📋 <b>Portal Rules &amp; Checks</b>\n" + "\n".join(extra_notes) + "</blockquote>")

    return FormRenderBundle(
        export_result=export_res,
        preview_png_path=preview_file,
        summary_text="\n".join(lines),
    )


def _build_summary(
    session: PrintSession,
    page_count: int,
    placed_count: int,
    cut_guides: CutGuideStyle,
    dpi: int,
) -> str:
    min_dpi = min((a.effective_dpi for a in session.assets), default=dpi)
    header = "🖨️ <b>Print Studio</b>"
    card_rows: list[str] = []

    if session.mode == JobMode.ID_CARD:
        layout_names = {
            IdLayout.SINGLE_CARD: "Single Card (85.6 × 54 mm)",
            IdLayout.SIDE_BY_SIDE: "Front + Back Side-by-Side",
            IdLayout.STACKED_FOLD: "Book-Fold (Fold center & laminate)",
            IdLayout.DUPLEX_LONG_EDGE: "2-Page Duplex (Long Edge)",
            IdLayout.DUPLEX_SHORT_EDGE: "2-Page Duplex (Short Edge)",
            IdLayout.MULTI_COPY_4: "4-Card Sheet (2×2 on A4)",
            IdLayout.MULTI_COPY_8: "8-Card Sheet (2×4 on A4)",
            IdLayout.MULTI_COPY_10: "10-Card Compact (2×5 on A4)",
        }
        header = "🪪 <b>ID Card Studio</b>"
        card_rows.append(f"🧩 <b>Layout:</b> {layout_names.get(session.id_layout, session.id_layout.value)}")
        card_rows.append("📏 <b>Size:</b> <code>85.6 × 54.0 mm</code> (ISO CR80)")
    elif session.mode == JobMode.PASSPORT_PHOTO:
        spec = resolve_passport_size(session)
        fit_names = {
            PhotoFitMode.AUTO_FACE: "Face Auto",
            PhotoFitMode.FIT_WHOLE: "Full Photo (No Crop)",
            PhotoFitMode.FILL_CENTER: "Fill Center",
        }
        header = "🖼️ <b>Photo Print Studio</b>"
        card_rows.append(f"📐 <b>Size:</b> <code>{spec.width_mm:g} × {spec.height_mm:g} mm</code> ({session.passport_count}× copies)")
        card_rows.append(f"🖼️ <b>Framing:</b> {fit_names.get(session.photo_fit_mode, 'Auto')}")
        edits: list[str] = []
        if abs(session.photo_zoom - 1.0) >= 0.05:
            edits.append(f"Zoom {session.photo_zoom:.2f}×")
        if session.photo_brightness != 0:
            edits.append(f"Bright {session.photo_brightness:+d}")
        if session.passport_bg != PassportBgMode.ORIGINAL:
            edits.append(f"BG: {session.passport_bg.value.replace('_', ' ').title()}")
        if session.photo_name_date:
            edits.append(f"Strip: {session.photo_name_date}")
        if session.studio_enhance and session.passport_bg != PassportBgMode.ORIGINAL:
            edits.append("Light Fix")
        if session.align_pose:
            edits.append("Level Tilt")
        if edits:
            card_rows.append(f"✨ <b>Active:</b> {' • '.join(edits)}")
    elif session.mode == JobMode.BATCH_SHEET:
        header = "📦 <b>Cyber Cafe Batch Sheet</b>"
        card_rows.append(f"🗂️ <b>Queue:</b> {len(session.assets)} cards → {page_count} A4 page(s)")
        card_rows.append("📏 <b>Size:</b> <code>85.6 × 54.0 mm</code> each")
    else:
        header = "📄 <b>Document A4 Scanner</b>"
        card_rows.append(f"📑 <b>Pages:</b> {len(session.assets)} page(s) • Margin: {session.doc_margin.value}")

    card_rows.append(f"🖨️ <b>Output:</b> {page_count} A4 page(s) • {placed_count} item(s) • ~{min_dpi} DPI")
    if cut_guides != CutGuideStyle.NONE and session.mode != JobMode.DOCUMENT:
        card_rows.append(f"✂️ <b>Cut Guides:</b> {cut_guides.value.replace('_', ' ').title()}")

    out_parts = [
        header,
        "<blockquote>" + "\n".join(card_rows) + "</blockquote>",
    ]

    seen_warnings: list[str] = []
    for a in session.assets:
        for w in a.warnings:
            if w not in seen_warnings:
                seen_warnings.append(w)
    if seen_warnings:
        out_parts.append(
            "<blockquote>⚠️ <b>Quality &amp; Resolution Notes</b>\n"
            + "\n".join(f"• {w}" for w in seen_warnings[:3])
            + "</blockquote>"
        )

    return "\n".join(out_parts)
