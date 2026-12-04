from __future__ import annotations

from aiogram.types import InlineKeyboardMarkup
from aiogram.utils.keyboard import InlineKeyboardBuilder

from bot.config import PASSPORT_SIZES
from bot.models import (
    AttireStyle,
    CropMode,
    CutGuideStyle,
    DocMarginPreset,
    EnhancementMode,
    IdLayout,
    JobMode,
    PassportBgMode,
    PhotoFitMode,
    PrintSession,
    SignatureInkMode,
    UserPreferences,
)
from bot.pdf.layouts import max_passport_capacity_auto
from bot.presets.registry import get_preset_registry
from bot.service import resolve_form_slot, resolve_passport_size


def start_menu_keyboard() -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.button(text="🪪 ID Card (Aadhaar / PAN / DL)", callback_data="mode:id_card")
    kb.button(text="🖼️ Photo Print Sheet (A4 Copies)", callback_data="mode:passport_photo")
    kb.button(text="📝 Exam / Form Photo & Sign (KB/px)", callback_data="mode:form_upload")
    kb.button(text="📄 Document / Certificate Scan", callback_data="mode:document")
    kb.button(text="📦 Batch Sheet (8 Cards / A4)", callback_data="mode:batch_sheet")
    kb.button(text="⚙️ Print Settings", callback_data="cfg:open")
    kb.button(text="🔒 Privacy Policy", callback_data="cfg:privacy")
    kb.adjust(1, 1, 1, 1, 1, 2)
    return kb.as_markup()


def _enhance_label(mode: EnhancementMode) -> str:
    return {
        EnhancementMode.AUTO: "Auto",
        EnhancementMode.NATURAL: "Natural",
        EnhancementMode.SCAN_PRO: "Scan Pro",
        EnhancementMode.BW_PHOTOCOPY: "B&W Saver",
        EnhancementMode.RAW: "Raw",
    }[mode]


def _cut_label(style: CutGuideStyle) -> str:
    return {
        CutGuideStyle.DASHED_BOX: "Dashed",
        CutGuideStyle.THIN_BORDER: "Thin Border",
        CutGuideStyle.CROP_MARKS: "Crop Marks",
        CutGuideStyle.NONE: "Off",
    }[style]


def form_preset_picker_keyboard(selected_id: str | None = None) -> InlineKeyboardMarkup:
    """Categorized inline selector of Indian exam, job portal, and govt form presets."""
    reg = get_preset_registry()
    kb = InlineKeyboardBuilder()
    presets = reg.all_presets()
    for p in presets:
        prefix = "✅ " if p.id == selected_id else ""
        kb.button(text=f"{prefix}{p.short_name}", callback_data=f"fm_pre:{p.id}")

    rows = [2] * (len(presets) // 2)
    if len(presets) % 2:
        rows.append(1)

    kb.button(text="✏️ Custom (W×H & KB)", callback_data="fm_cust:ask")
    kb.button(text="🔍 Search Exam", callback_data="fm_srch:ask")
    rows.append(2)

    kb.button(text="⬅️ Back to Editor", callback_data="fm_pick:close")
    rows.append(1)

    kb.adjust(*rows)
    return kb.as_markup()


def passport_more_sizes_keyboard(current_size: str, has_custom: bool = False) -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    extras = [
        ("30x40", "30×40 mm (School/EU)"),
        ("40x50", "40×50 mm (Large Visa)"),
        ("4x6", "4×6 in (Postcard/Joint)"),
        ("5x7", "5×7 in (Studio Print)"),
    ]
    for key, label in extras:
        prefix = "✅ " if (not has_custom and current_size == key) else ""
        kb.button(text=f"{prefix}{label}", callback_data=f"pp_sz:{key}")
    cust_prefix = "✅ " if has_custom else ""
    kb.button(text=f"{cust_prefix}✏️ Custom Size (mm/cm/in)", callback_data="pp_cust:ask")
    kb.button(text="⬅️ Back", callback_data="pp_more:back")
    kb.adjust(2, 2, 1, 1)
    return kb.as_markup()


def session_editor_keyboard(session: PrintSession, prefs: UserPreferences) -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    active = session.active_asset
    cur_enh = active.enhance_mode if active else EnhancementMode.AUTO
    cur_crop = active.crop_mode if active else CropMode.AUTO_PERSPECTIVE
    if session.cut_guides_override is not None:
        cur_cut = session.cut_guides_override
    elif session.mode == JobMode.PASSPORT_PHOTO and prefs.cut_guides == CutGuideStyle.DASHED_BOX:
        cur_cut = CutGuideStyle.THIN_BORDER
    else:
        cur_cut = prefs.cut_guides

    if session.mode == JobMode.ID_CARD:
        kb.button(text="🖨️ Print A4 PDF", callback_data="act:print")
        if len(session.assets) == 1:
            kb.button(text="➕ Add Back Side", callback_data="act:add_back")
        else:
            kb.button(text="🔀 Swap Front/Back", callback_data="act:swap")

        lay = session.id_layout
        kb.button(text=("✅ " if lay == IdLayout.SIDE_BY_SIDE else "") + "Side-by-Side", callback_data="idlay:side_by_side")
        kb.button(text=("✅ " if lay == IdLayout.STACKED_FOLD else "") + "Book-Fold", callback_data="idlay:stacked_fold")
        kb.button(text=("✅ " if lay == IdLayout.DUPLEX_LONG_EDGE else "") + "Duplex Long", callback_data="idlay:duplex_long")
        kb.button(text=("✅ " if lay == IdLayout.DUPLEX_SHORT_EDGE else "") + "Duplex Short", callback_data="idlay:duplex_short")

        kb.button(text=("✅ " if lay == IdLayout.SINGLE_CARD else "") + "1× Single", callback_data="idlay:single_card")
        kb.button(text=("✅ " if lay == IdLayout.MULTI_COPY_4 else "") + "4× Sheet", callback_data="idlay:multi_4")
        kb.button(text=("✅ " if lay == IdLayout.MULTI_COPY_8 else "") + "8× Sheet", callback_data="idlay:multi_8")
        kb.button(text=("✅ " if lay == IdLayout.MULTI_COPY_10 else "") + "10× Compact", callback_data="idlay:multi_10")

        kb.button(text="🔄 Rotate 90°", callback_data="act:rotate")
        crop_lbl = "Crop: Auto" if cur_crop == CropMode.AUTO_PERSPECTIVE else "Crop: Full Fit"
        kb.button(text=f"📐 {crop_lbl}", callback_data="act:toggle_crop")
        kb.button(text=f"🎨 {_enhance_label(cur_enh)}", callback_data="act:enh_cycle")

        kb.button(text=f"✂️ Cut: {_cut_label(cur_cut)}", callback_data="act:cut_cycle")
        kb.button(text="🔐 PIN-Locked PDF", callback_data="act:print_pin")
        kb.button(text="🗑️ Wipe Session", callback_data="act:wipe")

        kb.adjust(2, 4, 4, 3, 3)
        return kb.as_markup()

    if session.mode == JobMode.PASSPORT_PHOTO:
        kb.button(text="🖨️ Print A4 PDF", callback_data="act:print")
        kb.button(text="🔐 PIN PDF", callback_data="act:print_pin")
        kb.button(text="📝 Exam Upload", callback_data="act:to_form")

        fit = session.photo_fit_mode
        kb.button(text=("✅ " if fit == PhotoFitMode.AUTO_FACE else "") + "🎯 Face Auto", callback_data="pfit:auto_face")
        kb.button(text=("✅ " if fit == PhotoFitMode.FIT_WHOLE else "") + "🖼️ Full Photo", callback_data="pfit:fit_whole")
        kb.button(text=("✅ " if fit == PhotoFitMode.FILL_CENTER else "") + "✂️ Fill Center", callback_data="pfit:fill_center")

        sz = "" if session.custom_print_size_mm else session.passport_size_key
        kb.button(text=("✅ " if sz == "35x45" else "") + "35×45", callback_data="pp_sz:35x45")
        kb.button(text=("✅ " if sz == "51x51" else "") + "51×51", callback_data="pp_sz:51x51")
        kb.button(text=("✅ " if sz == "25x35" else "") + "25×35", callback_data="pp_sz:25x35")
        kb.button(text=("✅ " if sz == "4x6" else "") + "4×6\"", callback_data="pp_sz:4x6")
        kb.button(text=("✅ " if session.custom_print_size_mm else "") + "📏 More/Custom", callback_data="pp_more:open")

        spec = resolve_passport_size(session)
        cols, rows_cap, _ = max_passport_capacity_auto(spec)
        max_fit = cols * rows_cap
        cnt = session.passport_count
        if max_fit <= 4:
            counts = sorted(set(c for c in (1, 2, 4) if c <= max_fit))
            for n in counts:
                lbl = f"{n}× (Max)" if n == max_fit else f"{n}×"
                kb.button(text=("✅ " if cnt == n else "") + lbl, callback_data=f"pp_cnt:{n}")
            cnt_row_len = len(counts)
        else:
            counts = [c for c in (4, 5, 6, 8, 12) if c < max_fit]
            for n in counts:
                kb.button(text=("✅ " if cnt == n else "") + f"{n}×", callback_data=f"pp_cnt:{n}")
            kb.button(text=("✅ " if cnt == max_fit else "") + f"Max({max_fit})", callback_data=f"pp_cnt:{max_fit}")
            cnt_row_len = len(counts) + 1

        bg = session.passport_bg
        kb.button(text=("✅ " if bg == PassportBgMode.ORIGINAL else "") + "BG Orig", callback_data="pp_bg:original")
        kb.button(text=("✅ " if bg == PassportBgMode.WHITE else "") + "White", callback_data="pp_bg:white")
        kb.button(text=("✅ " if bg == PassportBgMode.LIGHT_BLUE else "") + "Blue", callback_data="pp_bg:light_blue")
        kb.button(text=("✅ " if bg == PassportBgMode.SOFT_GRAY else "") + "Gray", callback_data="pp_bg:soft_gray")

        kb.button(text="🔍+", callback_data="ped:zin")
        kb.button(text="🔍-", callback_data="ped:zout")
        kb.button(text="⬆️", callback_data="ped:up")
        kb.button(text="⬇️", callback_data="ped:down")
        kb.button(text="⬅️", callback_data="ped:left")
        kb.button(text="➡️", callback_data="ped:right")

        kb.button(text="☀️+", callback_data="ped:bplus")
        kb.button(text="☀️-", callback_data="ped:bminus")
        kb.button(text="🔄 90°", callback_data="act:rotate")
        strip_lbl = "🗓️ Clear Date" if session.photo_name_date else "🗓️ Name+Date"
        kb.button(text=strip_lbl, callback_data="ped:strip")
        kb.button(text="↺ Reset", callback_data="ped:reset")

        attire_lbl = {
            AttireStyle.NONE: "👔 Suit: Off",
            AttireStyle.BLACK_BLAZER: "👔 Suit: Black",
            AttireStyle.NAVY_BLAZER: "👔 Suit: Navy",
            AttireStyle.WHITE_SHIRT: "👔 White Shirt",
        }[session.attire_style]
        kb.button(text=f"✨ Studio: {'On' if session.studio_enhance else 'Off'}", callback_data="ped:studio")
        kb.button(text=f"⚖️ Align: {'On' if session.align_pose else 'Off'}", callback_data="ped:align")
        kb.button(text=attire_lbl, callback_data="ped:attire")

        kb.button(text=f"✂️ {_cut_label(cur_cut)}", callback_data="act:cut_cycle")
        kb.button(text="🗑️ Wipe Session", callback_data="act:wipe")

        kb.adjust(3, 3, 5, cnt_row_len, 4, 6, 5, 3, 2)
        return kb.as_markup()

    if session.mode == JobMode.FORM_UPLOAD:
        preset_name, slot_spec, _ = resolve_form_slot(session)
        reg = get_preset_registry()
        preset = reg.get(session.form_preset_id)

        kb.button(text=f"📤 Download {slot_spec.format} ({slot_spec.width_px}×{slot_spec.height_px})", callback_data="fm_exp:send")
        short_lbl = "Custom Spec" if session.custom_slot_spec_json else (preset.short_name if preset else preset_name)
        kb.button(text=f"🏛️ {short_lbl} ▾", callback_data="fm_pick:open")
        row_sizes = [1, 1]

        # Dynamic slot buttons (Photo / Signature / Thumb / Postcard etc.)
        if not session.custom_slot_spec_json and preset is not None:
            slot_keys = list(preset.slots.keys())
            slot_icons = {
                "photo": "🧑 Photo",
                "photo_square": "🧑 2×2\"",
                "signature": "✍️ Sign",
                "thumb": "👍 Thumb",
                "postcard": "📮 4×6",
                "declaration": "📜 Decl.",
            }
            for sk in slot_keys:
                lbl = slot_icons.get(sk, preset.slots[sk].label[:10])
                prefix = "✅ " if sk == session.form_slot_key else ""
                kb.button(text=f"{prefix}{lbl}", callback_data=f"fm_slot:{sk}")
            row_sizes.append(len(slot_keys))
        else:
            kb.button(text="✏️ Edit Custom Spec", callback_data="fm_cust:ask")
            row_sizes.append(1)

        is_sig = session.form_slot_key in {"signature", "thumb", "declaration"}
        if is_sig:
            ink = session.signature_ink_mode
            kb.button(text=("✅ " if ink == SignatureInkMode.AUTO_BLACK else "") + "Black Ink", callback_data="fm_ink:auto_black")
            kb.button(text=("✅ " if ink == SignatureInkMode.BLUE_INK else "") + "Blue Ink", callback_data="fm_ink:blue_ink")
            kb.button(text=("✅ " if ink == SignatureInkMode.CLEAN_ORIGINAL else "") + "Clean Orig", callback_data="fm_ink:clean_original")
            row_sizes.append(3)

            kb.button(text="🌗 Contrast+", callback_data="ped:cplus")
            kb.button(text="🌗 Contrast-", callback_data="ped:cminus")
            kb.button(text="☀️+", callback_data="ped:bplus")
            kb.button(text="🔄 90°", callback_data="act:rotate")
            row_sizes.append(4)
        else:
            fit = session.photo_fit_mode
            kb.button(text=("✅ " if fit == PhotoFitMode.AUTO_FACE else "") + "🎯 Face Auto", callback_data="pfit:auto_face")
            kb.button(text=("✅ " if fit == PhotoFitMode.FIT_WHOLE else "") + "🖼️ Full Photo", callback_data="pfit:fit_whole")
            kb.button(text=("✅ " if fit == PhotoFitMode.FILL_CENTER else "") + "✂️ Fill Center", callback_data="pfit:fill_center")
            row_sizes.append(3)

            bg = session.passport_bg
            kb.button(text=("✅ " if bg == PassportBgMode.ORIGINAL else "") + "BG Orig", callback_data="pp_bg:original")
            kb.button(text=("✅ " if bg == PassportBgMode.WHITE else "") + "White", callback_data="pp_bg:white")
            kb.button(text=("✅ " if bg == PassportBgMode.LIGHT_BLUE else "") + "Blue", callback_data="pp_bg:light_blue")
            kb.button(text=("✅ " if bg == PassportBgMode.SOFT_GRAY else "") + "Gray", callback_data="pp_bg:soft_gray")
            row_sizes.append(4)

            kb.button(text="🔍+", callback_data="ped:zin")
            kb.button(text="🔍-", callback_data="ped:zout")
            kb.button(text="⬆️", callback_data="ped:up")
            kb.button(text="⬇️", callback_data="ped:down")
            kb.button(text="⬅️", callback_data="ped:left")
            kb.button(text="➡️", callback_data="ped:right")
            row_sizes.append(6)

            kb.button(text="☀️+", callback_data="ped:bplus")
            kb.button(text="☀️-", callback_data="ped:bminus")
            kb.button(text="🔄 90°", callback_data="act:rotate")
            if slot_spec.allow_name_date_strip:
                strip_lbl = "🗓️ Clear Date" if session.photo_name_date else "🗓️ Name+Date"
                kb.button(text=strip_lbl, callback_data="ped:strip")
            kb.button(text="↺ Reset", callback_data="ped:reset")
            row_sizes.append(5 if slot_spec.allow_name_date_strip else 4)

            attire_lbl = {
                AttireStyle.NONE: "👔 Suit: Off",
                AttireStyle.BLACK_BLAZER: "👔 Suit: Black",
                AttireStyle.NAVY_BLAZER: "👔 Suit: Navy",
                AttireStyle.WHITE_SHIRT: "👔 White Shirt",
            }[session.attire_style]
            kb.button(text=f"✨ Studio: {'On' if session.studio_enhance else 'Off'}", callback_data="ped:studio")
            kb.button(text=f"⚖️ Align: {'On' if session.align_pose else 'Off'}", callback_data="ped:align")
            kb.button(text=attire_lbl, callback_data="ped:attire")
            row_sizes.append(3)

        kb.button(text="🖼️ A4 Print Sheet", callback_data="act:to_sheet")
        kb.button(text="🗑️ Wipe Session", callback_data="act:wipe")
        row_sizes.append(2)

        kb.adjust(*row_sizes)
        return kb.as_markup()

    if session.mode == JobMode.BATCH_SHEET:
        kb.button(text=f"🖨️ Print Batch PDF ({len(session.assets)} cards)", callback_data="act:print")
        kb.button(text="🔄 Rotate Last 90°", callback_data="act:rotate")
        kb.button(text=f"🎨 {_enhance_label(cur_enh)}", callback_data="act:enh_cycle")
        kb.button(text=f"✂️ Cut: {_cut_label(cur_cut)}", callback_data="act:cut_cycle")
        kb.button(text="🗑️ Clear Queue", callback_data="act:wipe")
        kb.adjust(1, 2, 2)
        return kb.as_markup()

    # DOCUMENT mode
    m = session.doc_margin
    kb.button(text="🖨️ Print A4 PDF", callback_data="act:print")
    kb.button(text="🔐 PIN-Locked PDF", callback_data="act:print_pin")

    kb.button(text=("✅ " if m == DocMarginPreset.STANDARD else "") + "Margin 10mm", callback_data="doc_m:standard")
    kb.button(text=("✅ " if m == DocMarginPreset.COMPACT else "") + "Margin 5mm", callback_data="doc_m:compact")
    kb.button(text=("✅ " if m == DocMarginPreset.BORDERLESS else "") + "Borderless", callback_data="doc_m:borderless")

    kb.button(text=("✅ " if cur_enh == EnhancementMode.SCAN_PRO else "") + "Scan Pro", callback_data="enh:scan_pro")
    kb.button(text=("✅ " if cur_enh == EnhancementMode.NATURAL else "") + "Natural", callback_data="enh:natural")
    kb.button(text=("✅ " if cur_enh == EnhancementMode.BW_PHOTOCOPY else "") + "B&W Saver", callback_data="enh:bw_photocopy")
    kb.button(text=("✅ " if cur_enh == EnhancementMode.RAW else "") + "Raw", callback_data="enh:raw")

    kb.button(text="🔄 Rotate 90°", callback_data="act:rotate")
    crop_lbl = "Crop: Auto" if cur_crop == CropMode.AUTO_PERSPECTIVE else "Crop: Full Fit"
    kb.button(text=f"📐 {crop_lbl}", callback_data="act:toggle_crop")
    kb.button(text="🗑️ Wipe Session", callback_data="act:wipe")

    kb.adjust(2, 3, 4, 3)
    return kb.as_markup()


def eaadhaar_choice_keyboard() -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.button(text="🪪 Extract Front + Back Card (CR80 Size)", callback_data="pdf_opt:eaadhaar")
    kb.button(text="📄 Keep Full A4 Page(s)", callback_data="pdf_opt:full")
    kb.adjust(1, 1)
    return kb.as_markup()


def output_followup_keyboard() -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.button(text="🔒 Wipe Session & Temp Files Now", callback_data="act:wipe")
    kb.adjust(1)
    return kb.as_markup()


def settings_keyboard(prefs: UserPreferences) -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.button(text=f"🎯 Output DPI: {prefs.default_dpi}", callback_data="cfg:dpi")
    kb.button(text=f"✂️ Cut Guides: {_cut_label(prefs.cut_guides)}", callback_data="cfg:cut")
    kb.button(text=f"🟦 Rounded Corners: {'On' if prefs.rounded_corners else 'Off'}", callback_data="cfg:corners")
    kb.button(text=f"🖼️ Also Send 300 DPI PNG: {'On' if prefs.also_send_png else 'Off'}", callback_data="cfg:png")
    del_lbl = "Off" if prefs.auto_delete_output_sec == 0 else f"{prefs.auto_delete_output_sec // 60} min"
    kb.button(text=f"⏳ Auto-Delete Bot Output: {del_lbl}", callback_data="cfg:autodel")
    kb.button(
        text=f"📐 Duplex Nudge X: {prefs.duplex_offset_x_mm:+.1f}mm  Y: {prefs.duplex_offset_y_mm:+.1f}mm",
        callback_data="cfg:dx_reset",
    )
    kb.button(text="X -0.5mm", callback_data="cfg:dx_minus")
    kb.button(text="X +0.5mm", callback_data="cfg:dx_plus")
    kb.button(text="Y -0.5mm", callback_data="cfg:dy_minus")
    kb.button(text="Y +0.5mm", callback_data="cfg:dy_plus")
    kb.button(text="⬅️ Done", callback_data="cfg:close")
    kb.adjust(1, 1, 1, 1, 1, 1, 4, 1)
    return kb.as_markup()
