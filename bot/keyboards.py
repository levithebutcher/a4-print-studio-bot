from __future__ import annotations

from aiogram.enums import ButtonStyle
from aiogram.types import CopyTextButton, InlineKeyboardButton, InlineKeyboardMarkup
from aiogram.utils.keyboard import InlineKeyboardBuilder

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


def _btn(
    text: str,
    callback_data: str,
    style: ButtonStyle | None = None,
) -> InlineKeyboardButton:
    if style is not None:
        return InlineKeyboardButton(text=text, callback_data=callback_data, style=style)
    return InlineKeyboardButton(text=text, callback_data=callback_data)


def start_menu_keyboard() -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.add(_btn("🪪  ID Card Studio (Aadhaar / PAN / DL)", "mode:id_card", ButtonStyle.PRIMARY))
    kb.add(_btn("🖼️  Photo Print Sheet (A4 Copies)", "mode:passport_photo", ButtonStyle.PRIMARY))
    kb.add(_btn("📝  Exam / Job Form (Photo & Sign)", "mode:form_upload", ButtonStyle.SUCCESS))
    kb.add(_btn("📄  Document & Certificate Scan", "mode:document"))
    kb.add(_btn("📦  Cyber Cafe Batch (8 Cards / A4)", "mode:batch_sheet"))
    kb.add(_btn("⚙️  Settings", "cfg:open"))
    kb.add(_btn("🔒  Privacy", "cfg:privacy"))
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
        selected = p.id == selected_id
        prefix = "✓ " if selected else ""
        kb.add(_btn(f"{prefix}{p.short_name}", f"fm_pre:{p.id}", ButtonStyle.PRIMARY if selected else None))

    rows = [2] * (len(presets) // 2)
    if len(presets) % 2:
        rows.append(1)

    kb.add(_btn("✏️ Custom (W×H & KB)", "fm_cust:ask", ButtonStyle.PRIMARY))
    kb.add(_btn("🔍 Search Exam", "fm_srch:ask"))
    rows.append(2)

    kb.add(_btn("⬅️ Back to Editor", "fm_pick:close"))
    rows.append(1)

    kb.adjust(*rows)
    return kb.as_markup()


def custom_spec_prompt_keyboard() -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.row(
        InlineKeyboardButton(
            text="📋 Copy Example: 200x230 20-50kb",
            copy_text=CopyTextButton(text="200x230 20-50kb"),
        )
    )
    return kb.as_markup()


def name_date_prompt_keyboard() -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.row(
        InlineKeyboardButton(
            text="📋 Copy Template: NAME | 05-12-2026",
            copy_text=CopyTextButton(text="RAHUL SHARMA | 05-12-2026"),
        )
    )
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
        sel = not has_custom and current_size == key
        kb.add(_btn(("✓ " if sel else "") + label, f"pp_sz:{key}", ButtonStyle.PRIMARY if sel else None))
    kb.add(
        _btn(
            ("✓ " if has_custom else "") + "✏️ Custom Size (mm/cm/in)",
            "pp_cust:ask",
            ButtonStyle.PRIMARY if has_custom else None,
        )
    )
    kb.add(_btn("⬅️ Back", "pp_more:back"))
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
        kb.add(_btn("🖨️ Print A4 PDF", "act:print", ButtonStyle.SUCCESS))
        if len(session.assets) == 1:
            kb.add(_btn("➕ Add Back Side", "act:add_back", ButtonStyle.PRIMARY))
        else:
            kb.add(_btn("🔀 Swap Front/Back", "act:swap", ButtonStyle.PRIMARY))

        lay = session.id_layout
        for enum_val, label, cb in (
            (IdLayout.SIDE_BY_SIDE, "Side-by-Side", "idlay:side_by_side"),
            (IdLayout.STACKED_FOLD, "Book-Fold", "idlay:stacked_fold"),
            (IdLayout.DUPLEX_LONG_EDGE, "Duplex Long", "idlay:duplex_long"),
            (IdLayout.DUPLEX_SHORT_EDGE, "Duplex Short", "idlay:duplex_short"),
            (IdLayout.SINGLE_CARD, "1× Single", "idlay:single_card"),
            (IdLayout.MULTI_COPY_4, "4× Sheet", "idlay:multi_4"),
            (IdLayout.MULTI_COPY_8, "8× Sheet", "idlay:multi_8"),
            (IdLayout.MULTI_COPY_10, "10× Compact", "idlay:multi_10"),
        ):
            sel = lay == enum_val
            kb.add(_btn(("✓ " if sel else "") + label, cb, ButtonStyle.PRIMARY if sel else None))

        kb.add(_btn("🔄 Rotate 90°", "act:rotate"))
        crop_lbl = "Crop: Auto" if cur_crop == CropMode.AUTO_PERSPECTIVE else "Crop: Full Fit"
        kb.add(_btn(f"📐 {crop_lbl}", "act:toggle_crop"))
        kb.add(_btn(f"🎨 {_enhance_label(cur_enh)}", "act:enh_cycle"))

        kb.add(_btn(f"✂️ {_cut_label(cur_cut)}", "act:cut_cycle"))
        kb.add(_btn("🔐 PIN PDF", "act:print_pin"))
        kb.add(_btn("🗑️ Wipe", "act:wipe", ButtonStyle.DANGER))

        kb.adjust(2, 4, 4, 3, 3)
        return kb.as_markup()

    if session.mode == JobMode.PASSPORT_PHOTO:
        kb.add(_btn("🖨️ Print A4 PDF", "act:print", ButtonStyle.SUCCESS))
        kb.add(_btn("🔐 PIN PDF", "act:print_pin"))
        kb.add(_btn("📝 Exam Upload", "act:to_form", ButtonStyle.PRIMARY))

        fit = session.photo_fit_mode
        for enum_val, label, cb in (
            (PhotoFitMode.AUTO_FACE, "Face Auto", "pfit:auto_face"),
            (PhotoFitMode.FIT_WHOLE, "Full Photo", "pfit:fit_whole"),
            (PhotoFitMode.FILL_CENTER, "Fill Center", "pfit:fill_center"),
        ):
            sel = fit == enum_val
            kb.add(_btn(("✓ " if sel else "") + label, cb, ButtonStyle.PRIMARY if sel else None))

        sz = "" if session.custom_print_size_mm else session.passport_size_key
        for key, label in (("35x45", "35×45"), ("51x51", "51×51"), ("25x35", "25×35"), ("4x6", "4×6\"")):
            sel = sz == key
            kb.add(_btn(("✓ " if sel else "") + label, f"pp_sz:{key}", ButtonStyle.PRIMARY if sel else None))
        kb.add(_btn(("✓ " if session.custom_print_size_mm else "") + "📏 More", "pp_more:open"))

        spec = resolve_passport_size(session)
        cols, rows_cap, _ = max_passport_capacity_auto(spec)
        max_fit = cols * rows_cap
        cnt = session.passport_count
        if max_fit <= 4:
            counts = sorted(set(c for c in (1, 2, 4) if c <= max_fit))
            for n in counts:
                sel = cnt == n
                lbl = f"{n}× (Max)" if n == max_fit else f"{n}×"
                kb.add(_btn(("✓ " if sel else "") + lbl, f"pp_cnt:{n}", ButtonStyle.PRIMARY if sel else None))
            cnt_row_len = len(counts)
        else:
            counts = [c for c in (4, 5, 6, 8, 12) if c < max_fit]
            for n in counts:
                sel = cnt == n
                kb.add(_btn(("✓ " if sel else "") + f"{n}×", f"pp_cnt:{n}", ButtonStyle.PRIMARY if sel else None))
            sel_max = cnt == max_fit
            kb.add(_btn(("✓ " if sel_max else "") + f"Max({max_fit})", f"pp_cnt:{max_fit}", ButtonStyle.PRIMARY if sel_max else None))
            cnt_row_len = len(counts) + 1

        bg = session.passport_bg
        for enum_val, label, cb in (
            (PassportBgMode.ORIGINAL, "BG Orig", "pp_bg:original"),
            (PassportBgMode.WHITE, "White", "pp_bg:white"),
            (PassportBgMode.LIGHT_BLUE, "Blue", "pp_bg:light_blue"),
            (PassportBgMode.SOFT_GRAY, "Gray", "pp_bg:soft_gray"),
        ):
            sel = bg == enum_val
            kb.add(_btn(("✓ " if sel else "") + label, cb, ButtonStyle.PRIMARY if sel else None))

        for label, cb in (("🔍+", "ped:zin"), ("🔍-", "ped:zout"), ("⬆️", "ped:up"), ("⬇️", "ped:down"), ("⬅️", "ped:left"), ("➡️", "ped:right")):
            kb.add(_btn(label, cb))

        kb.add(_btn("☀️+", "ped:bplus"))
        kb.add(_btn("☀️-", "ped:bminus"))
        kb.add(_btn("🔄 90°", "act:rotate"))
        strip_lbl = "🗓️ Clear" if session.photo_name_date else "🗓️ Name+Date"
        kb.add(_btn(strip_lbl, "ped:strip", ButtonStyle.PRIMARY if session.photo_name_date else None))
        kb.add(_btn("↺ Reset", "ped:reset"))

        attire_lbl = {
            AttireStyle.NONE: "👔 Suit: Off",
            AttireStyle.BLACK_BLAZER: "👔 Suit: Black",
            AttireStyle.NAVY_BLAZER: "👔 Suit: Navy",
            AttireStyle.WHITE_SHIRT: "👔 White Shirt",
        }[session.attire_style]
        kb.add(_btn(f"✨ Studio: {'On' if session.studio_enhance else 'Off'}", "ped:studio"))
        kb.add(_btn(f"⚖️ Align: {'On' if session.align_pose else 'Off'}", "ped:align"))
        kb.add(_btn(attire_lbl, "ped:attire", ButtonStyle.PRIMARY if session.attire_style != AttireStyle.NONE else None))

        kb.add(_btn(f"✂️ {_cut_label(cur_cut)}", "act:cut_cycle"))
        kb.add(_btn("🗑️ Wipe", "act:wipe", ButtonStyle.DANGER))

        kb.adjust(3, 3, 5, cnt_row_len, 4, 6, 5, 3, 2)
        return kb.as_markup()

    if session.mode == JobMode.FORM_UPLOAD:
        preset_name, slot_spec, _ = resolve_form_slot(session)
        reg = get_preset_registry()
        preset = reg.get(session.form_preset_id)

        kb.add(
            _btn(
                f"📤 Download {slot_spec.format} ({slot_spec.width_px}×{slot_spec.height_px})",
                "fm_exp:send",
                ButtonStyle.SUCCESS,
            )
        )
        short_lbl = "Custom Spec" if session.custom_slot_spec_json else (preset.short_name if preset else preset_name)
        kb.add(_btn(f"🏛️ Portal: {short_lbl} ▾", "fm_pick:open", ButtonStyle.PRIMARY))
        row_sizes = [1, 1]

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
                sel = sk == session.form_slot_key
                kb.add(_btn(("✓ " if sel else "") + lbl, f"fm_slot:{sk}", ButtonStyle.PRIMARY if sel else None))
            row_sizes.append(len(slot_keys))
        else:
            kb.add(_btn("✏️ Edit Custom Spec", "fm_cust:ask", ButtonStyle.PRIMARY))
            row_sizes.append(1)

        is_sig = session.form_slot_key in {"signature", "thumb", "declaration"}
        if is_sig:
            ink = session.signature_ink_mode
            for enum_val, label, cb in (
                (SignatureInkMode.AUTO_BLACK, "Black Ink", "fm_ink:auto_black"),
                (SignatureInkMode.BLUE_INK, "Blue Ink", "fm_ink:blue_ink"),
                (SignatureInkMode.CLEAN_ORIGINAL, "Clean Orig", "fm_ink:clean_original"),
            ):
                sel = ink == enum_val
                kb.add(_btn(("✓ " if sel else "") + label, cb, ButtonStyle.PRIMARY if sel else None))
            row_sizes.append(3)

            for label, cb in (("🌗 Contrast+", "ped:cplus"), ("🌗 Contrast-", "ped:cminus"), ("☀️+", "ped:bplus"), ("🔄 90°", "act:rotate")):
                kb.add(_btn(label, cb))
            row_sizes.append(4)
        else:
            fit = session.photo_fit_mode
            for enum_val, label, cb in (
                (PhotoFitMode.AUTO_FACE, "Face Auto", "pfit:auto_face"),
                (PhotoFitMode.FIT_WHOLE, "Full Photo", "pfit:fit_whole"),
                (PhotoFitMode.FILL_CENTER, "Fill Center", "pfit:fill_center"),
            ):
                sel = fit == enum_val
                kb.add(_btn(("✓ " if sel else "") + label, cb, ButtonStyle.PRIMARY if sel else None))
            row_sizes.append(3)

            bg = session.passport_bg
            for enum_val, label, cb in (
                (PassportBgMode.ORIGINAL, "BG Orig", "pp_bg:original"),
                (PassportBgMode.WHITE, "White", "pp_bg:white"),
                (PassportBgMode.LIGHT_BLUE, "Blue", "pp_bg:light_blue"),
                (PassportBgMode.SOFT_GRAY, "Gray", "pp_bg:soft_gray"),
            ):
                sel = bg == enum_val
                kb.add(_btn(("✓ " if sel else "") + label, cb, ButtonStyle.PRIMARY if sel else None))
            row_sizes.append(4)

            for label, cb in (("🔍+", "ped:zin"), ("🔍-", "ped:zout"), ("⬆️", "ped:up"), ("⬇️", "ped:down"), ("⬅️", "ped:left"), ("➡️", "ped:right")):
                kb.add(_btn(label, cb))
            row_sizes.append(6)

            kb.add(_btn("☀️+", "ped:bplus"))
            kb.add(_btn("☀️-", "ped:bminus"))
            kb.add(_btn("🔄 90°", "act:rotate"))
            if slot_spec.allow_name_date_strip:
                strip_lbl = "🗓️ Clear" if session.photo_name_date else "🗓️ Name+Date"
                kb.add(_btn(strip_lbl, "ped:strip", ButtonStyle.PRIMARY if session.photo_name_date else None))
            kb.add(_btn("↺ Reset", "ped:reset"))
            row_sizes.append(5 if slot_spec.allow_name_date_strip else 4)

            attire_lbl = {
                AttireStyle.NONE: "👔 Suit: Off",
                AttireStyle.BLACK_BLAZER: "👔 Suit: Black",
                AttireStyle.NAVY_BLAZER: "👔 Suit: Navy",
                AttireStyle.WHITE_SHIRT: "👔 White Shirt",
            }[session.attire_style]
            kb.add(_btn(f"✨ Studio: {'On' if session.studio_enhance else 'Off'}", "ped:studio"))
            kb.add(_btn(f"⚖️ Align: {'On' if session.align_pose else 'Off'}", "ped:align"))
            kb.add(_btn(attire_lbl, "ped:attire", ButtonStyle.PRIMARY if session.attire_style != AttireStyle.NONE else None))
            row_sizes.append(3)

        kb.add(_btn("🖼️ A4 Print Sheet", "act:to_sheet", ButtonStyle.PRIMARY))
        kb.add(_btn("🗑️ Wipe", "act:wipe", ButtonStyle.DANGER))
        row_sizes.append(2)

        kb.adjust(*row_sizes)
        return kb.as_markup()

    if session.mode == JobMode.BATCH_SHEET:
        kb.add(_btn(f"🖨️ Print Batch PDF ({len(session.assets)} cards)", "act:print", ButtonStyle.SUCCESS))
        kb.add(_btn("🔄 Rotate Last 90°", "act:rotate"))
        kb.add(_btn(f"🎨 {_enhance_label(cur_enh)}", "act:enh_cycle"))
        kb.add(_btn(f"✂️ {_cut_label(cur_cut)}", "act:cut_cycle"))
        kb.add(_btn("🗑️ Clear Queue", "act:wipe", ButtonStyle.DANGER))
        kb.adjust(1, 2, 2)
        return kb.as_markup()

    # DOCUMENT mode
    m = session.doc_margin
    kb.add(_btn("🖨️ Print A4 PDF", "act:print", ButtonStyle.SUCCESS))
    kb.add(_btn("🔐 PIN PDF", "act:print_pin"))

    for enum_val, label, cb in (
        (DocMarginPreset.STANDARD, "Margin 10mm", "doc_m:standard"),
        (DocMarginPreset.COMPACT, "Margin 5mm", "doc_m:compact"),
        (DocMarginPreset.BORDERLESS, "Borderless", "doc_m:borderless"),
    ):
        sel = m == enum_val
        kb.add(_btn(("✓ " if sel else "") + label, cb, ButtonStyle.PRIMARY if sel else None))

    for enum_val, label, cb in (
        (EnhancementMode.SCAN_PRO, "Scan Pro", "enh:scan_pro"),
        (EnhancementMode.NATURAL, "Natural", "enh:natural"),
        (EnhancementMode.BW_PHOTOCOPY, "B&W Saver", "enh:bw_photocopy"),
        (EnhancementMode.RAW, "Raw", "enh:raw"),
    ):
        sel = cur_enh == enum_val
        kb.add(_btn(("✓ " if sel else "") + label, cb, ButtonStyle.PRIMARY if sel else None))

    kb.add(_btn("🔄 Rotate 90°", "act:rotate"))
    crop_lbl = "Crop: Auto" if cur_crop == CropMode.AUTO_PERSPECTIVE else "Crop: Full Fit"
    kb.add(_btn(f"📐 {crop_lbl}", "act:toggle_crop"))
    kb.add(_btn("🗑️ Wipe", "act:wipe", ButtonStyle.DANGER))

    kb.adjust(2, 3, 4, 3)
    return kb.as_markup()


def eaadhaar_choice_keyboard() -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.add(_btn("🪪 Extract Front + Back Card (CR80)", "pdf_opt:eaadhaar", ButtonStyle.SUCCESS))
    kb.add(_btn("📄 Keep Full A4 Page(s)", "pdf_opt:full"))
    kb.adjust(1, 1)
    return kb.as_markup()


def output_followup_keyboard() -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.add(_btn("🗑️ Delete Output & Wipe Session", "act:wipe_all", ButtonStyle.DANGER))
    kb.add(_btn("🔒 Keep Chat / Wipe Temp Files", "act:wipe"))
    kb.adjust(1, 1)
    return kb.as_markup()


def settings_keyboard(prefs: UserPreferences) -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.add(_btn(f"🎯 Output DPI: {prefs.default_dpi}", "cfg:dpi", ButtonStyle.PRIMARY))
    kb.add(_btn(f"✂️ Cut Guides: {_cut_label(prefs.cut_guides)}", "cfg:cut"))
    kb.add(_btn(f"🟦 Rounded Corners: {'On' if prefs.rounded_corners else 'Off'}", "cfg:corners"))
    kb.add(_btn(f"🖼️ Also Send 300 DPI PNG: {'On' if prefs.also_send_png else 'Off'}", "cfg:png"))
    del_lbl = "Off" if prefs.auto_delete_output_sec == 0 else f"{prefs.auto_delete_output_sec // 60} min"
    kb.add(_btn(f"⏳ Auto-Delete Bot Output: {del_lbl}", "cfg:autodel"))
    kb.add(_btn(f"📐 Duplex Nudge X: {prefs.duplex_offset_x_mm:+.1f}mm  Y: {prefs.duplex_offset_y_mm:+.1f}mm", "cfg:dx_reset"))
    kb.add(_btn("X -0.5mm", "cfg:dx_minus"))
    kb.add(_btn("X +0.5mm", "cfg:dx_plus"))
    kb.add(_btn("Y -0.5mm", "cfg:dy_minus"))
    kb.add(_btn("Y +0.5mm", "cfg:dy_plus"))
    kb.add(_btn("✓ Done", "cfg:close", ButtonStyle.SUCCESS))
    kb.adjust(1, 1, 1, 1, 1, 1, 4, 1)
    return kb.as_markup()
