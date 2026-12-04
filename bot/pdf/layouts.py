from __future__ import annotations

import math
from dataclasses import dataclass

from bot.config import A4_HEIGHT_MM, A4_WIDTH_MM, CR80_CARD, PhysicalSize
from bot.models import DocMarginPreset, IdLayout


@dataclass(frozen=True)
class PlacedItem:
    """One placed image slot in top-down A4 millimeter coordinates."""

    page_index: int          # 0-based page number
    asset_index: int         # Index into the session's asset list
    x_mm: float              # Distance from left edge of A4
    y_top_mm: float          # Distance from top edge of A4
    width_mm: float
    height_mm: float
    corner_radius_mm: float = 0.0
    rotate_deg: int = 0      # 0 or 180 (e.g., for short-edge duplex)
    label: str = ""
    fold_line_x_mm: float | None = None
    fold_line_y_mm: float | None = None


def compute_id_card_layout(
    asset_count: int,
    layout: IdLayout,
    card_spec: PhysicalSize = CR80_CARD,
    duplex_offset_x_mm: float = 0.0,
    duplex_offset_y_mm: float = 0.0,
) -> list[PlacedItem]:
    """Compute exact-millimeter A4 placement for ID card(s)."""
    cw = card_spec.width_mm
    ch = card_spec.height_mm
    r = card_spec.corner_radius_mm
    items: list[PlacedItem] = []

    if asset_count <= 0:
        return items

    if layout == IdLayout.SINGLE_CARD:
        x = (A4_WIDTH_MM - cw) / 2.0
        items.append(PlacedItem(0, 0, x, 20.0, cw, ch, r))
        return items

    if layout == IdLayout.SIDE_BY_SIDE:
        if asset_count == 1:
            x = (A4_WIDTH_MM - cw) / 2.0
            items.append(PlacedItem(0, 0, x, 20.0, cw, ch, r))
        else:
            gap = 10.0
            total_w = cw * 2.0 + gap
            x0 = (A4_WIDTH_MM - total_w) / 2.0
            y0 = 20.0
            items.append(PlacedItem(0, 0, x0, y0, cw, ch, r, label="Front"))
            items.append(PlacedItem(0, 1, x0 + cw + gap, y0, cw, ch, r, label="Back"))
        return items

    if layout == IdLayout.STACKED_FOLD:
        if asset_count == 1:
            x = (A4_WIDTH_MM - cw) / 2.0
            items.append(PlacedItem(0, 0, x, 20.0, cw, ch, r))
        else:
            # Side-by-side book-fold across exact vertical centerline x=105mm (both upright when folded!)
            fold_gap = 4.0
            total_w = cw * 2.0 + fold_gap
            x0 = (A4_WIDTH_MM - total_w) / 2.0
            y0 = 20.0
            fold_x = A4_WIDTH_MM / 2.0
            items.append(PlacedItem(0, 0, x0, y0, cw, ch, r, label="Front", fold_line_x_mm=fold_x))
            items.append(PlacedItem(0, 1, x0 + cw + fold_gap, y0, cw, ch, r, label="Back", fold_line_x_mm=fold_x))
        return items

    if layout == IdLayout.DUPLEX_LONG_EDGE:
        x_front = (A4_WIDTH_MM - cw) / 2.0
        y_front = 24.0
        items.append(PlacedItem(0, 0, x_front, y_front, cw, ch, r))
        if asset_count >= 2:
            # Long-edge duplex mirrors X across page width
            x_back = A4_WIDTH_MM - x_front - cw + duplex_offset_x_mm
            y_back = y_front + duplex_offset_y_mm
            items.append(PlacedItem(1, 1, x_back, y_back, cw, ch, r))
        return items

    if layout == IdLayout.DUPLEX_SHORT_EDGE:
        x_front = (A4_WIDTH_MM - cw) / 2.0
        y_front = 24.0
        items.append(PlacedItem(0, 0, x_front, y_front, cw, ch, r))
        if asset_count >= 2:
            # Short-edge duplex flips Y across page height and rotates content 180 deg
            x_back = x_front + duplex_offset_x_mm
            y_back = A4_HEIGHT_MM - y_front - ch + duplex_offset_y_mm
            items.append(PlacedItem(1, 1, x_back, y_back, cw, ch, r, rotate_deg=180))
        return items

    if layout in {IdLayout.MULTI_COPY_4, IdLayout.MULTI_COPY_8, IdLayout.MULTI_COPY_10}:
        rows = 2 if layout == IdLayout.MULTI_COPY_4 else (4 if layout == IdLayout.MULTI_COPY_8 else 5)
        cols = 2
        x_gap = 10.0
        y_gap = 10.0 if rows <= 4 else 3.5
        total_w = cols * cw + (cols - 1) * x_gap
        total_h = rows * ch + (rows - 1) * y_gap
        x_start = (A4_WIDTH_MM - total_w) / 2.0
        y_start = 18.0 if rows == 2 else (A4_HEIGHT_MM - total_h) / 2.0

        for row in range(rows):
            for col in range(cols):
                x = x_start + col * (cw + x_gap)
                y = y_start + row * (ch + y_gap)
                # If Front & Back provided, col 0 = Front, col 1 = Back per row
                asset_idx = col % asset_count if asset_count >= 2 else 0
                items.append(PlacedItem(0, asset_idx, x, y, cw, ch, r))
        return items

    return items


def compute_batch_sheet_layout(
    asset_count: int,
    card_spec: PhysicalSize = CR80_CARD,
    cols: int = 2,
    rows: int = 4,
) -> list[PlacedItem]:
    """Pack up to N cards cleanly onto minimal A4 pages (default 8 cards per A4 page)."""
    cw = card_spec.width_mm
    ch = card_spec.height_mm
    r = card_spec.corner_radius_mm
    x_gap = 10.0
    y_gap = 10.0
    total_w = cols * cw + (cols - 1) * x_gap
    total_h = rows * ch + (rows - 1) * y_gap
    x_start = (A4_WIDTH_MM - total_w) / 2.0
    y_start = (A4_HEIGHT_MM - total_h) / 2.0

    per_page = cols * rows
    items: list[PlacedItem] = []
    for idx in range(asset_count):
        page_idx = idx // per_page
        slot = idx % per_page
        row = slot // cols
        col = slot % cols
        x = x_start + col * (cw + x_gap)
        y = y_start + row * (ch + y_gap)
        items.append(PlacedItem(page_idx, idx, x, y, cw, ch, r))
    return items


def max_passport_capacity(photo_size: PhysicalSize, gap_mm: float = 3.5, margin_mm: float = 10.0) -> tuple[int, int]:
    """Return (max_cols, max_rows) that fit cleanly inside A4 safe margins."""
    usable_w = A4_WIDTH_MM - 2.0 * margin_mm
    usable_h = A4_HEIGHT_MM - 2.0 * margin_mm
    cols = max(1, math.floor((usable_w + gap_mm) / (photo_size.width_mm + gap_mm)))
    rows = max(1, math.floor((usable_h + gap_mm) / (photo_size.height_mm + gap_mm)))
    return cols, rows


def max_passport_capacity_auto(
    photo_size: PhysicalSize,
    gap_mm: float | None = None,
    margin_mm: float = 10.0,
) -> tuple[int, int, bool]:
    """Return (cols, rows, rotated_90) picking whichever orientation packs more copies per A4."""
    g = gap_mm if gap_mm is not None else (5.0 if max(photo_size.width_mm, photo_size.height_mm) >= 95.0 else 3.5)
    c_up, r_up = max_passport_capacity(photo_size, gap_mm=g, margin_mm=margin_mm)
    rot_size = PhysicalSize(
        name=photo_size.name,
        width_mm=photo_size.height_mm,
        height_mm=photo_size.width_mm,
    )
    c_rot, r_rot = max_passport_capacity(rot_size, gap_mm=g, margin_mm=margin_mm)
    if (c_rot * r_rot) > (c_up * r_up):
        return c_rot, r_rot, True
    return c_up, r_up, False


def _choose_balanced_grid_cols(count: int, max_cols: int, max_rows: int) -> int:
    """Pick a symmetric column count (e.g., 8 -> 4x2, 6 -> 3x2, 12 -> 4x3) when possible."""
    if count <= max_cols:
        return count
    # Prefer widest balanced divisor >= 3 that fits within max_rows
    for c in range(max_cols, 1, -1):
        if count % c == 0 and (count // c) <= max_rows:
            return c
    return max_cols


def compute_passport_grid_layout(
    photo_size: PhysicalSize,
    count: int,
    gap_mm: float | None = None,
) -> list[PlacedItem]:
    """Lay out `count` exact-mm photos in a balanced, centered grid on A4."""
    g = gap_mm if gap_mm is not None else (5.0 if max(photo_size.width_mm, photo_size.height_mm) >= 95.0 else 3.5)
    count = max(1, count)
    c_up, r_up = max_passport_capacity(photo_size, gap_mm=g, margin_mm=10.0)
    cols, rows, rotated = max_passport_capacity_auto(photo_size, gap_mm=g, margin_mm=10.0)
    # Only rotate large photos (like 4x6) when user prints multiple copies and rotation packs more
    if rotated and count <= (c_up * r_up):
        cols, rows, rotated = c_up, r_up, False

    pw = photo_size.height_mm if rotated else photo_size.width_mm
    ph = photo_size.width_mm if rotated else photo_size.height_mm
    rot_deg = 90 if rotated else 0
    per_page = cols * rows

    items: list[PlacedItem] = []
    for idx in range(count):
        page_idx = idx // per_page
        slot = idx % per_page
        items_on_page = min(per_page, count - page_idx * per_page)
        grid_cols = _choose_balanced_grid_cols(items_on_page, cols, rows)

        row = slot // grid_cols
        col = slot % grid_cols
        # Center incomplete final row gracefully if any, or use full grid width
        grid_w = grid_cols * pw + (grid_cols - 1) * g
        x_start = (A4_WIDTH_MM - grid_w) / 2.0
        y_start = 12.0

        x = x_start + col * (pw + g)
        y = y_start + row * (ph + g)
        items.append(PlacedItem(page_idx, 0, x, y, pw, ph, corner_radius_mm=0.0, rotate_deg=rot_deg))
    return items


def compute_document_fit_layout(
    image_dims: list[tuple[int, int]],
    margin_preset: DocMarginPreset = DocMarginPreset.STANDARD,
) -> list[PlacedItem]:
    """Fit full-page document scans onto A4 preserving exact aspect ratio."""
    margin_mm = {
        DocMarginPreset.BORDERLESS: 0.0,
        DocMarginPreset.COMPACT: 5.0,
        DocMarginPreset.STANDARD: 10.0,
    }[margin_preset]

    avail_w = A4_WIDTH_MM - 2.0 * margin_mm
    avail_h = A4_HEIGHT_MM - 2.0 * margin_mm

    items: list[PlacedItem] = []
    for page_idx, (w_px, h_px) in enumerate(image_dims):
        w_px = max(1, w_px)
        h_px = max(1, h_px)
        img_aspect = w_px / h_px
        avail_aspect = avail_w / avail_h

        if img_aspect >= avail_aspect:
            draw_w = avail_w
            draw_h = avail_w / img_aspect
        else:
            draw_h = avail_h
            draw_w = avail_h * img_aspect

        x = (A4_WIDTH_MM - draw_w) / 2.0
        y = (A4_HEIGHT_MM - draw_h) / 2.0
        items.append(PlacedItem(page_idx, page_idx, x, y, draw_w, draw_h, corner_radius_mm=0.0))
    return items
