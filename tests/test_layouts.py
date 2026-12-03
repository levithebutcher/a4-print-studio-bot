from __future__ import annotations

from pathlib import Path

import pymupdf
import numpy as np
import pytest

from bot.config import A4_HEIGHT_MM, A4_WIDTH_MM, CR80_CARD, PASSPORT_35X45, PHOTO_4X6, pt_to_mm
from bot.models import CutGuideStyle, DocMarginPreset, IdLayout, JobMode
from bot.pdf.engine import generate_a4_pdf
from bot.pdf.layouts import (
    PlacedItem,
    compute_batch_sheet_layout,
    compute_document_fit_layout,
    compute_id_card_layout,
    compute_passport_grid_layout,
)


def _assert_inside_a4(items: list[PlacedItem]) -> None:
    for item in items:
        assert item.x_mm >= 0.0
        assert item.y_top_mm >= 0.0
        assert item.x_mm + item.width_mm <= A4_WIDTH_MM + 1e-6
        assert item.y_top_mm + item.height_mm <= A4_HEIGHT_MM + 1e-6


def _assert_no_overlap(items: list[PlacedItem]) -> None:
    by_page: dict[int, list[PlacedItem]] = {}
    for it in items:
        by_page.setdefault(it.page_index, []).append(it)
    for page_items in by_page.values():
        for i in range(len(page_items)):
            a = page_items[i]
            for j in range(i + 1, len(page_items)):
                b = page_items[j]
                sep_x = (a.x_mm + a.width_mm <= b.x_mm + 1e-6) or (b.x_mm + b.width_mm <= a.x_mm + 1e-6)
                sep_y = (a.y_top_mm + a.height_mm <= b.y_top_mm + 1e-6) or (b.y_top_mm + b.height_mm <= a.y_top_mm + 1e-6)
                assert sep_x or sep_y


def test_id_card_layouts_exact_cr80_and_bounds() -> None:
    for layout in (
        IdLayout.SINGLE_CARD,
        IdLayout.SIDE_BY_SIDE,
        IdLayout.STACKED_FOLD,
        IdLayout.MULTI_COPY_4,
        IdLayout.MULTI_COPY_8,
        IdLayout.MULTI_COPY_10,
    ):
        items = compute_id_card_layout(asset_count=2, layout=layout)
        _assert_inside_a4(items)
        _assert_no_overlap(items)
        for it in items:
            assert it.width_mm == pytest.approx(CR80_CARD.width_mm)
            assert it.height_mm == pytest.approx(CR80_CARD.height_mm)


def test_duplex_long_and_short_edge_mirroring() -> None:
    long_items = compute_id_card_layout(2, IdLayout.DUPLEX_LONG_EDGE, duplex_offset_x_mm=1.5, duplex_offset_y_mm=-0.5)
    assert len(long_items) == 2
    assert long_items[0].page_index == 0 and long_items[1].page_index == 1
    assert long_items[1].x_mm == pytest.approx(A4_WIDTH_MM - long_items[0].x_mm - CR80_CARD.width_mm + 1.5)
    assert long_items[1].y_top_mm == pytest.approx(long_items[0].y_top_mm - 0.5)

    short_items = compute_id_card_layout(2, IdLayout.DUPLEX_SHORT_EDGE)
    assert len(short_items) == 2
    assert short_items[1].rotate_deg == 180
    assert short_items[1].y_top_mm == pytest.approx(A4_HEIGHT_MM - short_items[0].y_top_mm - CR80_CARD.height_mm)


def test_batch_sheet_pagination_and_passport_grid() -> None:
    batch = compute_batch_sheet_layout(10)
    assert len(batch) == 10
    assert sum(1 for x in batch if x.page_index == 0) == 8
    assert sum(1 for x in batch if x.page_index == 1) == 2
    _assert_inside_a4(batch)
    _assert_no_overlap(batch)

    pp = compute_passport_grid_layout(PASSPORT_35X45, count=25)
    assert len(pp) == 25
    assert all(p.page_index == 0 for p in pp)
    _assert_inside_a4(pp)
    _assert_no_overlap(pp)

    # 4 copies of 35x45 should be horizontally centered on A4 (symmetric left/right margins)
    pp4 = compute_passport_grid_layout(PASSPORT_35X45, count=4)
    assert len(pp4) == 4
    left_margin = pp4[0].x_mm
    right_margin = A4_WIDTH_MM - (pp4[-1].x_mm + pp4[-1].width_mm)
    assert left_margin == pytest.approx(right_margin, abs=0.05)

    # 2 copies of 4x6 in should fit on ONE A4 page via automatic 90-degree sheet rotation
    p4x6 = compute_passport_grid_layout(PHOTO_4X6, count=2)
    assert len(p4x6) == 2
    assert all(p.page_index == 0 for p in p4x6)
    _assert_inside_a4(p4x6)
    _assert_no_overlap(p4x6)


def test_document_fit_preserves_aspect_ratio() -> None:
    items = compute_document_fit_layout([(2000, 1000), (1000, 2000)], DocMarginPreset.STANDARD)
    assert len(items) == 2
    _assert_inside_a4(items)
    assert items[0].width_mm / items[0].height_mm == pytest.approx(2.0, rel=1e-3)
    assert items[1].width_mm / items[1].height_mm == pytest.approx(0.5, rel=1e-3)


def test_generated_pdf_exact_a4_dimensions_and_pin_lock(tmp_path: Path) -> None:
    front = np.full((640, 1012, 3), (220, 230, 245), dtype=np.uint8)
    back = np.full((640, 1012, 3), (240, 225, 220), dtype=np.uint8)
    placed = compute_id_card_layout(2, IdLayout.SIDE_BY_SIDE)

    out_pdf = tmp_path / "out.pdf"
    generate_a4_pdf(
        assets_bgr=[front, back],
        placed_items=placed,
        output_pdf_path=out_pdf,
        dpi=300,
        cut_guides=CutGuideStyle.CROP_MARKS,
        rounded_corners=True,
        job_mode=JobMode.ID_CARD,
    )
    assert out_pdf.exists()

    with pymupdf.open(out_pdf) as doc:
        assert len(doc) == 1
        assert pt_to_mm(doc[0].rect.width) == pytest.approx(A4_WIDTH_MM, abs=0.1)
        assert pt_to_mm(doc[0].rect.height) == pytest.approx(A4_HEIGHT_MM, abs=0.1)
        assert doc.metadata.get("author") == "A4 Print Bot"

    locked_pdf = tmp_path / "locked.pdf"
    generate_a4_pdf(
        assets_bgr=[front, back],
        placed_items=placed,
        output_pdf_path=locked_pdf,
        pdf_password="4321",
    )
    with pymupdf.open(locked_pdf) as doc:
        assert bool(doc.needs_pass) is True
        assert doc.authenticate("0000") == 0
        assert doc.authenticate("4321") > 0
