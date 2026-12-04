from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from bot.config import A4_HEIGHT_MM, A4_WIDTH_MM, mm_to_pt, mm_to_px
from bot.models import CutGuideStyle, JobMode
from bot.pdf.layouts import PlacedItem


def _prepare_print_image_reader(
    bgr: np.ndarray,
    target_w_mm: float,
    target_h_mm: float,
    dpi: int,
    rotate_deg: int = 0,
    is_document: bool = False,
) -> ImageReader:
    """Prepare a clean, metadata-free PIL ImageReader sized cleanly for print."""
    img = bgr
    if rotate_deg % 360 == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)
    elif rotate_deg % 360 == 90:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif rotate_deg % 360 == 270:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

    h, w = img.shape[:2]
    target_w_px = mm_to_px(target_w_mm, dpi)
    target_h_px = mm_to_px(target_h_mm, dpi)

    if not is_document:
        # Cover-fit card/photo into exact physical aspect ratio without stretching
        target_aspect = target_w_mm / max(0.01, target_h_mm)
        cur_aspect = w / max(1, h)
        if abs(cur_aspect - target_aspect) > 0.015:
            if cur_aspect > target_aspect:
                new_w = max(1, round(h * target_aspect))
                x0 = (w - new_w) // 2
                img = img[:, x0 : x0 + new_w]
            else:
                new_h = max(1, round(w / target_aspect))
                y0 = (h - new_h) // 2
                img = img[y0 : y0 + new_h, :]
            h, w = img.shape[:2]

    # Never unnecessarily downsample high-res scans below target_dpi;
    # gently upscale low-res phone photos to target_dpi with Lanczos4 so PDF viewers render smoothly.
    if w < target_w_px or h < target_h_px:
        img = cv2.resize(img, (target_w_px, target_h_px), interpolation=cv2.INTER_LANCZOS4)
    elif w > target_w_px * 2.2 or h > target_h_px * 2.2:
        # Cap absurdly huge 48MP photos at ~2x target DPI to keep PDF fast & under Telegram limits
        cap_w = round(target_w_px * 1.8)
        cap_h = round(target_h_px * 1.8)
        img = cv2.resize(img, (cap_w, cap_h), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", compress_level=4)
    buf.seek(0)
    return ImageReader(buf)


def _draw_cut_guides(
    c: canvas.Canvas,
    x_pt: float,
    y_bot_pt: float,
    w_pt: float,
    h_pt: float,
    r_pt: float,
    style: CutGuideStyle,
) -> None:
    if style == CutGuideStyle.NONE:
        return

    c.saveState()
    c.setStrokeColor(colors.Color(0.55, 0.55, 0.55))
    c.setLineWidth(0.45)

    if style == CutGuideStyle.THIN_BORDER:
        c.setStrokeColor(colors.Color(0.38, 0.38, 0.38))
        c.setLineWidth(0.55)
        if r_pt > 0.5:
            c.roundRect(x_pt, y_bot_pt, w_pt, h_pt, r_pt, stroke=1, fill=0)
        else:
            c.rect(x_pt, y_bot_pt, w_pt, h_pt, stroke=1, fill=0)
    elif style == CutGuideStyle.DASHED_BOX:
        c.setDash(2.5, 2.5)
        if r_pt > 0.5:
            c.roundRect(x_pt, y_bot_pt, w_pt, h_pt, r_pt, stroke=1, fill=0)
        else:
            c.rect(x_pt, y_bot_pt, w_pt, h_pt, stroke=1, fill=0)
    elif style == CutGuideStyle.CROP_MARKS:
        offset = mm_to_pt(1.5)
        tick = mm_to_pt(4.0)
        # Bottom-left
        c.line(x_pt - offset - tick, y_bot_pt, x_pt - offset, y_bot_pt)
        c.line(x_pt, y_bot_pt - offset - tick, x_pt, y_bot_pt - offset)
        # Bottom-right
        c.line(x_pt + w_pt + offset, y_bot_pt, x_pt + w_pt + offset + tick, y_bot_pt)
        c.line(x_pt + w_pt, y_bot_pt - offset - tick, x_pt + w_pt, y_bot_pt - offset)
        # Top-left
        c.line(x_pt - offset - tick, y_bot_pt + h_pt, x_pt - offset, y_bot_pt + h_pt)
        c.line(x_pt, y_bot_pt + h_pt + offset, x_pt, y_bot_pt + h_pt + offset + tick)
        # Top-right
        c.line(x_pt + w_pt + offset, y_bot_pt + h_pt, x_pt + w_pt + offset + tick, y_bot_pt + h_pt)
        c.line(x_pt + w_pt, y_bot_pt + h_pt + offset, x_pt + w_pt, y_bot_pt + h_pt + offset + tick)

    c.restoreState()


def _draw_fold_lines(c: canvas.Canvas, page_items: list[PlacedItem]) -> None:
    drawn_x: set[float] = set()
    drawn_y: set[float] = set()
    c.saveState()
    c.setStrokeColor(colors.Color(0.35, 0.55, 0.85))
    c.setLineWidth(0.5)
    c.setDash(4.0, 3.0)

    for item in page_items:
        if item.fold_line_x_mm is not None and item.fold_line_x_mm not in drawn_x:
            fx = mm_to_pt(item.fold_line_x_mm)
            y1 = mm_to_pt(A4_HEIGHT_MM - item.y_top_mm + 4.0)
            y2 = mm_to_pt(A4_HEIGHT_MM - (item.y_top_mm + item.height_mm) - 4.0)
            c.line(fx, y2, fx, y1)
            drawn_x.add(item.fold_line_x_mm)
        if item.fold_line_y_mm is not None and item.fold_line_y_mm not in drawn_y:
            fy = mm_to_pt(A4_HEIGHT_MM - item.fold_line_y_mm)
            x1 = mm_to_pt(item.x_mm - 4.0)
            x2 = mm_to_pt(item.x_mm + item.width_mm + 4.0)
            c.line(x1, fy, x2, fy)
            drawn_y.add(item.fold_line_y_mm)

    c.restoreState()


def generate_a4_pdf(
    assets_bgr: list[np.ndarray],
    placed_items: list[PlacedItem],
    output_pdf_path: Path,
    dpi: int = 300,
    cut_guides: CutGuideStyle = CutGuideStyle.DASHED_BOX,
    rounded_corners: bool = True,
    job_mode: JobMode = JobMode.ID_CARD,
    pdf_password: str | None = None,
) -> Path:
    """Render an exact 1:1 millimeter-calibrated A4 PDF with zero personal metadata."""
    page_w_pt = mm_to_pt(A4_WIDTH_MM)
    page_h_pt = mm_to_pt(A4_HEIGHT_MM)

    c = canvas.Canvas(str(output_pdf_path), pagesize=(page_w_pt, page_h_pt))
    c.setTitle("A4 Print Ready")
    c.setAuthor("A4 Print Bot")
    c.setSubject("Print-ready calibrated A4 document")
    c.setCreator("A4 Print Bot")

    # Cache prepared ImageReaders per (asset_index, rounded_w, rounded_h, rotate_deg)
    reader_cache: dict[tuple[int, int, int, int], ImageReader] = {}

    pages: dict[int, list[PlacedItem]] = {}
    for item in placed_items:
        pages.setdefault(item.page_index, []).append(item)

    max_page = max(pages.keys()) if pages else 0
    is_doc = job_mode == JobMode.DOCUMENT

    for page_idx in range(max_page + 1):
        page_items = pages.get(page_idx, [])
        for item in page_items:
            if item.asset_index >= len(assets_bgr):
                continue
            cache_key = (
                item.asset_index,
                round(item.width_mm * 10),
                round(item.height_mm * 10),
                item.rotate_deg % 360,
            )
            reader = reader_cache.get(cache_key)
            if reader is None:
                reader = _prepare_print_image_reader(
                    assets_bgr[item.asset_index],
                    item.width_mm,
                    item.height_mm,
                    dpi=dpi,
                    rotate_deg=item.rotate_deg,
                    is_document=is_doc,
                )
                reader_cache[cache_key] = reader

            x_pt = mm_to_pt(item.x_mm)
            y_bot_pt = mm_to_pt(A4_HEIGHT_MM - item.y_top_mm - item.height_mm)
            w_pt = mm_to_pt(item.width_mm)
            h_pt = mm_to_pt(item.height_mm)
            r_pt = mm_to_pt(item.corner_radius_mm) if (rounded_corners and item.corner_radius_mm > 0) else 0.0

            c.saveState()
            if r_pt > 0.5:
                path = c.beginPath()
                path.roundRect(x_pt, y_bot_pt, w_pt, h_pt, r_pt)
                c.clipPath(path, stroke=0, fill=0)

            c.drawImage(
                reader,
                x_pt,
                y_bot_pt,
                width=w_pt,
                height=h_pt,
                preserveAspectRatio=False,
                mask="auto",
            )
            c.restoreState()

            if not is_doc:
                _draw_cut_guides(c, x_pt, y_bot_pt, w_pt, h_pt, r_pt, cut_guides)

        if not is_doc:
            _draw_fold_lines(c, page_items)

        c.showPage()

    c.save()

    # Optional user-requested output PDF encryption using PyMuPDF
    if pdf_password:
        encrypted_tmp = output_pdf_path.with_suffix(".enc.pdf")
        with pymupdf.open(output_pdf_path) as doc:
            doc.save(
                encrypted_tmp,
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=pdf_password,
                owner_pw=pdf_password,
            )
        encrypted_tmp.replace(output_pdf_path)

    return output_pdf_path


def render_pdf_preview_png(pdf_path: Path, out_png_path: Path, page_index: int = 0, dpi: int = 150) -> Path:
    """Render a crisp A4 page preview PNG (or 300 DPI print PNG) from the generated PDF."""
    with pymupdf.open(pdf_path) as doc:
        page = doc[min(page_index, len(doc) - 1)]
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        pix.save(str(out_png_path))
    return out_png_path
