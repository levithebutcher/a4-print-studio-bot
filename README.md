# A4 Print Studio Bot

A privacy-first Telegram bot that turns phone photos, albums, and PDFs of **ID cards (Aadhaar, PAN, Driving License, Voter ID, ATM/Debit)**, **passport/visa photos**, and **documents** into **exact real-world size, print-ready A4 PDFs**.

Designed for both everyday home printing and high-volume **cyber cafes / CSC operators**.

## Key Features

### 1. Exact Real-World Sizing on A4 (210 × 297 mm)
- **ISO/IEC 7810 ID-1 (CR80):** `85.60 × 53.98 mm` with vector `3.18 mm` rounded-corner clipping (Aadhaar, PAN, Driving License, Voter EPIC, ATM/Debit, Ayushman, ABHA).
- **Passport / Visa / Exam Photo Print Studio (`/photo` or `/passport`):**
  - `35 × 45 mm` (India, UK, EU, Schengen)
  - `51 × 51 mm` / `2 × 2 in` (US Visa, OCI)
  - `25 × 35 mm` (PAN / Stamp / Admit card)
  - `35 × 35 mm`, `30 × 40 mm`, `40 × 50 mm`, `4 × 6 in`, `5 × 7 in`
  - Live close-up + A4 sheet composite preview with `4×`, `5×`, `6×`, `8×`, `12×`, or `Max-Fit` copies
  - Interactive editing: Zoom (`+/-`), Position nudge (`↑↓←→`), Brightness (`+/-`), Rotate `90°`, Background (`Original`, `White`, `Light Blue`, `Soft Gray`), and optional **Name + Date strip**
- **Indian Govt Exam & Form Upload Formatter (`/exam`, `/sign`, `/presets`):**
  - Updatable JSON preset registry ([bot/presets/exam_presets.json](bot/presets/exam_presets.json)) with hot-reload: **UPSC**, **SSC (CGL/CHSL/MTS/GD)**, **IBPS / SBI / RBI**, **NTA (NEET/JEE/CUET/NET)**, **RRB Railway**, **GATE / JAM**, **State PSC / Police / Agniveer**, **PAN NSDL**, **PAN UTIITSL**, **Passport Seva / Visa**, **Parivahan / EPFO / Scholarship**, plus custom `W×H` & `KB` parser
  - Dedicated **Signature & Thumb Cleaner**: shadow removal, `#FFFFFF` pure white paper whitening, `Black Ink` / `Blue Ink` / `Clean Original` modes, aspect-preserving canvas fit
  - Precision KB targeting (`[min_kb, max_kb]`) for both JPEG (binary search quality + standard JPEG `COM` padding when tiny images fall below minimum KB) and PNG, sent uncompressed as Telegram Documents
- **Vector Cut Guides:** Choose between subtle dashed card outlines, corner crop marks (zero ink on card edges), or borderless.

### 2. Smart Card Detection & Image Enhancement
- **Multi-Strategy 4-Point Perspective Dewarp:** Detects tilted or keystone-distorted cards on desks/tables and warps cleanly to flat upright orientation (`INTER_LANCZOS4`).
- **Auto Orientation & 1-Tap Controls:** Rotate 90°, swap Front/Back, or switch between **Auto Perspective Crop** and **Full Smart Fit**.
- **Print-Optimized Enhancement Modes:**
  - `Auto` / `Natural` — Color-cast neutralization, gentle Lab CLAHE, bilateral denoise, and crisp text sharpening without blowing out ID photos.
  - `Scan Pro` — Morphological shadow removal + paper whiteness boost (flatbed scanner look for phone photos of documents).
  - `B&W Toner-Saver` — High-contrast crisp black-and-white photocopy mode that saves ink/toner while preserving photo midtones.
  - `Raw` — Perspective & exact sizing only.

### 3. Cyber Cafe & CSC Operator Workflows
- **Album Pairing:** Select Front + Back together in Telegram and send as an album — automatically paired onto one aligned A4 sheet.
- **Layouts:**
  - `Side-by-Side` (Front + Back horizontally for cutting & lamination pouches)
  - `Book-Fold` (Aligned across exact A4 centerline `x = 105 mm` — fold and laminate upright without cutting between sides)
  - `Duplex Long-Edge / Short-Edge` (2-page mirrored layouts with configurable millimeter X/Y printer calibration nudge in `/settings`)
  - `4×`, `8×`, and `10× Compact` multi-copy sheets to eliminate paper waste
- **Batch Sheet Mode (`/batch`):** Queue up to 8 cards per A4 page (auto-paginated) across multiple customers.
- **Encrypted PDF & e-Aadhaar Support:** Unlock password-protected PDFs (like UIDAI e-Aadhaar / e-PAN) in memory and auto-extract Front & Back CR80 cards cleanly.
- **Passport Photo Studio:** Automatic face-centered biometric framing + optional White / Light Blue background replacement (`rembg` with offline OpenCV GrabCut fallback).

### 4. Privacy-by-Architecture
- **100% Local Processing:** Zero external cloud AI calls.
- **Zero Disk Retention:** Ephemeral per-session workspaces are securely zero-wiped and deleted immediately on `/wipe`, after export cleanup, or automatically after 10 minutes of inactivity (`SESSION_TTL_SECONDS`).
- **Metadata Stripping:** EXIF/GPS/camera tags and PDF personal metadata are stripped.
- **Optional Cyber Cafe Hygiene:** Enable **Auto-Delete Bot Output** (5 or 15 min) in `/settings` and/or lock generated PDFs with a one-time PIN.

## Setup & Running

### Option A: Run in Google Colab (One-Click)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/levithebutcher/a4-print-studio-bot/blob/main/A4_Print_Studio_Bot_Colab.ipynb)

Open [A4_Print_Studio_Bot_Colab.ipynb](A4_Print_Studio_Bot_Colab.ipynb) in Colab, add `BOT_TOKEN` to Colab Secrets (or paste hidden at prompt), and run the 4 cells.

### Option B: Run Locally

1. **Install dependencies with `uv`:**
   ```bash
   uv sync
   ```
2. **Configure environment:**
   ```bash
   cp .env.example .env
   # Edit .env and set BOT_TOKEN from @BotFather
   ```
3. **Run the bot:**
   ```bash
   uv run python -m bot.main
   ```
4. **Run tests:**
   ```bash
   uv run pytest -v
   ```
