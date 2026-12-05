"""OCR wrapper for scanned book PDFs using OCRmyPDF + Tesseract (Step 4.2b)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional

from loguru import logger

from src.config import settings


def run_ocr(
    input_pdf: Path,
    output_pdf: Optional[Path] = None,
    language: Optional[str] = None,
    force: bool = False,
) -> Path:
    """Run OCRmyPDF on a scanned PDF while keeping page count and order identical.

    Requires `ocrmypdf` (with `tesseract` and `ghostscript` installed on PATH).
    """
    src = Path(input_pdf)
    if not src.exists():
        raise FileNotFoundError(f"Input PDF not found: {src}")

    if shutil.which("tesseract") is None:
        raise RuntimeError(
            "Tesseract OCR binary was not found on PATH. "
            "Install Tesseract OCR (with 'eng' language data) and Ghostscript to OCR scanned PDFs."
        )

    lang = language or settings.ocr_language
    settings.ocr_dir.mkdir(parents=True, exist_ok=True)
    dst = Path(output_pdf) if output_pdf else settings.ocr_dir / f"{src.stem}_ocr.pdf"

    if dst.exists() and not force:
        logger.info("Using existing OCR output: {}", dst)
        return dst

    cmd = [
        "ocrmypdf",
        "--deskew",
        "--rotate-pages",
        "--clean",
        "--optimize",
        "1",
        "--force-ocr",
        "-l",
        lang,
        "--output-type",
        "pdf",
        str(src),
        str(dst),
    ]
    logger.info("Running OCRmyPDF: {}", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ocrmypdf CLI was not found. Ensure ocrmypdf is installed in the active environment."
        ) from exc

    return dst
