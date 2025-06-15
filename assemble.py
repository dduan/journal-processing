#!/usr/bin/env python3
"""
assemble_ocr_pdf.py

Assemble all PNG files in a folder into a single, searchable PDF
with an invisible OCR text layer, using Tesseract OCR.

Dependencies:
    pip install pillow pytesseract PyPDF2

Requires Tesseract‑OCR installed and on your PATH.

Usage:
    python assemble_ocr_pdf.py /path/to/png_folder output.pdf
"""
import argparse
import io
import os
import re
from pathlib import Path

from PIL import Image
import pytesseract
from PyPDF2 import PdfMerger, PdfReader


def natural_sort_key(s: str):
    """Return a key for natural sorting (e.g., page2 before page10)."""
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r"(\d+)", s)]


def ocr_png_to_pdf_bytes(img_path: Path) -> bytes:
    """Run Tesseract OCR on a PNG and return a PDF with an invisible text layer."""
    with Image.open(img_path) as image:
        # Convert non‑RGB images (e.g., grayscale) to RGB so Tesseract embeds correctly
        if image.mode != "RGB":
            image = image.convert("RGB")
        pdf_bytes = pytesseract.image_to_pdf_or_hocr(image, extension="pdf", config="--psm 6")
    return pdf_bytes


def main(folder: Path, output_pdf: Path):
    png_files = sorted(folder.glob("*.png"), key=lambda p: natural_sort_key(p.name))
    if not png_files:
        raise SystemExit(f"No PNG files found in {folder}")

    merger = PdfMerger()

    for png_file in png_files:
        pdf_bytes = ocr_png_to_pdf_bytes(png_file)
        merger.append(PdfReader(io.BytesIO(pdf_bytes)))
        print(f"Processed {png_file.name}")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with output_pdf.open("wb") as f_out:
        merger.write(f_out)
    merger.close()
    print(f"Wrote searchable PDF to {output_pdf}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assemble PNG scans into a searchable PDF")
    parser.add_argument("png_folder", type=Path, help="Folder containing PNG files")
    parser.add_argument("output_pdf", type=Path, help="Path to output PDF file")
    args = parser.parse_args()
    main(args.png_folder, args.output_pdf)
