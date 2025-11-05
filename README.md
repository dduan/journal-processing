# Journal Processing

Python scripts for digitizing handwritten notebooks and journals.

## Scripts

**crop_scan.py** - Automatically crops scanned notebook pages by detecting content boundaries using computer vision.

**assemble.py** - Converts PNG images into a searchable PDF using Tesseract OCR with invisible text layers.

## Usage

Requires Tesseract OCR installed. Run with uv:

```bash
uv run python crop_scan.py --input ./raw_scans --output ./cropped_pages
uv run python assemble.py ./oriented_pages my_journal.pdf
```
