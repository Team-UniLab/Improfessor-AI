# crawl_book.py
import argparse
import json
import re
from pathlib import Path
from typing import Dict, Tuple

from PyPDF2 import PdfReader, PdfWriter


def slugify(name: str) -> str:
    """Make a safe file name."""
    name = re.sub(r"[^\w\s.-]", "", name, flags=re.UNICODE).strip()
    name = re.sub(r"\s+", "_", name)
    return name or "section"


def normalize_sections(sections, total_pages: int) -> Dict[str, Tuple[int, int]]:
    """
    Accept:
      dict: {"Title": [start, end|null], ...}
      list: [{"title": "...", "start_page": n, "end_page": m|null}, ...]
    Return {title: (start, end)} with 1-based inclusive pages.
    """
    out: Dict[str, Tuple[int, int]] = {}

    if isinstance(sections, dict):
        for title, rng in sections.items():
            if not isinstance(rng, list) or not (1 <= len(rng) <= 2):
                raise ValueError(f"Invalid range for '{title}': {rng}")
            start = rng[0]
            end = rng[1] if len(rng) == 2 else None
            if start is None or int(start) < 1:
                raise ValueError(f"Invalid start for '{title}': {rng}")
            start = int(start)
            end = total_pages if end is None else int(end)
            if end < start:
                raise ValueError(f"end < start for '{title}': {rng}")
            if end > total_pages:
                end = total_pages
            out[title] = (start, end)
        return out

    if isinstance(sections, list):
        for item in sections:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid item: {item}")
            title = item.get("title")
            start = item.get("start_page")
            end = item.get("end_page")
            if not title or not isinstance(title, str):
                raise ValueError(f"Invalid title: {item}")
            if start is None or int(start) < 1:
                raise ValueError(f"Invalid start_page in '{title}': {item}")
            start = int(start)
            end = total_pages if end is None else int(end)
            if end < start:
                raise ValueError(f"end_page < start_page for '{title}': {item}")
            if end > total_pages:
                end = total_pages
            out[title] = (start, end)
        return out

    raise ValueError("sections must be a dict or a list of objects")


def extract_sections(input_pdf: Path, sections_map: Dict[str, Tuple[int, int]], output_dir: Path) -> None:
    """Write each [start, end] range to its own PDF."""
    reader = PdfReader(str(input_pdf))
    output_dir.mkdir(parents=True, exist_ok=True)
    for title, (start, end) in sections_map.items():
        writer = PdfWriter()
        for i in range(start - 1, end):  # PyPDF2 pages are 0-based
            writer.add_page(reader.pages[i])
        out_path = output_dir / f"{slugify(title)}.pdf"
        with open(out_path, "wb") as f:
            writer.write(f)
        print(f"Saved: {out_path} (pages {start}-{end})")


def main():
    parser = argparse.ArgumentParser(
        description="Split a PDF into section PDFs by page ranges."
    )
    parser.add_argument(
        "--pdf",
        default="books/book1.pdf",
        help="Input PDF path (default: ./books/book.pdf)",
    )
    parser.add_argument(
        "--sections_json",
        default="sections/section1.json",
        help="JSON mapping of sections (default: ./sections/section1.json)",
    )
    parser.add_argument(
        "--out_dir",
        default="../../courses/Books/Modern History",
        help="Output directory (default: ../../courses/Books/Modern History)",
    )
    args = parser.parse_args()

    input_pdf = Path(args.pdf).resolve()
    sections_json = Path(args.sections_json).resolve()
    out_dir = Path(args.out_dir).resolve()

    if not input_pdf.exists():
        raise SystemExit(f"Input PDF not found: {input_pdf}")
    if not sections_json.exists():
        raise SystemExit(f"Sections JSON not found: {sections_json}")

    reader = PdfReader(str(input_pdf))
    total_pages = len(reader.pages)
    print(f"PDF pages: {total_pages}")

    with open(sections_json, "r", encoding="utf-8") as f:
        raw_sections = json.load(f)

    sections_map = normalize_sections(raw_sections, total_pages)
    extract_sections(input_pdf, sections_map, out_dir)
    print(f"Done. Output dir: {out_dir}")


if __name__ == "__main__":
    main()
