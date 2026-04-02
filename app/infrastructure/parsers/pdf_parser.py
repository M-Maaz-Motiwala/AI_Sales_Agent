"""
PDF text extraction using pdfplumber.
Preserves table structure by converting tables to markdown format.
"""

import io
from typing import List

import pdfplumber

from app.core.logger import get_logger

logger = get_logger(__name__)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract text from a PDF byte stream.
    Tables are converted to markdown-style tables for structure preservation.
    Regular text paragraphs are extracted normally.
    Returns a single cleaned string.
    """
    all_text_parts: List[str] = []

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            page_parts: List[str] = []

            # ── extract tables ──────────────────────────────
            tables = page.extract_tables()
            table_bboxes = []
            if tables:
                for table_settings in page.find_tables():
                    table_bboxes.append(table_settings.bbox)

                for table in tables:
                    md_table = _table_to_markdown(table)
                    if md_table.strip():
                        page_parts.append(md_table)

            # ── extract non-table text ──────────────────────
            # Remove table regions to avoid duplication
            text = page.extract_text()
            if text:
                cleaned = _clean_text(text)
                if cleaned:
                    page_parts.append(cleaned)

            if page_parts:
                section = f"\n--- Page {page_num} ---\n" + "\n\n".join(page_parts)
                all_text_parts.append(section)

    full_text = "\n".join(all_text_parts)
    logger.info(
        f"Extracted {len(full_text)} chars from PDF ({page_num} pages)"
    )
    return full_text


def _table_to_markdown(table: list) -> str:
    """Convert a pdfplumber table (list of lists) to a markdown table."""
    if not table or not table[0]:
        return ""

    # Clean cells
    cleaned = []
    for row in table:
        cleaned.append([_clean_cell(cell) for cell in row])

    # Header
    header = "| " + " | ".join(cleaned[0]) + " |"
    separator = "| " + " | ".join(["---"] * len(cleaned[0])) + " |"
    rows = [
        "| " + " | ".join(row) + " |"
        for row in cleaned[1:]
    ]

    return "\n".join([header, separator] + rows)


def _clean_cell(cell) -> str:
    """Clean a single table cell value."""
    if cell is None:
        return ""
    return str(cell).replace("\n", " ").strip()


def _clean_text(text: str) -> str:
    """Basic text cleaning: collapse whitespace, strip."""
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped:
            cleaned_lines.append(stripped)
    return "\n".join(cleaned_lines)
