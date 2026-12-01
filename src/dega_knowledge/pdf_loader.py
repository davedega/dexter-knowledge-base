from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class PdfPage:
    number: int
    text: str


@dataclass(frozen=True)
class PdfDocument:
    sha256: str
    pages: tuple[PdfPage, ...]


def load_pdf(path: Path) -> PdfDocument:
    with path.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError(f"Encrypted PDF requires a password: {path.name}")
        pages = tuple(
            PdfPage(number=index + 1, text=page.get_text("text")) for index, page in enumerate(pdf)
        )
    if not any(page.text.strip() for page in pages):
        raise ValueError(f"No extractable text in {path.name}; OCR it before ingestion")
    return PdfDocument(checksum, pages)
