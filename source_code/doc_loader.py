"""Lightweight, in-memory document loader and chunker for resumes and JDs.

Reads directly from uploaded bytes (no temporary file leaks on disk) and keeps
one combined text record per uploaded file (fixing multi-page PDF mismatches).
"""

from __future__ import annotations

import csv
import io
import os
from dataclasses import dataclass
from typing import List

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pptx import Presentation
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".pptx", ".html", ".htm", ".csv")


@dataclass
class LoadedDocument:
    filename: str
    text: str


@dataclass
class TextChunk:
    filename: str
    chunk_index: int
    text: str


def _decode_bytes(data: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def _extract_pdf(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(page_text.strip())
    return "\n\n".join(pages)


def _extract_docx(data: bytes) -> str:
    doc = DocxDocument(io.BytesIO(data))
    parts: List[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _extract_pptx(data: bytes) -> str:
    prs = Presentation(io.BytesIO(data))
    parts: List[str] = []
    for slide_idx, slide in enumerate(prs.slides, start=1):
        slide_texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                slide_texts.append(shape.text.strip())
        if slide_texts:
            parts.append(f"[Slide {slide_idx}]\n" + "\n".join(slide_texts))
    return "\n\n".join(parts)


def _extract_html(data: bytes) -> str:
    soup = BeautifulSoup(_decode_bytes(data), "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return "\n".join(
        line.strip() for line in soup.get_text(separator="\n").splitlines() if line.strip()
    )


def _extract_csv(data: bytes) -> str:
    text = _decode_bytes(data)
    reader = csv.reader(io.StringIO(text))
    rows = [" | ".join(cell.strip() for cell in row) for row in reader if any(cell.strip() for cell in row)]
    return "\n".join(rows)


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    """Extract clean plain text from supported file formats."""
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        return _extract_pdf(data)
    if ext == ".docx":
        return _extract_docx(data)
    if ext == ".pptx":
        return _extract_pptx(data)
    if ext in (".html", ".htm"):
        return _extract_html(data)
    if ext == ".csv":
        return _extract_csv(data)
    if ext in (".txt", ".md"):
        return _decode_bytes(data)
    raise ValueError(f"Unsupported file format: {ext or 'unknown'}")


def load_uploaded_files(uploaded_files) -> tuple[List[LoadedDocument], List[str]]:
    """Load Streamlit UploadedFile objects into one LoadedDocument per file.

    Returns (documents, warnings).
    """
    documents: List[LoadedDocument] = []
    warnings: List[str] = []

    for uploaded_file in uploaded_files or []:
        try:
            raw_bytes = uploaded_file.getvalue()
            text = extract_text_from_bytes(uploaded_file.name, raw_bytes).strip()
            if not text:
                warnings.append(f"`{uploaded_file.name}` had no extractable text (possibly a scanned image PDF).")
                continue
            documents.append(LoadedDocument(filename=uploaded_file.name, text=text))
        except Exception as exc:
            warnings.append(f"Could not read `{uploaded_file.name}`: {exc}")

    return documents, warnings


def chunk_documents(
    documents: List[LoadedDocument],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> List[TextChunk]:
    """Split documents into overlapping chunks preserving filename metadata."""
    chunks: List[TextChunk] = []
    step = max(chunk_size - overlap, 1)

    for doc in documents:
        normalized = " ".join(doc.text.split())
        if not normalized:
            continue
        if len(normalized) <= chunk_size:
            chunks.append(TextChunk(filename=doc.filename, chunk_index=0, text=normalized))
            continue

        start = 0
        idx = 0
        text_len = len(normalized)
        while start < text_len:
            end = min(start + chunk_size, text_len)
            if end < text_len:
                # Try to break at a space boundary near the end of the chunk
                space_pos = normalized.rfind(" ", start + chunk_size // 2, end)
                if space_pos != -1:
                    end = space_pos
            chunk_str = normalized[start:end].strip()
            if chunk_str:
                chunks.append(TextChunk(filename=doc.filename, chunk_index=idx, text=chunk_str))
                idx += 1
            if end >= text_len:
                break
            start = max(end - overlap, start + step)

    return chunks
