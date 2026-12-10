"""PDF ingestion: Markdown extraction, section-aware chunking, FAISS, and BM25."""
from __future__ import annotations

import pickle
import re
import os
from pathlib import Path
from typing import Iterable

import faiss
import pymupdf4llm
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "raw_pdfs"
INDEX_DIR = ROOT / "data" / "index"
EMBEDDING_MODEL = "@cf/qwen/qwen3-embedding-0.6b"
load_dotenv(ROOT / ".env")
account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
api_token = os.getenv("CLOUDFLARE_API_TOKEN")
base_url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"
api_key = api_token


def cloudflare_embedding_client() -> OpenAIEmbeddings:
    """Create the Cloudflare Workers AI embedding client from .env credentials."""
    if not account_id or not api_key:
        raise RuntimeError(
            "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be set in .env. "
            "Copy .env.example to .env and add a Workers AI token."
        )
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=base_url,
        api_key=api_key,
        check_embedding_ctx_length=False,
    )


class Chunk(BaseModel):
    """A retrievable, page-addressable portion of a source PDF."""

    id: int
    content: str = Field(min_length=1)
    source_file: str
    page: int = Field(ge=1)
    section: str = "Document"


def tokenize(text: str) -> list[str]:
    """Retain GPU part numbers, memory names, and numbers for lexical retrieval."""
    return re.findall(r"[A-Za-z]+[\w.-]*|\d+(?:\.\d+)?", text.lower())


def _sections(markdown: str) -> Iterable[tuple[str, str]]:
    heading = "Document"
    buffer: list[str] = []
    for line in markdown.splitlines():
        match = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
        if match:
            if "\n".join(buffer).strip():
                yield heading, "\n".join(buffer).strip()
            heading, buffer = match.group(1), [line]
        else:
            buffer.append(line)
    if "\n".join(buffer).strip():
        yield heading, "\n".join(buffer).strip()


def split_markdown(markdown: str, source_file: str, page: int, start_id: int) -> list[Chunk]:
    """Split by Markdown sections then by lines, overlapping without discarding tables."""
    chunks: list[Chunk] = []
    next_id = start_id
    max_chars, overlap_chars = 2200, 350
    for section, body in _sections(markdown):
        lines, current = body.splitlines(), []
        size = 0
        for line in lines:
            line_size = len(line) + 1
            if current and size + line_size > max_chars:
                content = "\n".join(current).strip()
                if content:
                    chunks.append(Chunk(id=next_id, content=content, source_file=source_file, page=page, section=section))
                    next_id += 1
                tail: list[str] = []
                tail_size = 0
                for candidate in reversed(current):
                    tail.insert(0, candidate)
                    tail_size += len(candidate) + 1
                    if tail_size >= overlap_chars:
                        break
                current, size = tail, tail_size
            current.append(line)
            size += line_size
        content = "\n".join(current).strip()
        if content:
            chunks.append(Chunk(id=next_id, content=content, source_file=source_file, page=page, section=section))
            next_id += 1
    return chunks


def extract_chunks(pdf_path: Path, start_id: int) -> list[Chunk]:
    """Extract per-page Markdown so citations retain their original page number."""
    # OCR is opt-in: it can require substantial extra RAM. The parser still
    # records image-only pages with a page marker when OCR is unavailable.
    pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True, write_images=False, use_ocr=False)
    if not isinstance(pages, list):
        pages = [{"text": str(pages), "metadata": {"page": 0}}]
    chunks: list[Chunk] = []
    next_id = start_id
    for fallback_page, page_data in enumerate(pages, start=1):
        if isinstance(page_data, dict):
            text = str(page_data.get("text", ""))
            metadata = page_data.get("metadata", {}) or {}
            page_number = int(metadata.get("page", fallback_page - 1)) + 1
        else:
            text, page_number = str(page_data), fallback_page
        # Some vendor briefs are image-only. pymupdf4llm uses RapidOCR when it
        # is installed; retain an explicit page marker if OCR yields no text so
        # every source page remains represented and the condition is visible.
        if not text.strip():
            text = "# Scanned page\nNo machine-readable text was extracted from this page."
        page_chunks = split_markdown(text, pdf_path.name, page_number, next_id)
        chunks.extend(page_chunks)
        next_id += len(page_chunks)
    return chunks


def build_index() -> dict[str, int]:
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {PDF_DIR}")
    all_chunks: list[Chunk] = []
    for pdf in pdfs:
        extracted = extract_chunks(pdf, len(all_chunks))
        print(f"Parsed {pdf.name}: {len(extracted)} chunks")
        all_chunks.extend(extracted)
    if not all_chunks:
        raise RuntimeError("PDF parsing produced no text chunks")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    embedder = cloudflare_embedding_client()
    # Keep embedding requests bounded for predictable Workers AI request sizes.
    vectors: list[list[float]] = []
    texts = [chunk.content for chunk in all_chunks]
    for offset in range(0, len(texts), 16):
        vectors.extend(embedder.embed_documents(texts[offset : offset + 16]))
        print(f"Embedded {min(offset + 16, len(texts))}/{len(texts)} chunks")
    import numpy as np
    matrix = np.asarray(vectors, dtype="float32")
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))

    bm25 = BM25Okapi([tokenize(chunk.content) for chunk in all_chunks])
    with (INDEX_DIR / "bm25.pkl").open("wb") as handle:
        pickle.dump(bm25, handle)
    with (INDEX_DIR / "chunks.pkl").open("wb") as handle:
        pickle.dump([chunk.model_dump() for chunk in all_chunks], handle)
    return {"pdfs": len(pdfs), "chunks": len(all_chunks)}


if __name__ == "__main__":
    result = build_index()
    print(f"Index complete: {result['pdfs']} PDFs, {result['chunks']} chunks -> {INDEX_DIR}")
