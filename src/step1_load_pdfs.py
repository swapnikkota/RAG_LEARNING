"""
Step 1 (PDF version): Load every PDF in a folder, extract text, and chunk it.

Folder structure expected:
    rag_project/
        source_pdfs/       <- put your .pdf files here
            report1.pdf
            notes.pdf
            ...

Each chunk keeps track of WHICH file and page it came from, so later
(citations, debugging) you can trace an answer back to its source.
"""
import re
import os
from pathlib import Path
from pypdf import PdfReader

SOURCE_FOLDER = "source_pdfs"


def load_pdf_pages(pdf_path: str) -> list[tuple[int, str]]:
    """Returns a list of (page_number, page_text) for one PDF."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i + 1, text))  # 1-indexed page numbers for readability
    return pages


def split_into_sentences(text: str) -> list[str]:
    text = text.replace("\n\n", " ").replace("\n", " ")
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(text: str, max_words: int = 200, overlap_sentences: int = 1) -> list[str]:
    sentences = split_into_sentences(text)
    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:
        word_count = len(sentence.split())

        if current_word_count + word_count > max_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = current_chunk[-overlap_sentences:]
            current_word_count = sum(len(s.split()) for s in current_chunk)

        current_chunk.append(sentence)
        current_word_count += word_count

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def load_and_chunk_folder(folder: str = SOURCE_FOLDER, max_words: int = 200,
                            overlap_sentences: int = 1) -> tuple[list[str], list[dict]]:
    """
    Walks every PDF in `folder`, extracts + chunks its text.

    Returns:
        chunks: list of chunk text strings
        metadata: list of dicts, same length/order as chunks, each with
                  {"source": filename, "page": page_number}
    """
    pdf_files = sorted(Path(folder).glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in '{folder}/'. Add some .pdf files there first."
        )

    all_chunks = []
    all_metadata = []

    for pdf_path in pdf_files:
        print(f"Reading {pdf_path.name}...")
        pages = load_pdf_pages(str(pdf_path))

        for page_num, page_text in pages:
            page_chunks = chunk_text(page_text, max_words, overlap_sentences)
            for chunk in page_chunks:
                all_chunks.append(chunk)
                all_metadata.append({"source": pdf_path.name, "page": page_num})

    return all_chunks, all_metadata


if __name__ == "__main__":
    chunks, metadata = load_and_chunk_folder()

    print(f"\nTotal chunks created: {len(chunks)}\n")
    for i in range(min(3, len(chunks))):
        meta = metadata[i]
        print(f"--- Chunk {i} (from {meta['source']}, page {meta['page']}) ---")
        print(chunks[i][:200] + ("..." if len(chunks[i]) > 200 else ""))
        print()
