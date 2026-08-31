"""
Step 1: Load a document and split it into overlapping chunks.

Why chunk at all?
- LLM context windows are limited, and stuffing a whole document in is wasteful.
- Smaller chunks = more precise retrieval (you get the specific paragraph
  that answers the question, not a whole document).
- Overlap between chunks helps avoid losing context when a sentence
  that matters gets split across a chunk boundary.
"""
import re


def load_document(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def split_into_sentences(text: str) -> list[str]:
    # Simple sentence splitter (good enough for learning; real projects
    # often use nltk, spacy, or a library like `semantic-text-splitter`).
    text = text.replace("\n\n", " ").replace("\n", " ")
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(text: str, max_words: int = 60, overlap_sentences: int = 1) -> list[str]:
    sentences = split_into_sentences(text)
    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:
        word_count = len(sentence.split())

        if current_word_count + word_count > max_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            # keep the last N sentences for overlap into the next chunk
            current_chunk = current_chunk[-overlap_sentences:]
            current_word_count = sum(len(s.split()) for s in current_chunk)

        current_chunk.append(sentence)
        current_word_count += word_count

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


if __name__ == "__main__":
    doc = load_document("sample_doc.txt")
    chunks = chunk_text(doc, max_words=60, overlap_sentences=1)

    print(f"Document split into {len(chunks)} chunks:\n")
    for i, chunk in enumerate(chunks):
        print(f"--- Chunk {i} ({len(chunk.split())} words) ---")
        print(chunk)
        print()
