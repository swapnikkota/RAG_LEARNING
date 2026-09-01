"""
Step 2 (ChromaDB version): Embed chunks from PDFs and store them in a
persistent ChromaDB collection, instead of manually saving .npy/.json files.

What ChromaDB gives you over the manual approach:
- Persistence: data survives between runs automatically (stored in ./chroma_db/)
- Built-in metadata storage alongside each vector (no separate JSON file to keep in sync)
- An indexed search (HNSW) instead of a brute-force loop - matters once you
  have thousands of chunks instead of a handful
- A cleaner "add/query/delete" API instead of hand-rolled file I/O

We still use the same sentence-transformers model to CREATE the embeddings
(Chroma can generate embeddings itself too, but using our own model keeps
this consistent with what you already understand from Step 2 originally).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import chromadb
from sentence_transformers import SentenceTransformer
from step1_load_pdfs import load_and_chunk_folder

COLLECTION_NAME = "pdf_chunks"
CHROMA_PATH = "./chroma_db"

model = SentenceTransformer("all-MiniLM-L6-v2")


def build_collection(folder: str = "source_pdfs", max_words: int = 200,
                      overlap_sentences: int = 1):
    chunks, metadata = load_and_chunk_folder(folder, max_words, overlap_sentences)

    print(f"Embedding {len(chunks)} chunks...")
    embeddings = model.encode(chunks, convert_to_numpy=True).tolist()

    # Chroma needs a unique string ID for every entry
    ids = [f"chunk_{i}" for i in range(len(chunks))]

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # If this collection already exists from a previous run, delete it first
    # so re-running this script doesn't create duplicate/stale entries.
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
        print(f"Removed existing '{COLLECTION_NAME}' collection to rebuild fresh.")

    # By default Chroma uses squared L2 distance. We explicitly request
    # cosine distance so it matches the cosine similarity logic from our
    # manual version (step3_retrieval.py) - keeps scores comparable and
    # makes the "1 - distance = similarity" conversion in Step 3 correct.
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,      # the actual chunk text
        metadatas=metadata,    # {"source": ..., "page": ...} per chunk
    )

    print(f"Stored {collection.count()} chunks in ChromaDB at '{CHROMA_PATH}/'")
    return collection


if __name__ == "__main__":
    collection = build_collection()
    print(f"\nDone. Collection '{COLLECTION_NAME}' now has {collection.count()} chunks.")