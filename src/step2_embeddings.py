"""
Step 2: Convert text chunks into embeddings (vectors).

An embedding model maps text -> a fixed-length list of numbers (a vector),
positioned in a high-dimensional space such that semantically similar
text ends up with vectors that are close together.

We use "all-MiniLM-L6-v2": a small, fast, well-regarded open embedding
model that runs on CPU and outputs 384-dimensional vectors.
"""
from sentence_transformers import SentenceTransformer
from step1_chunking import load_document, chunk_text
import numpy as np

# Load the embedding model (downloads once, then cached locally)
model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_chunks(chunks: list[str]) -> np.ndarray:
    """Turn a list of text chunks into a matrix of embeddings."""
    embeddings = model.encode(chunks, convert_to_numpy=True)
    return embeddings


if __name__ == "__main__":
    doc = load_document("sample_doc.txt")
    chunks = chunk_text(doc, max_words=60, overlap_sentences=1)

    embeddings = embed_chunks(chunks)

    print(f"Embedded {len(chunks)} chunks.")
    print(f"Each embedding has {embeddings.shape[1]} dimensions.\n")

    print("Chunk 0 text:")
    print(chunks[0])
    print("\nChunk 0 embedding (first 10 of 384 numbers):")
    print(embeddings[0][:10])

    # Save embeddings + chunks so Step 3 can reuse them without recomputing
    np.save("chunk_embeddings.npy", embeddings)
    with open("chunks.txt", "w", encoding="utf-8") as f:
        f.write("\n<<<CHUNK_SEP>>>\n".join(chunks))
    print("\nSaved embeddings to chunk_embeddings.npy and chunks to chunks.txt")
