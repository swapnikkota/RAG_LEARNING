"""
Step 2 (PDF version): Embed chunks loaded from the source_pdfs/ folder,
and save metadata (source filename + page) alongside the embeddings.
"""
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from step1_load_pdfs import load_and_chunk_folder

model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_chunks(chunks: list[str]) -> np.ndarray:
    return model.encode(chunks, convert_to_numpy=True)


if __name__ == "__main__":
    chunks, metadata = load_and_chunk_folder(max_words=200, overlap_sentences=1)

    print(f"Embedding {len(chunks)} chunks...")
    embeddings = embed_chunks(chunks)
    print(f"Done. Each embedding has {embeddings.shape[1]} dimensions.\n")

    # Save embeddings
    np.save("chunk_embeddings_pdf.npy", embeddings)

    # Save chunk text
    with open("chunks.txt", "w", encoding="utf-8") as f:
        f.write("\n<<<CHUNK_SEP>>>\n".join(chunks))

    # Save metadata (source file + page for each chunk), same order as chunks
    with open("chunk_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Saved: chunk_embeddings_pdf.npy, chunks.txt, chunk_metadata.json")
    print(f"\nExample - chunk 0 came from: {metadata[0]['source']}, page {metadata[0]['page']}")
