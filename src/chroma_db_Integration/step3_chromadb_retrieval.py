"""
Step 3 (ChromaDB version): Retrieve relevant chunks using Chroma's built-in
search, instead of manually looping and computing cosine similarity ourselves.

Chroma handles the "find nearest vectors" step internally using an indexed
algorithm (HNSW - Hierarchical Navigable Small World), which is what
production vector databases use to stay fast even with millions of vectors.
The manual version we built earlier (step3_retrieval.py) is what this
replaces conceptually - same idea, but Chroma does the heavy lifting.
"""
import chromadb
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "pdf_chunks"
CHROMA_PATH = "./chroma_db"

model = SentenceTransformer("all-MiniLM-L6-v2")


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(name=COLLECTION_NAME)


def retrieve_top_k(question: str, collection, k: int = 3):
    """
    Returns a list of (chunk_text, score, meta_dict) tuples,
    matching the same shape the manual version returned.
    """
    question_embedding = model.encode([question], convert_to_numpy=True).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=k,
    )

    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    # Chroma returns DISTANCE (lower = more similar), not similarity
    # (higher = more similar). Convert so scores mean the same thing
    # as before: higher score = more relevant.
    scores = [1 - d for d in distances]

    return list(zip(chunks, scores, metadatas))


if __name__ == "__main__":
    collection = get_collection()
    print(f"Loaded collection with {collection.count()} chunks.\n")

    question = "What is cosine similarity used for?"
    print(f"Question: {question}\n")

    results = retrieve_top_k(question, collection, k=3)

    for rank, (chunk, score, meta) in enumerate(results, 1):
        print(f"--- Rank {rank} | Score: {score:.4f} | Source: {meta['source']} (page {meta['page']}) ---")
        print(chunk)
        print()