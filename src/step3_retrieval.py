"""
Step 3: Given a user question, find the most relevant chunks.

This is "retrieval" - the core of RAG. We:
1. Embed the question using the SAME method used for the chunks
2. Compute cosine similarity between the question vector and every chunk vector
3. Return the top-k highest scoring chunks

This version uses the PDF embeddings created in step2_embeddings_pdf.py.
"""
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
   """Manual cosine similarity: dot product / (magnitude of a * magnitude of b)"""
   dot_product = np.dot(a, b)
   magnitude_a = np.linalg.norm(a)
   magnitude_b = np.linalg.norm(b)
   if magnitude_a == 0 or magnitude_b == 0:
       return 0.0
   return dot_product / (magnitude_a * magnitude_b)


def retrieve_top_k(question: str, chunk_embeddings: np.ndarray,
                    chunks: list[str], k: int = 3):
   question_vector = model.encode([question], convert_to_numpy=True)[0]

   scores = []
   for i, chunk_vector in enumerate(chunk_embeddings):
       score = cosine_similarity(question_vector, chunk_vector)
       scores.append((score, i))

   scores.sort(key=lambda x: x[0], reverse=True)
   top_k = scores[:k]

   results = [(chunks[i], score) for score, i in top_k]
   return results


if __name__ == "__main__":
   chunk_embeddings = np.load("chunk_embeddings_pdf.npy")
   with open("chunks.txt", "r", encoding="utf-8") as f:
       chunks = f.read().split("\n<<<CHUNK_SEP>>>\n")

   question = "What is cosine similarity used for?"
   print(f"Question: {question}\n")

   results = retrieve_top_k(question, chunk_embeddings, chunks, k=3)

   for rank, (chunk, score) in enumerate(results, 1):
       print(f"--- Rank {rank} | Score: {score:.4f} ---")
       print(chunk)
       print()