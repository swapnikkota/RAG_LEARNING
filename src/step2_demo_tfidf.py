"""
DEMO ONLY: Illustrates the embedding concept using TF-IDF vectors,
which work fully offline (no model download needed).

IMPORTANT DISTINCTION FOR LEARNING:
- TF-IDF vectors are based on WORD OVERLAP (keyword matching).
- Real embeddings (like sentence-transformers) are based on MEANING,
  so they can match "car" and "automobile" even with zero shared words.
- We use TF-IDF here ONLY because it needs no internet/model download.
  For your real project, use step2_embeddings.py (sentence-transformers).
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from step1_chunking import load_document, chunk_text
import numpy as np

doc = load_document("sample_doc.txt")
chunks = chunk_text(doc, max_words=60, overlap_sentences=1)

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(chunks)
embeddings = tfidf_matrix.toarray()

print(f"Embedded {len(chunks)} chunks.")
print(f"Each 'embedding' (TF-IDF vector) has {embeddings.shape[1]} dimensions ")
print("(one dimension per unique word across all chunks).\n")

print("Chunk 0 text:")
print(chunks[0])
print(f"\nChunk 0 vector: {np.count_nonzero(embeddings[0])} non-zero values out of {embeddings.shape[1]}")
print("(most values are 0 because most words don't appear in this chunk)")

np.save("chunk_embeddings_demo.npy", embeddings)
with open("chunks.txt", "w", encoding="utf-8") as f:
    f.write("\n<<<CHUNK_SEP>>>\n".join(chunks))

import pickle
with open("vectorizer_demo.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\nSaved to chunk_embeddings_demo.npy, chunks.txt, vectorizer_demo.pkl")
