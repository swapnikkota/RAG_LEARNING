"""
Step 4: Generation - now with a multi-question loop.

Instead of hardcoding one question and exiting, this version:
1. Loads chunks + embeddings ONCE at startup (expensive step, done once)
2. Loops, asking you for a question each time
3. Retrieves + generates an answer for each question
4. Exits when you type 'quit' or 'exit'

This version uses the PDF embeddings created in step2_embeddings_pdf.py.
"""
import os

import anthropic
import numpy as np

from step3_retrieval import retrieve_top_k


def build_prompt(question: str, retrieved_chunks: list[tuple[str, float]]) -> str:
    context = "\n\n".join(
        f"[Source {i+1}]\n{chunk}"
        for i, (chunk, score) in enumerate(retrieved_chunks)
    )

    prompt = f"""Answer the question using ONLY the context provided below.
If the context does not contain enough information to answer, say so clearly -
do not make up an answer.

Context:
{context}

Question: {question}

Answer:"""
    return prompt


def generate_answer(question: str, retrieved_chunks: list[tuple[str, float]],
                     client: anthropic.Anthropic) -> str:
    prompt = build_prompt(question, retrieved_chunks)

    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text


def main():
    # --- One-time setup: load embeddings, chunks, and the API client ---
    print("Loading embeddings and chunks...")
    chunk_embeddings = np.load("chunk_embeddings_pdf.npy")

    with open("chunks.txt", "r", encoding="utf-8") as f:
        chunks = f.read().split("\n<<<CHUNK_SEP>>>\n")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Export it in your shell before running step4."
        )

    client = anthropic.Anthropic(api_key=api_key)

    print(f"Ready. Loaded {len(chunks)} chunks.")
    print("Ask a question about the document (type 'quit' or 'exit' to stop).\n")

    while True:
        question = input("Your question: ").strip()

        if question.lower() in ("quit", "exit", ""):
            print("Goodbye!")
            break

        retrieved = retrieve_top_k(question, chunk_embeddings, chunks, k=3)

        try:
            answer = generate_answer(question, retrieved, client)
        except Exception as e:
            print(f"\n[Error calling the API: {e}]\n")
            continue

        print(f"\nAnswer: {answer}\n")
        print("-" * 60 + "\n")


if __name__ == "__main__":
    main()