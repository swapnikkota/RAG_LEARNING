"""
Step 4: Generation - the final step of RAG.

We take the top-k retrieved chunks (from Step 3) and the user's question,
combine them into a single prompt, and send that to an LLM. The LLM is
instructed to answer using ONLY the provided context - this is what
"grounds" the response and reduces hallucination.

This pickle is only for demo purposes - in a real system, you would likely use a more sophisticated retrieval mechanism (e.g., a vector database) and a more robust prompt construction method.
"""
import numpy as np
import pickle
import anthropic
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


def generate_answer(question: str, retrieved_chunks: list[tuple[str, float]]) -> str:
    prompt = build_prompt(question, retrieved_chunks)

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from environment
    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text


if __name__ == "__main__":
    # Load everything saved from earlier steps
    #chunk_embeddings = np.load("chunk_embeddings_demo.npy")
    chunk_embeddings = np.load("chunk_embeddings.npy")
    with open("vectorizer_demo.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open("chunks.txt", "r", encoding="utf-8") as f:
        chunks = f.read().split("\n<<<CHUNK_SEP>>>\n")

    question = "What is cosine similarity used for?"

    # Step 3: Retrieve
    retrieved = retrieve_top_k(question, vectorizer, chunk_embeddings, chunks, k=3)

    print("=== Retrieved Context ===")
    for chunk, score in retrieved:
        print(f"(score: {score:.4f}) {chunk[:80]}...")

    print("\n=== Full Prompt Sent to LLM ===")
    print(build_prompt(question, retrieved))

    print("\n=== Generated Answer ===")
    answer = generate_answer(question, retrieved)
    print(answer)