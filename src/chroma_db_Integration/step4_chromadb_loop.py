"""
Step 4 (ChromaDB version): Generation loop using ChromaDB for retrieval.

Same generation logic as before - only the retrieval source changed,
from manually loaded .npy/.json files to a persistent Chroma collection.
"""
import anthropic
from step3_chromadb_retrieval import get_collection, retrieve_top_k


def build_prompt(question: str, retrieved: list[tuple[str, float, dict]]) -> str:
    context = "\n\n".join(
        f"[Source {i+1}]\n{chunk}"
        for i, (chunk, score, meta) in enumerate(retrieved)
    )

    prompt = f"""Answer the question using ONLY the context provided below.
If the context does not contain enough information to answer, say so clearly -
do not make up an answer.

When you use information from a source, tag the relevant sentence with its
source number in square brackets, like [Source 1] or [Source 2]. Use the
exact source numbers shown below.

Context:
{context}

Question: {question}

Answer:"""
    return prompt


def print_citation_key(retrieved: list[tuple[str, float, dict]]):
    print("Citation key:")
    for i, (chunk, score, meta) in enumerate(retrieved, 1):
        print(f"  [Source {i}] -> {meta['source']}, page {meta['page']} (relevance: {score:.3f})")


def generate_answer(question: str, retrieved: list[tuple[str, float, dict]],
                     client: anthropic.Anthropic) -> str:
    prompt = build_prompt(question, retrieved)
    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text


def main():
    print("Connecting to ChromaDB...")
    collection = get_collection()
    print(f"Ready. Collection has {collection.count()} chunks.")

    client = anthropic.Anthropic()

    print("Ask a question about your PDFs (type 'quit' or 'exit' to stop).\n")

    while True:
        question = input("Your question: ").strip()

        if question.lower() in ("quit", "exit", ""):
            print("Goodbye!")
            break

        retrieved = retrieve_top_k(question, collection, k=3)

        try:
            answer = generate_answer(question, retrieved, client)
        except Exception as e:
            print(f"\n[Error calling the API: {e}]\n")
            continue

        print(f"\nAnswer: {answer}\n")
        print_citation_key(retrieved)
        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()