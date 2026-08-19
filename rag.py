import chromadb

from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(
    MODEL_NAME
)


# connect to chroma db

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)


collection = chroma_client.get_collection(
    name="literary_theory"
)


print("=" * 60)
print("PDF RAG - RETRIEVAL")
print("=" * 60)

print(
    "Chunks in database:",
    collection.count()
)
#Embedding

def create_question_embedding(question):

    embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    return embedding.tolist()


## retrive top k

def retrieve_chunks(question, top_k=3):

    question_embedding = create_question_embedding(
        question
    )

    results = collection.query(
        query_embeddings=[
            question_embedding
        ],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    return results

#Display results

def display_results(question, results):

    print()
    print("=" * 60)
    print("QUESTION")
    print("=" * 60)

    print(question)

    print()
    print("=" * 60)
    print("TOP 3 RETRIEVED CHUNKS")
    print("=" * 60)

    documents = results["documents"][0]

    metadatas = results["metadatas"][0]

    distances = results["distances"][0]

    for i in range(len(documents)):

        metadata = metadatas[i]

        print()
        print(f"Rank         : {i + 1}")

        print(
            f"Chunk Number : "
            f"{metadata['chunk_number']}"
        )

        print(
            f"Page Number  : "
            f"{metadata['page_number']}"
        )

        print(
            f"Distance     : "
            f"{distances[i]:.4f}"
        )

        print("-" * 60)

        print(documents[i])

        print("-" * 60)


# Main

if __name__ == "__main__":

    question = input(
        "\nAsk a question about the PDF: "
    ).strip()

    if not question:

        print(
            "Question cannot be empty."
        )

        exit()

    results = retrieve_chunks(
        question,
        top_k=3
    )

    display_results(
        question,
        results
    )