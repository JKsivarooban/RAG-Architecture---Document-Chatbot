import chromadb

from sentence_transformers import SentenceTransformer


# ============================================================
# 1. LOAD HUGGING FACE EMBEDDING MODEL
# ============================================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded.")


# ============================================================
# 2. CONNECT TO CHROMADB
# ============================================================

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)


collection = chroma_client.get_or_create_collection(
    name="literary_theory"
)


# ============================================================
# 3. CREATE EMBEDDINGS
# ============================================================

def create_embeddings(chunks):

    print()
    print("=" * 50)
    print("CREATING HUGGING FACE EMBEDDINGS")
    print("=" * 50)

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print(
        f"Creating embeddings for "
        f"{len(texts)} chunks..."
    )

    # --------------------------------------------------------
    # Convert all chunks into vectors
    # --------------------------------------------------------

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    print()
    print("Embedding shape:", embeddings.shape)

    # --------------------------------------------------------
    # Prepare ChromaDB data
    # --------------------------------------------------------

    ids = [
        str(chunk["chunk_number"])
        for chunk in chunks
    ]

    documents = [
        chunk["text"]
        for chunk in chunks
    ]

    metadatas = [
        {
            "chunk_number": chunk["chunk_number"],
            "page_number": chunk["page_number"]
        }
        for chunk in chunks
    ]

    # --------------------------------------------------------
    # Store vectors
    # --------------------------------------------------------

    collection.add(
        ids=ids,
        embeddings=embeddings.tolist(),
        documents=documents,
        metadatas=metadatas
    )

    print()
    print("=" * 50)
    print("EMBEDDING COMPLETE")
    print("=" * 50)

    print(
        "Stored chunks:",
        collection.count()
    )