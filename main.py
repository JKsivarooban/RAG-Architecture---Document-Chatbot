from ingest import load_pdf, create_chunks
from embedding import create_embeddings


PDF_PATH = "documents/sample.pdf"


# ============================================================
# 1. LOAD PDF
# ============================================================

pages = load_pdf(PDF_PATH)


# ============================================================
# 2. DOCUMENT STATISTICS
# ============================================================

total_characters = sum(
    len(page["text"])
    for page in pages
)


# ============================================================
# 3. CREATE CHUNKS
# ============================================================

chunks = create_chunks(
    pages,
    chunk_size=500,
    overlap=100
)


# ============================================================
# 4. DISPLAY INFORMATION
# ============================================================

print("=" * 50)
print("PDF RAG")
print("=" * 50)

print(
    f"Total pages      : {len(pages)}"
)

print(
    f"Total characters : {total_characters}"
)

print(
    f"Total chunks     : {len(chunks)}"
)


# ============================================================
# 5. CREATE EMBEDDINGS
# ============================================================

print()

create_embeddings(chunks)