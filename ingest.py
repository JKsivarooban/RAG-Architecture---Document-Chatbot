import pymupdf


def load_pdf(pdf_path):
    """
    Extract text from every page of the PDF.
    """

    document = pymupdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text().strip()

        # Ignore pages with no extractable text
        if not text:
            continue

        pages.append({
            "page_number": page_number,
            "text": text
        })

    document.close()

    return pages


def create_chunks(pages, chunk_size=500, overlap=100):
    """
    Split page text into overlapping chunks.

    Example:
        chunk_size = 500
        overlap = 100

        Chunk 1: 0   - 500
        Chunk 2: 400 - 900
        Chunk 3: 800 - 1300
    """

    if overlap >= chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    chunks = []

    chunk_number = 1

    for page in pages:

        text = page["text"]
        page_number = page["page_number"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({
                    "chunk_number": chunk_number,
                    "page_number": page_number,
                    "text": chunk_text
                })

                chunk_number += 1

            start += chunk_size - overlap

    return chunks