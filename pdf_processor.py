
from io import BytesIO
from pypdf import PdfReader

from database import (
    get_pdf,
    save_chunks,
    update_status
)

# Split text into smaller overlapping chunks
def split_text(text, chunk_size=1000, overlap=150):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks

# Process one PDF document
def process_document(document_id):

    try:

        update_status(document_id, "Processing")

        # Retrieve original PDF from SQLite
        pdf_data = get_pdf(document_id)

        if not pdf_data:
            raise ValueError("PDF not found in database.")

        reader = PdfReader(BytesIO(pdf_data))

        all_chunks = []

        # Extract text page by page
        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            text = page.extract_text() or ""

            page_chunks = split_text(text)

            for chunk in page_chunks:

                all_chunks.append({
                    "page_number": page_number,
                    "text": chunk
                })

        if not all_chunks:

            raise ValueError(
                "No extractable text found. "
                "This may be a scanned PDF."
            )

        # Save extracted chunks in SQLite
        save_chunks(document_id, all_chunks)

        return len(all_chunks)

    except Exception:

        update_status(document_id, "Failed")

        raise

# Process all pending PDFs
def process_all_documents(documents):

    results = []

    for document in documents:

        document_id = document[0]
        filename = document[1]
        status = document[3]

        if status not in ("Uploaded", "Failed"):
            continue

        try:

            total_chunks = process_document(document_id)

            results.append({
                "filename": filename,
                "status": "Processed",
                "chunks": total_chunks
            })

        except Exception as error:

            results.append({
                "filename": filename,
                "status": "Failed",
                "error": str(error)
            })

    return results