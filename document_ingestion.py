
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile, BadZipFile

from pypdf import PdfReader

from database import save_pdf

# ZIP safety limits
MAX_PDF_SIZE = 2000 * 1024 * 1024       # 100 MB per PDF
MAX_ZIP_SIZE = 2000 * 1024 * 1024       # 500 MB total uncompressed content

# Check whether uploaded content is a valid PDF
def validate_pdf(pdf_data):

    if not pdf_data:
        raise ValueError("The file is empty.")

    if len(pdf_data) > MAX_PDF_SIZE:
        raise ValueError("PDF exceeds the 100 MB size limit.")

    # PDF signature should occur near the beginning
    if b"%PDF-" not in pdf_data[:1024]:
        raise ValueError("Invalid PDF file.")

    try:
        reader = PdfReader(BytesIO(pdf_data), strict=False)

        if len(reader.pages) == 0:
            raise ValueError("PDF contains no pages.")

    except Exception as error:
        raise ValueError(f"Unable to read PDF: {error}")

    return True

# Common function to save any PDF into SQLite
def ingest_pdf(filename, pdf_data, source_path=None):

    try:
        validate_pdf(pdf_data)

        document_id = save_pdf(
            filename=filename,
            pdf_data=pdf_data,
            source_path=source_path
        )

        return {
            "status": "uploaded",
            "filename": filename,
            "document_id": document_id,
            "message": "PDF uploaded successfully."
        }

    except ValueError as error:

        message = str(error)

        if message.startswith("Duplicate PDF"):
            return {
                "status": "duplicate",
                "filename": filename,
                "message": message
            }

        return {
            "status": "failed",
            "filename": filename,
            "message": message
        }

    except Exception as error:

        return {
            "status": "failed",
            "filename": filename,
            "message": str(error)
        }

# Read uploaded file contents
def get_file_bytes(uploaded_file):

    if isinstance(uploaded_file, bytes):
        return uploaded_file

    return uploaded_file.getvalue()

# Option 1: Upload multiple PDF files
def ingest_multiple_pdfs(uploaded_files):

    results = []

    for uploaded_file in uploaded_files:

        filename = uploaded_file.name
        pdf_data = get_file_bytes(uploaded_file)

        result = ingest_pdf(
            filename=PurePosixPath(
                filename.replace("\\", "/")
            ).name,
            pdf_data=pdf_data,
            source_path=filename
        )

        results.append(result)

    return results

# Option 2: Upload a ZIP containing PDFs
def ingest_zip(uploaded_zip):

    results = []

    zip_data = get_file_bytes(uploaded_zip)

    try:

        with ZipFile(BytesIO(zip_data), "r") as archive:

            total_size = sum(
                info.file_size
                for info in archive.infolist()
                if not info.is_dir()
            )

            if total_size > MAX_ZIP_SIZE:
                raise ValueError(
                    "ZIP contents exceed the 500 MB extraction limit."
                )

            for info in archive.infolist():

                if info.is_dir():
                    continue

                # Normalize paths and prevent unsafe path handling
                relative_path = info.filename.replace("\\", "/")
                path = PurePosixPath(relative_path)

                if path.is_absolute() or ".." in path.parts:
                    continue

                if path.suffix.lower() != ".pdf":
                    continue

                if info.file_size > MAX_PDF_SIZE:
                    results.append({
                        "status": "failed",
                        "filename": path.name,
                        "message": "PDF exceeds the 100 MB size limit."
                    })
                    continue

                try:

                    pdf_data = archive.read(info)

                    result = ingest_pdf(
                        filename=path.name,
                        pdf_data=pdf_data,
                        source_path=relative_path
                    )

                    results.append(result)

                except Exception as error:

                    results.append({
                        "status": "failed",
                        "filename": path.name,
                        "message": str(error)
                    })

    except BadZipFile:

        raise ValueError("The uploaded file is not a valid ZIP archive.")

    return results

# Option 3: Upload a folder containing PDFs
# Streamlit supplies files with their relative folder paths.
def ingest_folder(uploaded_files):

    results = []

    for uploaded_file in uploaded_files:

        relative_path = uploaded_file.name.replace("\\", "/")
        path = PurePosixPath(relative_path)

        if path.is_absolute() or ".." in path.parts:
            continue

        if path.suffix.lower() != ".pdf":
            continue

        pdf_data = get_file_bytes(uploaded_file)

        result = ingest_pdf(
            filename=path.name,
            pdf_data=pdf_data,
            source_path=relative_path
        )

        results.append(result)

    return results

# Generate a summary of import results
def summarize_results(results):

    uploaded = sum(
        result["status"] == "uploaded"
        for result in results
    )

    duplicates = sum(
        result["status"] == "duplicate"
        for result in results
    )

    failed = sum(
        result["status"] == "failed"
        for result in results
    )

    return {
        "uploaded": uploaded,
        "duplicates": duplicates,
        "failed": failed,
        "total": len(results)
    }