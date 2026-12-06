
import os
import fitz
import streamlit as st

from dotenv import load_dotenv


from database import (
    create_tables,
    get_all_documents,
    get_all_chunks,
    delete_document,
    get_pdf
)

from document_ingestion import (
    ingest_multiple_pdfs,
    ingest_zip,
    ingest_folder,
    summarize_results
)

from pdf_processor import process_all_documents
from vector_store import build_vector_store
from rag import ask_question


# --------------------------------------------------
# INITIALIZATION
# --------------------------------------------------

st.set_page_config(
    page_title="PDF RAG Application",
    page_icon="📚",
    layout="wide"
)

load_dotenv()
create_tables()

st.title("📚 PDF RAG Application")
st.caption("AI-powered document question answering system")


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "role" not in st.session_state:
    st.session_state.role = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# LOGIN PAGE
# --------------------------------------------------

def login_page():

    st.header("Login")

    role = st.radio(
        "Select your dashboard",
        ["Admin", "User"],
        horizontal=True
    )

    with st.form("login_form"):

        username = st.text_input("Username")
        password = st.text_input(
            "Password",
            type="password"
        )

        submitted = st.form_submit_button("Login")

    if submitted:

        if role == "Admin":
            correct_username = os.getenv("ADMIN_USERNAME")
            correct_password = os.getenv("ADMIN_PASSWORD")

        else:
            correct_username = os.getenv("USER_USERNAME")
            correct_password = os.getenv("USER_PASSWORD")

        if not correct_username or not correct_password:
            st.error(
                "Login credentials are missing in the .env file."
            )

        elif (
            username == correct_username
            and password == correct_password
        ):

            st.session_state.authenticated = True
            st.session_state.role = role

            st.session_state.messages = []

            st.rerun()

        else:
            st.error("Invalid username or password.")


# --------------------------------------------------
# LOGOUT
# --------------------------------------------------

def logout():

    st.session_state.authenticated = False
    st.session_state.role = None
    st.session_state.messages = []

    st.rerun()


# --------------------------------------------------
# DISPLAY IMPORT RESULTS
# --------------------------------------------------

def display_import_results(results):

    summary = summarize_results(results)

    st.success(
        f"Uploaded: {summary['uploaded']} | "
        f"Duplicates: {summary['duplicates']} | "
        f"Failed: {summary['failed']}"
    )

    for result in results:

        if result["status"] == "uploaded":

            st.write(
                f"✅ {result['filename']} "
                f"(ID: {result['document_id']})"
            )

        elif result["status"] == "duplicate":

            st.warning(
                f"⚠️ {result['filename']}: "
                f"{result['message']}"
            )

        else:

            st.error(
                f"❌ {result['filename']}: "
                f"{result['message']}"
            )


# --------------------------------------------------
# PDF HIGHLIGHTING AND VIEWER
# --------------------------------------------------

def create_highlighted_pdf_page(pdf_bytes, page_number, chunks):
    """Render the requested PDF page and highlight retrieved chunk text."""
    import re

    # Normalize common PDF ligatures so extracted text can be compared.
    ligatures = str.maketrans({
        "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl",
        "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st",
        "\ufb06": "st"
    })

    def tokens_from_text(value):
        value = str(value).translate(ligatures).lower()
        # Join words split by a line-ending hyphen, e.g. "incorpo-\nrated".
        value = re.sub(r"-\s*\n\s*", "", value)
        return re.findall(r"\w+", value, flags=re.UNICODE)

    # RAG sources store chunks as dictionaries: {"chunk_id": ..., "text": ...}.
    if isinstance(chunks, str):
        chunk_items = [chunks]
    elif isinstance(chunks, dict):
        chunk_items = [chunks]
    elif isinstance(chunks, (list, tuple)):
        chunk_items = list(chunks)
    else:
        chunk_items = []

    chunk_texts = []
    for item in chunk_items:
        if isinstance(item, dict):
            text_value = item.get("text", "")
        else:
            text_value = item
        if text_value:
            chunk_texts.append(str(text_value))

    original_pdf = fitz.open(stream=pdf_bytes, filetype="pdf")

    try:
        page_index = int(page_number) - 1
        if page_index < 0 or page_index >= len(original_pdf):
            raise ValueError(f"Page {page_number} does not exist in this PDF.")

        page = original_pdf[page_index]
        pdf_words = page.get_text("words", sort=True)

        page_tokens = []
        page_rectangles = []
        for word_info in pdf_words:
            word_tokens = tokens_from_text(word_info[4])
            for token in word_tokens:
                page_tokens.append(token)
                page_rectangles.append(
                    fitz.Rect(word_info[0], word_info[1], word_info[2], word_info[3])
                )

        # Index every 4-word phrase on the selected page. This tolerates
        # differences in punctuation and line wrapping between PDF extractors.
        window_size = 4
        page_lookup = {}
        for start in range(len(page_tokens) - window_size + 1):
            phrase = tuple(page_tokens[start:start + window_size])
            page_lookup.setdefault(phrase, []).append(start)

        matched_positions = set()
        matched_passages = 0

        for chunk_text in chunk_texts:
            chunk_tokens = tokens_from_text(chunk_text)
            if len(chunk_tokens) < window_size:
                continue

            chunk_positions = set()
            for start in range(len(chunk_tokens) - window_size + 1):
                phrase = tuple(chunk_tokens[start:start + window_size])
                for page_start in page_lookup.get(phrase, []):
                    chunk_positions.update(
                        range(page_start, page_start + window_size)
                    )

            if chunk_positions:
                matched_positions.update(chunk_positions)
                matched_passages += 1

        # Merge adjacent word rectangles into line-level highlights for a
        # cleaner, readable yellow highlight instead of many tiny marks.
        if matched_positions:
            sorted_positions = sorted(matched_positions)
            groups = []
            current_group = [sorted_positions[0]]
            for position in sorted_positions[1:]:
                previous = current_group[-1]
                same_line = (
                    abs(page_rectangles[position].y0 - page_rectangles[previous].y0) < 3
                )
                if position == previous + 1 and same_line:
                    current_group.append(position)
                else:
                    groups.append(current_group)
                    current_group = [position]
            groups.append(current_group)

            for group in groups:
                rect = fitz.Rect(page_rectangles[group[0]])
                for position in group[1:]:
                    rect |= page_rectangles[position]
                annotation = page.add_highlight_annot(rect)
                annotation.update()

        pixmap = page.get_pixmap(
            matrix=fitz.Matrix(1.6, 1.6),
            alpha=False,
            annots=True
        )
        return pixmap.tobytes("png"), len(matched_positions), matched_passages

    finally:
        original_pdf.close()


# --------------------------------------------------
# DISPLAY PDF SOURCE
# --------------------------------------------------

@st.dialog("PDF Source Viewer", width="large")
def show_pdf_source(source):

    document_id = source.get("document_id")
    filename = source.get("filename", "PDF Document")
    page_number = source.get("page")
    chunks = source.get("chunks", [])

    st.subheader(filename)
    st.caption(f"Page {page_number}")

    if document_id is None or page_number is None:
        st.error("The source is missing its document ID or page number.")
        return

    pdf_bytes = get_pdf(document_id)
    if not pdf_bytes:
        st.error("Original PDF could not be retrieved from the database.")
        return

    try:
        with st.spinner("Opening the cited page..."):
            page_image, highlight_count, matched_passages = create_highlighted_pdf_page(
                pdf_bytes,
                page_number,
                chunks
            )

        # Show only the cited page and its yellow highlights. No debug text.
        st.image(page_image, use_container_width=True)

        if highlight_count == 0:
            st.caption("The cited page is shown. No matching text could be highlighted automatically.")

    except Exception as error:
        st.error(f"Unable to display the PDF page: {error}")


# --------------------------------------------------
# CLICKABLE SOURCE DISPLAY
# --------------------------------------------------

def display_clickable_sources(sources, key_prefix):

    if not sources:
        return

    st.caption(
        "Sources — click to open the original PDF page:"
    )

    for index, source in enumerate(sources):

        source_label = (
            f"📄 {source.get('filename', 'PDF Document')} "
            f"| Page {source.get('page', '?')}"
        )

        if st.button(
            source_label,
            key=f"{key_prefix}_{index}",
            use_container_width=True
        ):

            show_pdf_source(source)


# --------------------------------------------------
# ADMIN DASHBOARD
# --------------------------------------------------

def admin_dashboard():

    st.header("Admin Dashboard")

    st.write(
        "Upload and manage PDF documents "
        "for the RAG application."
    )

    st.divider()

    # OPTION 1: MULTIPLE PDF UPLOAD

    st.subheader("1. Upload Multiple PDFs")

    pdf_files = st.file_uploader(
        "Select PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="multiple_pdfs"
    )

    if st.button("Upload Selected PDFs"):

        if pdf_files:

            results = ingest_multiple_pdfs(pdf_files)
            display_import_results(results)

        else:
            st.warning("Please select PDF files.")

    st.divider()

    # OPTION 2: ZIP UPLOAD

    st.subheader("2. Upload ZIP File")

    zip_file = st.file_uploader(
        "Select a ZIP containing PDFs",
        type=["zip"],
        accept_multiple_files=False,
        key="zip_upload"
    )

    if st.button("Import ZIP"):

        if zip_file:

            try:
                results = ingest_zip(zip_file)
                display_import_results(results)

            except Exception as error:
                st.error(f"ZIP import failed: {error}")

        else:
            st.warning("Please select a ZIP file.")

    st.divider()

    # OPTION 3: FOLDER UPLOAD

    st.subheader("3. Upload a Folder")

    folder_files = st.file_uploader(
        "Select a folder containing PDFs",
        type=["pdf"],
        accept_multiple_files="directory",
        key="folder_upload"
    )

    if st.button("Import Folder"):

        if folder_files:

            results = ingest_folder(folder_files)
            display_import_results(results)

        else:
            st.warning("Please select a folder.")

    st.divider()

    # PROCESS DOCUMENTS

    st.subheader("4. Process Documents and Build Index")

    st.write(
        "Extract PDF text, create chunks, generate embeddings "
        "and update the FAISS index."
    )

    if st.button("Process All PDFs and Update Index"):

        documents = get_all_documents()

        try:

            with st.spinner("Processing pending documents..."):

                processing_results = process_all_documents(documents)

                for result in processing_results:

                    if result["status"] == "Processed":

                        st.success(
                            f"{result['filename']}: "
                            f"{result['chunks']} chunks created."
                        )

                    else:

                        st.error(
                            f"{result['filename']}: "
                            f"{result['error']}"
                        )

                # Rebuild index using all available chunks
                chunks = get_all_chunks()

                if chunks:

                    build_vector_store()

                    st.success(
                        f"FAISS index updated with "
                        f"{len(chunks)} chunks."
                    )

                else:

                    st.warning("No processed chunks available.")

        except Exception as error:

            st.error(f"Processing failed: {error}")

    st.divider()

    # DOCUMENT MANAGEMENT

    st.subheader("5. Manage Stored Documents")

    documents = get_all_documents()

    if documents:

        for doc in documents:

            document_id = doc[0]
            filename = doc[1]
            uploaded_at = doc[2]
            status = doc[3]

            with st.expander(filename):

                st.write(f"Document ID: {document_id}")
                st.write(f"Uploaded: {uploaded_at}")
                st.write(f"Status: {status}")

                if st.button(
                    f"Delete {filename}",
                    key=f"delete_{document_id}"
                ):

                    if delete_document(document_id):

                        remaining_chunks = get_all_chunks()

                        # Rebuild or remove the old index
                        if remaining_chunks:

                            build_vector_store()

                        else:

                            from vector_store import (
                                INDEX_PATH,
                                MAPPING_PATH
                            )

                            for path in (
                                INDEX_PATH,
                                MAPPING_PATH
                            ):

                                if os.path.exists(path):
                                    os.remove(path)

                        st.success("Document deleted successfully.")
                        st.rerun()

    else:

        st.info("No documents uploaded yet.")


# --------------------------------------------------
# USER DASHBOARD
# --------------------------------------------------

def user_dashboard():

    st.header("User Dashboard")

    st.write(
        "Ask questions based on the PDFs stored "
        "by the administrator."
    )

    st.divider()

    # DISPLAY CHAT HISTORY WITH CLICKABLE SOURCES

    for message_index, message in enumerate(
        st.session_state.messages
    ):

        with st.chat_message(message["role"]):

            st.write(message["content"])

            if message.get("sources"):

                display_clickable_sources(
                    message["sources"],
                    f"history_{message_index}"
                )

    # QUESTION INPUT

    question = st.chat_input(
        "Ask something about the uploaded PDFs..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Searching documents and generating answer..."
                ):

                    answer, sources = ask_question(question)

                st.write(answer)

                # Display clickable sources for the new answer

                if sources:

                    display_clickable_sources(
                        sources,
                        f"current_{len(st.session_state.messages)}"
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:

                st.error(
                    f"Unable to generate answer: {error}"
                )


# --------------------------------------------------
# APPLICATION NAVIGATION
# --------------------------------------------------

if not st.session_state.authenticated:

    login_page()

else:

    st.sidebar.title("Navigation")

    st.sidebar.write(
        f"Logged in as: **{st.session_state.role}**"
    )

    if st.sidebar.button("Logout"):
        logout()

    if st.session_state.role == "Admin":

        admin_dashboard()

    elif st.session_state.role == "User":

        user_dashboard()
