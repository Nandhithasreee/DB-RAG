# PDF RAG Application

An AI-powered PDF question-answering application using Retrieval-Augmented Generation (RAG).

The application allows administrators to upload PDF documents, extract text, generate chunks and embeddings, and build a FAISS vector index. Users can ask questions and receive answers based on the uploaded documents, with clickable PDF sources and page references.

## Features

- Admin and User dashboards
- Multiple PDF upload
- ZIP and folder upload
- PostgreSQL document and chunk storage
- PDF text extraction and chunking
- Sentence Transformers embeddings
- FAISS similarity search
- Local LLM support using Ollama
- External LLM support using Groq API
- PDF source viewing and text highlighting
- Clickable source references with page numbers

## Technology Stack

- Python
- Streamlit
- PostgreSQL
- PyPDF
- Sentence Transformers
- FAISS
- Ollama
- Groq API
- PyMuPDF

## Requirements

Install the following separately before running the application:

1. Python 3.11
2. PostgreSQL
3. Ollama (if using a local LLM)

Git is required to clone the repository.

## 1. Clone the Repository

```bash
git clone GITHUB_REPOSITORY_URL
cd PDF-DB_RAG
```



## 2. Create a Python Virtual Environment

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

## 3. Install Python Dependencies

Run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Configure Environment Variables

Copy `.env.example` and create a file named `.env`.

Update the PostgreSQL connection details, login credentials and LLM configuration.

Never share or upload your actual `.env` file.

## 5. Configure PostgreSQL

Install and start PostgreSQL.

Create an empty database named:

```sql
CREATE DATABASE rag_database;
```

Make sure the PostgreSQL details in `.env` match your configuration.

The application automatically creates the required tables and indexes when it starts.

## 6. Configure the LLM

### Option A: Local LLM using Ollama

Install Ollama and download the model:

```bash
ollama pull llama3.2:3b
```

Configure `.env`:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2:3b
```

Make sure the Ollama service is running.

### Option B: Groq API

Obtain a Groq API key and add it to `.env`:

```dotenv
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile
```

## 7. Run the Application

Activate the virtual environment and execute:

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 8. Upload and Process PDFs

1. Log in using the configured administrator credentials.
2. Upload PDF files, a ZIP archive or a folder.
3. Click **Process All PDFs and Update Index**.
4. The application extracts text and creates chunks.
5. Sentence Transformers generates embeddings.
6. FAISS builds the vector index.
7. Users can now ask questions based on the processed PDFs.

## Project Data

Each installation uses its own PostgreSQL database and FAISS index.

PDF files and extracted chunks are stored in PostgreSQL. The FAISS index and its ID mapping are generated locally when documents are processed.

The repository does not include personal PDF collections, database contents, passwords, API keys or generated FAISS indexes.

## Notes

- Python dependencies are installed using `requirements.txt`.
- PostgreSQL and Ollama must be installed separately.
- The Sentence Transformers model may download automatically the first time it is used.
- An internet connection may be needed for package installation, model downloads and Groq API access.