import os
from pathlib import Path

from dotenv import load_dotenv
from ollama import chat as ollama_chat

from database import get_chunk_details_by_ids
from vector_store import search_similar_chunks

# Load environment variables from the project .env file
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


# --------------------------------------------------
# LLM CONFIGURATION: OLLAMA OR GROQ
# --------------------------------------------------

def generate_answer(prompt):
    """
    Generate an answer using the LLM provider
    selected in the .env file.

    Supported providers:
    1. ollama
    2. groq
    """

    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

    # LOCAL LLM: OLLAMA
    if provider == "ollama":

        model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

        response = ollama_chat(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response["message"]["content"]

    # EXTERNAL API LLM: GROQ
    elif provider == "groq":

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is missing from your .env file."
            )

        from groq import Groq

        model = os.getenv(
            "GROQ_MODEL",
            "llama-3.3-70b-versatile"
        )

        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content

    else:

        raise ValueError(
            f"Invalid LLM_PROVIDER: {provider}. "
            "Choose 'ollama' or 'groq' in your .env file."
        )


# --------------------------------------------------
# RAG QUESTION ANSWERING
# --------------------------------------------------

def ask_question(question):

    # STEP 1: Retrieve relevant chunk IDs from FAISS
    try:
        chunk_ids = search_similar_chunks(question, top_k=5)

    except FileNotFoundError:
        return (
            "No processed PDFs are available yet. ",
            "Please ask the administrator to upload and process PDFs first.",
            []
        )

    # Handle an empty FAISS index
    if not chunk_ids:
        return "No processed PDF chunks are available yet.", []

    # STEP 2: Retrieve chunk details from PostgreSQL
    results = get_chunk_details_by_ids(chunk_ids)

    if not results:
        return "No relevant information found in the PDFs.", []

    # STEP 3: Prepare context for the LLM
    context = ""

    for result in results:

        chunk_id, document_id, filename, page_number, chunk_text = result

        context += f"""
Source: {filename}
Page: {page_number}
Content: {chunk_text}

"""

    # STEP 4: Prepare the prompt
    prompt = f"""
You are a helpful and knowledgeable assistant.

Answer the user's question clearly, naturally, and directly.

Instructions:
- Use the retrieved document content as the primary reference.
- Do not explicitly mention that your answers are based only on PDFs.
- Do not explain the internal retrieval process.
- If the available information is insufficient, politely
  explain that more information is needed.
- Keep answers clear, relevant, and easy to understand.
- Mention relevant source documents at the end when applicable.

REFERENCE CONTENT:
{context}

QUESTION:
{question}

ANSWER:
"""

    # STEP 5: Generate answer using selected LLM
    answer = generate_answer(prompt)

    # STEP 6: Prepare source information for the UI
    sources = []

    for result in results:

        chunk_id, document_id, filename, page_number, chunk_text = result

        # Check whether this PDF page is already in sources
        existing_source = next(
            (
                source
                for source in sources
                if source["document_id"] == document_id
                and source["page"] == page_number
            ),
            None
        )

        if existing_source:

            existing_source["chunks"].append({
                "chunk_id": chunk_id,
                "text": chunk_text
            })

        else:

            sources.append({
                "document_id": document_id,
                "filename": filename,
                "page": page_number,
                "chunks": [
                    {
                        "chunk_id": chunk_id,
                        "text": chunk_text
                    }
                ]
            })

    # STEP 7: Return answer and source metadata
    return answer, sources
