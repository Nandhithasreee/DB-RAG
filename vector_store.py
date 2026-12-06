import os
import json
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from database import get_all_chunks


# Embedding model
MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)


# FAISS storage paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INDEX_PATH = os.path.join(BASE_DIR, "faiss_index", "index.faiss")
MAPPING_PATH = os.path.join(BASE_DIR, "faiss_index", "id_mapping.json")


# Step 1: Create embeddings and build FAISS index
def build_vector_store():

    chunks = get_all_chunks()

    if not chunks:
        raise ValueError("No chunks found in database.")

    chunk_ids = [row[0] for row in chunks]
    chunk_texts = [row[3] for row in chunks]

    embeddings = model.encode(
        chunk_texts, normalize_embeddings=True, show_progress_bar=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)

    faiss.write_index(index, INDEX_PATH)

    with open(MAPPING_PATH, "w", encoding="utf-8") as file:
        json.dump(chunk_ids, file)

    return len(chunk_ids)


# Step 2: Load the saved FAISS index
def load_vector_store():

    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError("FAISS index not found. Build it first.")

    if not os.path.exists(MAPPING_PATH):
        raise FileNotFoundError("FAISS ID mapping not found.")

    index = faiss.read_index(INDEX_PATH)

    with open(MAPPING_PATH, "r", encoding="utf-8") as file:
        chunk_ids = json.load(file)

    if index.ntotal != len(chunk_ids):
        raise ValueError("FAISS index and ID mapping do not match.")

    return index, chunk_ids


# Step 3: Search for relevant chunks
def search_similar_chunks(question, top_k=5):

    index, chunk_ids = load_vector_store()

    # Handle an empty FAISS index
    if index.ntotal == 0:
        return []

    question_embedding = model.encode([question], normalize_embeddings=True)

    question_embedding = np.asarray(question_embedding, dtype="float32")

    # Avoid searching for more results than available
    top_k = min(top_k, index.ntotal)

    scores, positions = index.search(question_embedding, top_k)

    matched_chunk_ids = []

    for position in positions[0]:
        if position != -1:
            matched_chunk_ids.append(chunk_ids[position])

    return matched_chunk_ids
