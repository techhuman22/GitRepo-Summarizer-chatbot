"""
retriever.py — Vector Store & Retriever Module for the GitHub Repository Summarizer.

This module handles stages 3-4 of the RAG pipeline:
3. EMBEDDING: Convert text chunks into numerical vectors (embeddings).
4. RETRIEVAL: Store those vectors in FAISS and retrieve the most relevant ones.

Think of it like this:
    Text chunks → Convert to numbers (embedding) → Store in FAISS → Search by similarity
"""

import os

from langchain_huggingface import HuggingFaceEmbeddings  # Free, local embeddings
from langchain_community.vectorstores import FAISS        # Fast vector search


# ─── Configuration ─────────────────────────────────────────────────────────────

# The embedding model to use — runs locally, no API key needed!
# "all-MiniLM-L6-v2" is a small, fast, and accurate model (only ~80MB)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Directory to cache vector stores so we don't have to re-embed every time
VECTOR_STORE_CACHE_DIR = "_vector_cache"


# ─── Embedding & Vector Store ─────────────────────────────────────────────────

def get_embeddings():
    """
    Create and return the HuggingFace embedding model.

    This model converts text into a list of numbers (a vector).
    Similar text → similar vectors → we can search by similarity!

    The first time this runs, it downloads the model (~80MB).
    After that, it uses the cached version.

    Returns:
        A HuggingFaceEmbeddings instance.
    """
    print("🧠 Loading embedding model (this may take a moment the first time)...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},  # Use CPU (works everywhere)
        encode_kwargs={"normalize_embeddings": True},  # Normalize for better similarity
    )
    print("✅ Embedding model ready")
    return embeddings


def build_vector_store(chunks: list, embeddings=None) -> FAISS:
    """
    Build a FAISS vector store from document chunks.

    What happens here:
    1. Each chunk's text is converted into a vector (list of numbers).
    2. All vectors are stored in a FAISS index.
    3. Now we can quickly find chunks that are similar to a query!

    Args:
        chunks:     List of LangChain Document chunks (from ingestion.py).
        embeddings: Optional pre-loaded embedding model.

    Returns:
        A FAISS vector store instance.
    """
    if embeddings is None:
        embeddings = get_embeddings()

    print(f"📊 Building vector store from {len(chunks)} chunks...")
    vector_store = FAISS.from_documents(chunks, embeddings)
    print("✅ Vector store built successfully")

    return vector_store


def get_retriever(vector_store: FAISS, k: int = 8):
    """
    Create a retriever from the vector store.

    A retriever takes a question/query and returns the K most relevant
    chunks from the vector store. These chunks are then sent to the LLM
    to generate an answer.

    Args:
        vector_store: The FAISS vector store to search in.
        k:            Number of chunks to retrieve (default 8).

    Returns:
        A LangChain retriever instance.
    """
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
    print(f"🔍 Retriever ready (will fetch top {k} chunks per query)")
    return retriever


# ─── Caching ───────────────────────────────────────────────────────────────────

def save_vector_store(vector_store: FAISS, repo_name: str):
    """
    Save a vector store to disk for later reuse.

    This avoids re-computing embeddings when analyzing the same repo again.

    Args:
        vector_store: The FAISS vector store to save.
        repo_name:    Name of the repo (used as folder name).
    """
    save_path = os.path.join(VECTOR_STORE_CACHE_DIR, repo_name)
    os.makedirs(save_path, exist_ok=True)
    vector_store.save_local(save_path)
    print(f"💾 Vector store saved to: {save_path}")


def load_vector_store(repo_name: str, embeddings=None):
    """
    Load a previously saved vector store from disk.

    Args:
        repo_name:  Name of the repo to load.
        embeddings: Optional pre-loaded embedding model.

    Returns:
        A FAISS vector store, or None if no cache exists.
    """
    load_path = os.path.join(VECTOR_STORE_CACHE_DIR, repo_name)

    if not os.path.exists(load_path):
        return None

    if embeddings is None:
        embeddings = get_embeddings()

    print(f"📂 Loading cached vector store from: {load_path}")
    vector_store = FAISS.load_local(load_path, embeddings, allow_dangerous_deserialization=True)
    print("✅ Vector store loaded from cache")
    return vector_store
