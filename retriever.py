"""
retriever.py — Vector Store & Retriever Module for the GitHub Repository Summarizer.

This module handles stages 3-4 of the RAG pipeline:
3. EMBEDDING: Convert text chunks into numerical vectors (embeddings).
4. RETRIEVAL: Store those vectors in FAISS and retrieve the most relevant ones.

Think of it like this:
    Text chunks → Convert to numbers (embedding) → Store in FAISS → Search by similarity
"""

import os
import shutil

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

    We use MMR (Maximal Marginal Relevance): it picks chunks that are relevant
    AND different from each other, so one big file can't fill every slot.

    Args:
        vector_store: The FAISS vector store to search in.
        k:            Number of chunks to retrieve (default 8).

    Returns:
        A LangChain retriever instance.
    """
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": max(k * 4, 20)},
    )
    print(f"🔍 Retriever ready (will fetch top {k} chunks per query)")
    return retriever


# ─── Caching ───────────────────────────────────────────────────────────────────
#
# Layout: _vector_cache/<owner>__<repo>/<commit-sha>/
# Keying by commit means a new push to the repo builds a fresh index instead
# of silently answering from old code.

def _cache_path(repo_key: str, commit_sha: str) -> str:
    return os.path.join(VECTOR_STORE_CACHE_DIR, repo_key, commit_sha[:12])


def save_vector_store(vector_store: FAISS, repo_key: str, commit_sha: str):
    """
    Save a vector store to disk for later reuse, removing older commits' indexes.

    Args:
        vector_store: The FAISS vector store to save.
        repo_key:     "owner__repo" (from utils.get_repo_key).
        commit_sha:   The commit the index was built from.
    """
    save_path = _cache_path(repo_key, commit_sha)
    os.makedirs(save_path, exist_ok=True)
    vector_store.save_local(save_path)

    # Old commits' indexes will never be used again.
    repo_dir = os.path.dirname(save_path)
    for entry in os.listdir(repo_dir):
        old = os.path.join(repo_dir, entry)
        if old != save_path and os.path.isdir(old):
            shutil.rmtree(old, ignore_errors=True)
    print(f"💾 Vector store saved to: {save_path}")


def load_vector_store(repo_key: str, commit_sha: str, embeddings=None):
    """
    Load the saved vector store for this exact commit, if there is one.

    Args:
        repo_key:   "owner__repo".
        commit_sha: The commit the local clone is at.
        embeddings: Optional pre-loaded embedding model.

    Returns:
        A FAISS vector store, or None if no cache exists for this commit.
    """
    load_path = _cache_path(repo_key, commit_sha)
    if commit_sha == "unknown" or not os.path.exists(os.path.join(load_path, "index.faiss")):
        return None

    if embeddings is None:
        embeddings = get_embeddings()

    print(f"📂 Loading cached vector store from: {load_path}")
    # Safe here: we only ever load index files this app wrote itself.
    vector_store = FAISS.load_local(load_path, embeddings, allow_dangerous_deserialization=True)
    print("✅ Vector store loaded from cache")
    return vector_store
