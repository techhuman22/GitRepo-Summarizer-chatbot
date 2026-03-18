"""
ingestion.py — Data Ingestion Module for the GitHub Repository Summarizer.

This module handles the first two stages of the RAG pipeline:
1. DATA INGESTION: Clone a GitHub repo and read its files into LangChain Documents.
2. CHUNKING: Split those documents into smaller pieces so the LLM can process them.

Think of it like this:
    GitHub Repo → Clone locally → Read each file → Break into chunks → Ready for embedding
"""

import os
import shutil
import tempfile

from git import Repo  # GitPython — for cloning repos
from langchain_core.documents import Document  # LangChain's document format
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ─── Configuration ────────────────────────────────────────────────────────────

# File extensions we know how to read (text-based source code & docs)
SUPPORTED_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx",       # Python, JavaScript, TypeScript
    ".java", ".c", ".cpp", ".h", ".hpp",       # Java, C, C++
    ".go", ".rs", ".rb", ".php", ".swift",     # Go, Rust, Ruby, PHP, Swift
    ".kt", ".scala", ".cs",                    # Kotlin, Scala, C#
    ".html", ".css", ".scss", ".sass",         # Web
    ".md", ".txt", ".rst",                     # Documentation
    ".json", ".yaml", ".yml", ".toml",         # Config files
    ".xml", ".ini", ".cfg", ".conf",           # More config files
    ".sh", ".bash", ".zsh", ".bat", ".ps1",   # Shell scripts
    ".sql",                                     # Database
    ".dockerfile",                              # Docker
    ".env.example",                             # Environment config
    ".gitignore", ".dockerignore",             # Ignore files
}

# Directories to skip (not useful for understanding the codebase)
SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv", "env",
    "dist", "build", ".next", ".cache", ".tox", ".eggs",
    ".mypy_cache", ".pytest_cache", ".idea", ".vscode",
    "vendor", "target", "bin", "obj",
}

# Maximum file size to read (500KB) — skip huge generated files
MAX_FILE_SIZE = 500 * 1024


# ─── Repo Cloning ─────────────────────────────────────────────────────────────

def clone_repo(url: str, cache_dir: str = "_repos_cache") -> str:
    """
    Clone a GitHub repository to a local directory.

    If the repo was already cloned before (cached), it returns the cached path
    instead of re-cloning. This saves time when re-analyzing the same repo.

    Args:
        url:       The GitHub repository URL (e.g., "https://github.com/user/repo").
        cache_dir: Directory to cache cloned repos in.

    Returns:
        The local path to the cloned repository.
    """
    from utils import get_repo_name

    repo_name = get_repo_name(url)
    dest = os.path.join(cache_dir, repo_name)

    # If already cloned, return the cached path
    if os.path.exists(dest) and os.path.isdir(os.path.join(dest, ".git")):
        print(f"✅ Using cached repo: {dest}")
        return dest

    # Create cache directory if it doesn't exist
    os.makedirs(cache_dir, exist_ok=True)

    # Clone the repo (shallow clone — just the latest commit, much faster)
    print(f"📥 Cloning {url} ...")
    Repo.clone_from(url, dest, depth=1)
    print(f"✅ Cloned to: {dest}")

    return dest


# ─── Document Loading ──────────────────────────────────────────────────────────

def load_repo_documents(repo_path: str) -> list[Document]:
    """
    Walk through a cloned repo and load all supported text files as Documents.

    Each Document contains:
    - page_content: The file's text content
    - metadata: Info like filename, path, and extension

    Args:
        repo_path: Path to the cloned repository.

    Returns:
        A list of LangChain Document objects.
    """
    documents = []
    file_list = []  # Track all files for the "important files" feature

    for root, dirs, files in os.walk(repo_path):
        # Skip directories we don't care about (modifies dirs in-place)
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]

        for filename in files:
            filepath = os.path.join(root, filename)
            relative_path = os.path.relpath(filepath, repo_path)
            file_list.append(relative_path)

            # Get file extension
            _, ext = os.path.splitext(filename)
            ext = ext.lower()

            # Check some special files without extensions (Makefile, Dockerfile, etc.)
            basename_lower = filename.lower()
            is_special = basename_lower in {
                "makefile", "dockerfile", "procfile", "gemfile",
                "rakefile", "vagrantfile", "jenkinsfile",
            }

            # Skip files we can't/shouldn't read
            if ext not in SUPPORTED_EXTENSIONS and not is_special:
                continue

            # Skip files that are too large
            try:
                if os.path.getsize(filepath) > MAX_FILE_SIZE:
                    continue
            except OSError:
                continue

            # Read the file content
            try:
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue  # Skip files we can't read

            # Skip empty files
            if not content.strip():
                continue

            # Create a LangChain Document with metadata
            doc = Document(
                page_content=f"File: {relative_path}\n\n{content}",
                metadata={
                    "source": relative_path,
                    "filename": filename,
                    "extension": ext,
                }
            )
            documents.append(doc)

    print(f"📄 Loaded {len(documents)} documents from {len(file_list)} total files")
    return documents


# ─── Chunking ──────────────────────────────────────────────────────────────────

def chunk_documents(documents: list[Document], chunk_size: int = 1500, chunk_overlap: int = 200) -> list[Document]:
    """
    Split documents into smaller chunks for the RAG pipeline.

    WHY do we chunk?
    - LLMs have a limited context window (how much text they can read at once).
    - Smaller chunks = more precise retrieval of relevant information.
    - Overlap ensures we don't lose context at chunk boundaries.

    Args:
        documents:     List of LangChain Documents to split.
        chunk_size:    Maximum number of characters per chunk (default 1500).
        chunk_overlap: Number of overlapping characters between chunks (default 200).

    Returns:
        A list of smaller Document chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        # Split on these separators in order of preference
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_documents(documents)
    print(f"🔪 Split into {len(chunks)} chunks (chunk_size={chunk_size}, overlap={chunk_overlap})")
    return chunks
