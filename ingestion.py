"""
ingestion.py — Data Ingestion Module for the GitHub Repository Summarizer.

This module handles the first two stages of the RAG pipeline:
1. DATA INGESTION: Clone a GitHub repo and read its files into LangChain Documents.
2. CHUNKING: Split those documents into smaller pieces so the LLM can process them.

Think of it like this:
    GitHub Repo → Clone locally → Read each file → Break into chunks → Ready for embedding
"""

import os

from git import Repo, GitCommandError  # GitPython — for cloning repos
from langchain_core.documents import Document  # LangChain's document format
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils import SKIP_DIRS, get_clone_url, get_repo_key, list_repo_files


# ─── Configuration ────────────────────────────────────────────────────────────

# File extensions we know how to read (text-based source code & docs)
SUPPORTED_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs",  # Python, JavaScript, TypeScript
    ".java", ".c", ".cpp", ".h", ".hpp",       # Java, C, C++
    ".go", ".rs", ".rb", ".php", ".swift",     # Go, Rust, Ruby, PHP, Swift
    ".kt", ".scala", ".cs", ".dart", ".vue", ".svelte",
    ".html", ".css", ".scss", ".sass",         # Web
    ".md", ".txt", ".rst",                     # Documentation
    ".json", ".yaml", ".yml", ".toml",         # Config files
    ".xml", ".ini", ".cfg", ".conf",           # More config files
    ".sh", ".bash", ".zsh", ".bat", ".ps1",    # Shell scripts
    ".sql",                                    # Database
    ".dockerfile",                             # Docker
    ".ipynb",                                  # Notebooks
}

# Files that have no (useful) extension but are worth reading.
SPECIAL_FILENAMES = {
    "makefile", "dockerfile", "procfile", "gemfile", "rakefile",
    "vagrantfile", "jenkinsfile", ".env.example", ".gitignore", ".dockerignore",
}

# Lock files are huge and machine-generated: they only add noise to retrieval.
SKIP_FILENAMES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "cargo.lock", "composer.lock", "gemfile.lock", "uv.lock",
}

# Maximum file size to read (500KB) — skip huge generated files
MAX_FILE_SIZE = 500 * 1024


# ─── Repo Cloning ─────────────────────────────────────────────────────────────

def clone_repo(url: str, cache_dir: str = "_repos_cache", refresh: bool = True) -> str:
    """
    Clone a GitHub repository to a local directory.

    If the repo was cloned before, the cached copy is reused. With refresh=True
    it is first updated to the latest commit, so new pushes are picked up.

    Args:
        url:       The GitHub repository URL (e.g., "https://github.com/user/repo").
        cache_dir: Directory to cache cloned repos in.
        refresh:   Pull the latest commit into a cached clone.

    Returns:
        The local path to the cloned repository.
    """
    dest = os.path.join(cache_dir, get_repo_key(url))

    # If already cloned, update it (if asked) and return the cached path
    if os.path.isdir(os.path.join(dest, ".git")):
        if refresh:
            try:
                repo = Repo(dest)
                repo.remotes.origin.fetch(depth=1)
                repo.git.reset("--hard", "FETCH_HEAD")
                print(f"🔄 Updated cached repo: {dest}")
            except GitCommandError as e:
                # Offline or the remote is gone: keep working with what we have.
                print(f"⚠️ Could not refresh {dest}, using cached copy ({e.status})")
        else:
            print(f"✅ Using cached repo: {dest}")
        return dest

    os.makedirs(cache_dir, exist_ok=True)

    # Clone the repo (shallow clone — just the latest commit, much faster)
    print(f"📥 Cloning {url} ...")
    try:
        Repo.clone_from(get_clone_url(url), dest, depth=1)
    except GitCommandError as e:
        raise RuntimeError(
            "Could not clone the repository. Check that the URL is correct and "
            "that the repository is public."
        ) from e
    print(f"✅ Cloned to: {dest}")

    return dest


def get_commit_sha(repo_path: str) -> str:
    """Return the commit the local clone is at (used to key the vector cache)."""
    try:
        return Repo(repo_path).head.commit.hexsha
    except Exception:
        return "unknown"


# ─── Document Loading ──────────────────────────────────────────────────────────

def is_text_file(filename: str) -> bool:
    """True if this file is source code or docs we can read as text."""
    name = filename.lower()
    if name in SKIP_FILENAMES or name.endswith(".min.js") or name.endswith(".min.css"):
        return False
    if name in SPECIAL_FILENAMES:
        return True
    return os.path.splitext(name)[1] in SUPPORTED_EXTENSIONS


def _read_notebook(raw: str) -> str:
    """Keep only the code and markdown cells of a Jupyter notebook (drop outputs)."""
    import json

    try:
        nb = json.loads(raw)
    except ValueError:
        return ""
    cells = []
    for cell in nb.get("cells", []):
        src = cell.get("source", "")
        src = "".join(src) if isinstance(src, list) else src
        if src.strip():
            cells.append(f"# [{cell.get('cell_type', 'cell')}]\n{src}")
    return "\n\n".join(cells)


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
    file_list = list_repo_files(repo_path)

    for relative_path in file_list:
        filename = os.path.basename(relative_path)
        if not is_text_file(filename):
            continue

        filepath = os.path.join(repo_path, relative_path)

        # Skip files that are too large
        try:
            if os.path.getsize(filepath) > MAX_FILE_SIZE:
                continue
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except OSError:
            continue  # Skip files we can't read

        ext = os.path.splitext(filename)[1].lower()
        if ext == ".ipynb":
            content = _read_notebook(content)

        # Skip empty files
        if not content.strip():
            continue

        # Create a LangChain Document with metadata
        documents.append(Document(
            page_content=f"File: {relative_path}\n\n{content}",
            metadata={
                "source": relative_path,
                "filename": filename,
                "extension": ext,
            },
        ))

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

    Each chunk keeps a "File: <path>" header so the LLM (and the sources list
    in the UI) always knows where a piece of code came from.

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
        separators=["\nclass ", "\ndef ", "\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_documents(documents)
    for chunk in chunks:
        header = f"File: {chunk.metadata['source']}"
        if not chunk.page_content.startswith(header):
            chunk.page_content = f"{header}\n\n{chunk.page_content}"
    print(f"🔪 Split into {len(chunks)} chunks (chunk_size={chunk_size}, overlap={chunk_overlap})")
    return chunks
