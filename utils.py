"""
utils.py — Helper functions for the GitHub Repository Summarizer.

This module provides utility functions that are used across the project:
- Parsing GitHub URLs (owner, repo name, cache key, clone URL)
- Walking a repository while skipping junk folders
- Generating a text-based directory tree
- Highlighting important files in a repository
- Building a module dependency diagram (Mermaid.js) from real imports
- Cleaning up Mermaid code returned by the LLM
"""

import ast
import os
import re

# Directories that are never useful for understanding a project.
SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv", "env", ".env",
    "dist", "build", ".next", ".cache", ".tox", ".eggs",
    ".mypy_cache", ".pytest_cache", ".idea", ".vscode",
    "vendor", "target", "bin", "obj", "coverage", ".turbo",
}


# ─── GitHub URL Parsing ───────────────────────────────────────────────────────

_GITHUB_URL_RE = re.compile(
    r"""^(?:
        (?:https?://)?(?:www\.)?github\.com/   # https://github.com/owner/repo
      | git@github\.com:                       # git@github.com:owner/repo.git
    )?
    (?P<owner>[A-Za-z0-9-]+)/(?P<repo>[A-Za-z0-9_.-]+?)
    (?:\.git)?(?:/.*)?/?$""",
    re.VERBOSE,
)


def parse_github_url(url: str) -> tuple[str, str]:
    """
    Split a GitHub URL into (owner, repo).

    Accepts the common forms people paste:
        https://github.com/user/my-project
        https://github.com/user/my-project.git
        https://github.com/user/my-project/tree/main/src
        github.com/user/my-project
        git@github.com:user/my-project.git
        user/my-project

    Raises:
        ValueError: If the text is not a GitHub repository URL.
    """
    text = (url or "").strip()
    match = _GITHUB_URL_RE.match(text)
    if not match:
        raise ValueError(
            f"'{url}' is not a GitHub repository URL. "
            "Use the form https://github.com/owner/repo"
        )
    return match.group("owner"), match.group("repo")


def get_repo_name(url: str) -> str:
    """
    Extract the repository name from a GitHub URL.

    Example:
        get_repo_name("https://github.com/user/my-project") → "my-project"
        get_repo_name("https://github.com/user/digit.git")  → "digit"
    """
    return parse_github_url(url)[1]


def get_repo_key(url: str) -> str:
    """
    A unique, filesystem-safe cache key for a repository: "owner__repo".

    Using the owner too means user-a/app and user-b/app don't share a cache.
    """
    owner, repo = parse_github_url(url)
    return f"{owner}__{repo}"


def get_clone_url(url: str) -> str:
    """Normalise any accepted URL form to https://github.com/owner/repo.git."""
    owner, repo = parse_github_url(url)
    return f"https://github.com/{owner}/{repo}.git"


# ─── Repository Walking ───────────────────────────────────────────────────────

def list_repo_files(repo_path: str) -> list[str]:
    """
    List every file in the repo (relative paths, forward slashes),
    skipping SKIP_DIRS.
    """
    all_files = []
    for root, dirs, files in os.walk(repo_path):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            rel = os.path.relpath(os.path.join(root, name), repo_path)
            all_files.append(rel.replace("\\", "/"))
    return all_files


def get_file_tree(repo_path: str, prefix: str = "", max_depth: int = 3, current_depth: int = 0) -> str:
    """
    Generate a text-based directory tree for a repository.

    This creates the familiar tree output like:
        ├── src/
        │   ├── main.py
        │   └── utils.py
        └── README.md

    Args:
        repo_path:     Path to the root directory.
        prefix:        Used internally for formatting nested levels.
        max_depth:     How many levels deep to show (default 3).
        current_depth: Used internally to track recursion depth.

    Returns:
        A string representation of the directory tree.
    """
    if current_depth >= max_depth:
        return ""

    tree = ""

    try:
        entries = sorted(os.listdir(repo_path))
    except (PermissionError, FileNotFoundError):
        return tree

    # Separate directories and files, then combine (dirs first)
    dirs = [e for e in entries if os.path.isdir(os.path.join(repo_path, e)) and e not in SKIP_DIRS]
    files = [e for e in entries if os.path.isfile(os.path.join(repo_path, e))]
    all_entries = dirs + files

    for i, entry in enumerate(all_entries):
        is_last = (i == len(all_entries) - 1)
        connector = "└── " if is_last else "├── "
        full_path = os.path.join(repo_path, entry)

        if os.path.isdir(full_path):
            tree += f"{prefix}{connector}{entry}/\n"
            # Recurse into subdirectory with updated prefix
            extension = "    " if is_last else "│   "
            tree += get_file_tree(full_path, prefix + extension, max_depth, current_depth + 1)
        else:
            tree += f"{prefix}{connector}{entry}\n"

    return tree


def highlight_important_files(file_list: list[str]) -> list[str]:
    """
    Identify the most important files in a repository.

    Important files are things like README, main entry points, configuration
    files, Dockerfiles, etc. — files a developer would look at first.

    Args:
        file_list: A list of file paths (relative to repo root).

    Returns:
        A list of file paths that are considered important.
    """
    # Patterns that indicate an important file (case-insensitive matching)
    IMPORTANT_PATTERNS = [
        # Documentation
        r"readme",
        r"changelog",
        r"contributing",
        r"license",
        # Entry points
        r"main\.py$",
        r"app\.py$",
        r"index\.(js|ts|html)$",
        r"server\.(py|js|ts)$",
        r"manage\.py$",
        r"wsgi\.py$",
        r"asgi\.py$",
        # Configuration
        r"setup\.py$",
        r"setup\.cfg$",
        r"pyproject\.toml$",
        r"package\.json$",
        r"tsconfig\.json$",
        r"cargo\.toml$",
        r"go\.mod$",
        r"pom\.xml$",
        r"build\.gradle$",
        r"\.env\.example$",
        r"requirements.*\.txt$",
        r"gemfile$",
        # DevOps
        r"dockerfile",
        r"docker-compose",
        r"\.github/workflows",
        r"makefile$",
        r"procfile$",
        # Config files
        r"\.eslintrc",
        r"\.prettierrc",
        r"jest\.config",
        r"webpack\.config",
        r"vite\.config",
        r"next\.config",
    ]

    important = []
    for filepath in file_list:
        filename = os.path.basename(filepath).lower()
        filepath_lower = filepath.lower().replace("\\", "/")
        for pattern in IMPORTANT_PATTERNS:
            if re.search(pattern, filename) or re.search(pattern, filepath_lower):
                important.append(filepath)
                break

    # Show top-level files first: they are usually the real entry points.
    important.sort(key=lambda p: (p.count("/"), p.lower()))
    return important


# ─── Module Dependency Diagram ────────────────────────────────────────────────

_JS_EXTS = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")
_JS_IMPORT_RE = re.compile(
    r"""(?:import\s[^'"]*?from\s*|import\s*\(\s*|require\s*\(\s*|import\s+)['"](\.{1,2}/[^'"]+)['"]"""
)


def _python_imports(source: str, module_path: str, module_index: dict[str, str]) -> set[str]:
    """Return repo files imported by one Python file (resolved through module_index)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()

    def resolve(name: str) -> str | None:
        # The longest dotted prefix that is a repo module: "pkg.core.run" → pkg/core.py
        parts = name.split(".")
        for i in range(len(parts), 0, -1):
            target = module_index.get(".".join(parts[:i]))
            if target:
                return target
        return None

    package = module_path.rsplit("/", 1)[0].replace("/", ".") if "/" in module_path else ""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(t for t in (resolve(a.name) for a in node.names) if t)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:  # relative import: from .x import y
                parts = package.split(".") if package else []
                if node.level > 1:
                    parts = parts[: len(parts) - (node.level - 1)]
                base = ".".join(p for p in parts + ([base] if base else []) if p)
            # "from pkg import util" imports the module pkg/util.py if it exists;
            # only fall back to the package itself (pkg/__init__.py) otherwise.
            subs = {module_index.get(f"{base}.{a.name}" if base else a.name) for a in node.names} - {None}
            if subs:
                found.update(subs)
            elif base and resolve(base):
                found.add(resolve(base))
    return found


def _js_imports(source: str, file_path: str, file_set: set[str]) -> set[str]:
    """Return repo files imported (relatively) by one JS/TS file."""
    found = set()
    base_dir = os.path.dirname(file_path)
    for spec in _JS_IMPORT_RE.findall(source):
        joined = os.path.normpath(os.path.join(base_dir, spec)).replace("\\", "/")
        candidates = [joined] + [joined + ext for ext in _JS_EXTS] + [f"{joined}/index{ext}" for ext in _JS_EXTS]
        for cand in candidates:
            if cand in file_set:
                found.add(cand)
                break
    return found


def build_dependency_diagram(repo_path: str, max_nodes: int = 30) -> str | None:
    """
    Build a Mermaid.js diagram of which source files import which.

    This is computed directly from the code (Python `import` statements and
    relative JS/TS imports), so it is always accurate — unlike an LLM diagram,
    it cannot invent components that don't exist.

    Returns:
        Mermaid code, or None if no internal imports were found.
    """
    files = [f for f in list_repo_files(repo_path) if f.endswith(".py") or f.endswith(_JS_EXTS)]
    if not files:
        return None

    # Map "pkg.module" → "pkg/module.py" so Python imports can be resolved.
    module_index = {}
    for f in files:
        if f.endswith(".py"):
            mod = f[:-3].replace("/", ".")
            if mod.endswith(".__init__"):
                mod = mod[: -len(".__init__")]
            module_index[mod] = f
            # Also allow importing by the last segments (src layouts, sys.path tricks)
            short = mod.split(".")
            for i in range(1, len(short)):
                module_index.setdefault(".".join(short[i:]), f)
    file_set = set(files)

    edges = set()
    for f in files:
        try:
            with open(os.path.join(repo_path, f), "r", encoding="utf-8", errors="ignore") as fh:
                source = fh.read()
        except OSError:
            continue
        targets = _python_imports(source, f, module_index) if f.endswith(".py") else _js_imports(source, f, file_set)
        for t in targets:
            if t != f:
                edges.add((f, t))

    if not edges:
        return None

    # Keep the most-connected files so the diagram stays readable.
    degree: dict[str, int] = {}
    for a, b in edges:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    keep = set(sorted(degree, key=lambda n: (-degree[n], n))[:max_nodes])
    edges = sorted((a, b) for a, b in edges if a in keep and b in keep)

    ids = {name: f"N{i}" for i, name in enumerate(sorted(keep))}
    lines = ["graph LR"]
    # Group files by top-level folder.
    groups: dict[str, list[str]] = {}
    for name in sorted(keep):
        folder = name.split("/")[0] if "/" in name else "(root)"
        groups.setdefault(folder, []).append(name)
    for folder, names in groups.items():
        lines.append(f'    subgraph "{folder}"')
        for name in names:
            lines.append(f'        {ids[name]}["{os.path.basename(name)}"]')
        lines.append("    end")
    for a, b in edges:
        lines.append(f"    {ids[a]} --> {ids[b]}")
    return "\n".join(lines)


# ─── Mermaid Cleanup ──────────────────────────────────────────────────────────

_MERMAID_START = re.compile(
    r"^\s*(graph|flowchart|sequenceDiagram|classDiagram|stateDiagram(?:-v2)?|erDiagram|journey|gantt|mindmap|timeline)\b",
    re.MULTILINE,
)


def clean_mermaid(text: str) -> str:
    """
    Turn an LLM response into plain Mermaid code.

    LLMs often wrap the diagram in ```mermaid fences or add a sentence before
    it, which breaks rendering. This keeps only the diagram itself.
    """
    if not text:
        return ""
    fenced = re.search(r"```(?:mermaid)?\s*\n(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start = _MERMAID_START.search(text)
    if start:
        text = text[start.start():]
    return text.strip().replace("```", "")
