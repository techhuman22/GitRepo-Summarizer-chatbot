"""
utils.py — Helper functions for the GitHub Repository Summarizer.

This module provides utility functions that are used across the project:
- Extracting repo name from a GitHub URL
- Generating a text-based directory tree
- Highlighting important files in a repository
"""

import os
import re


def get_repo_name(url: str) -> str:
    """
    Extract the repository name from a GitHub URL.

    Example:
        get_repo_name("https://github.com/user/my-project") → "my-project"
        get_repo_name("https://github.com/user/my-project.git") → "my-project"

    Args:
        url: A GitHub repository URL.

    Returns:
        The repository name as a string.
    """
    # Remove trailing slash and .git suffix
    url = url.rstrip("/").rstrip(".git")
    # The repo name is the last part of the URL
    return url.split("/")[-1]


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

    # Directories to skip (not useful for understanding the project)
    SKIP_DIRS = {
        ".git", "__pycache__", "node_modules", ".venv", "venv",
        "env", ".env", "dist", "build", ".next", ".cache",
        ".tox", ".eggs", "*.egg-info", ".mypy_cache", ".pytest_cache",
        ".idea", ".vscode",
    }

    tree = ""

    try:
        entries = sorted(os.listdir(repo_path))
    except PermissionError:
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

    return important
