"""Tests for utils.py: URL parsing, Mermaid cleanup, dependency diagrams."""

import pytest

from utils import (
    build_dependency_diagram,
    clean_mermaid,
    get_clone_url,
    get_repo_key,
    get_repo_name,
    highlight_important_files,
    list_repo_files,
)


@pytest.mark.parametrize("url, owner_repo", [
    ("https://github.com/user/my-project", ("user", "my-project")),
    ("https://github.com/user/my-project/", ("user", "my-project")),
    ("https://github.com/user/my-project.git", ("user", "my-project")),
    ("https://github.com/user/my-project/tree/main/src", ("user", "my-project")),
    ("http://www.github.com/user/my-project", ("user", "my-project")),
    ("github.com/user/my-project", ("user", "my-project")),
    ("git@github.com:user/my-project.git", ("user", "my-project")),
    ("user/my-project", ("user", "my-project")),
    ("  https://github.com/user/repo.js  ", ("user", "repo.js")),
])
def test_parse_variants(url, owner_repo):
    owner, repo = owner_repo
    assert get_repo_name(url) == repo
    assert get_repo_key(url) == f"{owner}__{repo}"
    assert get_clone_url(url) == f"https://github.com/{owner}/{repo}.git"


@pytest.mark.parametrize("name", ["digit", "youtube-rag-assistant", "tig", "agit"])
def test_names_ending_in_git_letters_are_kept(name):
    # The old rstrip(".git") turned "youtube-rag-assistant" into "youtube-rag-assistan".
    assert get_repo_name(f"https://github.com/u/{name}") == name
    assert get_repo_name(f"https://github.com/u/{name}.git") == name


@pytest.mark.parametrize("bad", ["", "not a url", "https://gitlab.com/user/repo", "https://github.com/user"])
def test_rejects_non_github(bad):
    with pytest.raises(ValueError):
        get_repo_name(bad)


def test_same_name_different_owner_gets_different_cache_key():
    assert get_repo_key("https://github.com/a/app") != get_repo_key("https://github.com/b/app")


def test_clean_mermaid_strips_fences_and_prose():
    raw = "Here is your diagram:\n```mermaid\ngraph TD\n    A --> B\n```\nHope it helps!"
    assert clean_mermaid(raw) == "graph TD\n    A --> B"


def test_clean_mermaid_without_fences():
    assert clean_mermaid("Sure!\nsequenceDiagram\n  A->>B: hi") == "sequenceDiagram\n  A->>B: hi"
    assert clean_mermaid("graph LR\nA-->B") == "graph LR\nA-->B"
    assert clean_mermaid("") == ""


def _write(tmp_path, files: dict):
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def test_list_repo_files_skips_junk(tmp_path):
    _write(tmp_path, {
        "app.py": "", "src/x.py": "",
        "node_modules/lib/index.js": "", ".git/config": "", "__pycache__/a.pyc": "",
    })
    assert list_repo_files(str(tmp_path)) == ["app.py", "src/x.py"]


def test_important_files_top_level_first():
    files = ["docs/sub/README.md", "README.md", "pkg/main.py", "main.py"]
    result = highlight_important_files(files)
    assert result.index("README.md") < result.index("docs/sub/README.md")
    assert result.index("main.py") < result.index("pkg/main.py")


def test_dependency_diagram_python(tmp_path):
    _write(tmp_path, {
        "app.py": "import os\nfrom pkg.core import run\nimport helpers\n",
        "helpers.py": "def h(): pass\n",
        "pkg/__init__.py": "",
        "pkg/core.py": "from . import util\nfrom .util import thing\n",
        "pkg/util.py": "thing = 1\n",
    })
    diagram = build_dependency_diagram(str(tmp_path))
    assert diagram.startswith("graph LR")
    # Labels, and an edge for each real import (ids are N0.., so check by label count)
    for label in ('"app.py"', '"helpers.py"', '"core.py"', '"util.py"'):
        assert label in diagram
    assert diagram.count("-->") == 3  # app→core, app→helpers, core→util
    assert "os" not in diagram.split("\n", 1)[1]  # stdlib imports are not nodes


def test_dependency_diagram_js(tmp_path):
    _write(tmp_path, {
        "src/index.js": "import App from './App'\nconst u = require('./lib/util.js')\nimport 'react'\n",
        "src/App.jsx": "import { x } from './lib/util'\n",
        "src/lib/util.js": "export const x = 1\n",
    })
    diagram = build_dependency_diagram(str(tmp_path))
    assert diagram.count("-->") == 3


def test_dependency_diagram_none_without_imports(tmp_path):
    _write(tmp_path, {"a.py": "print(1)\n", "README.md": "# hi"})
    assert build_dependency_diagram(str(tmp_path)) is None
