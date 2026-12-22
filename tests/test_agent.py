"""Tests for agent.py: the repo tools, the sandbox, and the LangGraph loop (with a scripted LLM, no API calls)."""

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from agent import MAX_TOOL_ROUNDS, RepoToolkit, build_agent, describe_tool_call, run_agent, stream_agent


class FakeVectorStore:
    def similarity_search(self, query, k=5):
        return [Document(page_content="File: src/core.py\n\ndef run(): ...", metadata={"source": "src/core.py"})]


@pytest.fixture
def repo(tmp_path):
    files = {
        "README.md": "# Demo\n",
        "main.py": "from src.core import run\n\nif __name__ == '__main__':\n    run()\n",
        "src/core.py": "\n".join(f"line {i}" for i in range(1, 400)) + "\ndef run():\n    return 42\n",
        ".git/config": "secret",
    }
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    (tmp_path.parent / "outside.txt").write_text("do not read", encoding="utf-8")
    return tmp_path


@pytest.fixture
def kit(repo):
    return RepoToolkit(str(repo), FakeVectorStore())


# ─── Sandbox ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("path", ["../outside.txt", "..\\outside.txt", "src/../../outside.txt", ".git/config"])
def test_paths_cannot_escape_repo(kit, path):
    with pytest.raises(ValueError):
        kit.read_file(path)


def test_absolute_path_is_treated_as_repo_relative(kit):
    assert "main.py (lines 1-4 of 4)" in kit.read_file("/main.py")


# ─── Tools ────────────────────────────────────────────────────────────────────

def test_read_file_pages_long_files(kit):
    out = kit.read_file("src/core.py")
    assert "(lines 1-120 of 401)" in out and "start_line=121" in out
    tail = kit.read_file("src/core.py", start_line=399, end_line=401)
    assert "def run():" in tail and "return 42" in tail
    assert "only 401 lines" in kit.read_file("src/core.py", start_line=900)
    assert kit.sources == ["src/core.py"]


def test_read_missing_file_gives_hint(kit):
    assert "not a file" in kit.read_file("nope.py")


def test_list_directory(kit):
    assert kit.list_directory(".").splitlines() == ["README.md", "main.py", "src/"]
    assert kit.list_directory("src") == "core.py"


def test_find_files(kit):
    assert kit.find_files("core") == "src/core.py"
    assert kit.find_files("*.py").splitlines() == ["main.py", "src/core.py"]
    assert "No files" in kit.find_files("*.rs")


def test_grep_repo(kit):
    out = kit.grep_repo(r"def run\(")
    assert out == "src/core.py:400: def run():"
    assert kit.grep_repo(r"RUN\(\)", file_pattern="main.py") == "main.py:4: run()"
    assert "No lines" in kit.grep_repo("zzz_not_there")
    # An invalid regex falls back to a literal search instead of crashing.
    assert "No lines" in kit.grep_repo("(unclosed")


def test_search_code_records_sources(kit):
    assert "src/core.py" in kit.search_code("where is run")
    assert kit.sources == ["src/core.py"]


def test_describe_tool_call():
    assert describe_tool_call("read_file", {"path": "a.py"}) == "📖 **read_file** `a.py`"
    assert "in `*.py`" in describe_tool_call("grep_repo", {"pattern": "x", "file_pattern": "*.py"})


# ─── The graph loop ───────────────────────────────────────────────────────────

class ScriptedLLM(GenericFakeChatModel):
    """
    The tool-bound model replays `script`; the plain model (used for the
    forced final answer, with no tools) replays `messages`.
    """

    script: list = []

    def bind_tools(self, tools, **kwargs):
        return GenericFakeChatModel(messages=iter(self.script))


def tool_call(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def test_agent_uses_tools_then_answers(kit):
    llm = ScriptedLLM(messages=iter([]), script=[
        tool_call("grep_repo", {"pattern": "def run"}, "c1"),
        tool_call("read_file", {"path": "src/core.py", "start_line": 400}, "c2"),
        AIMessage(content="`run` is in `src/core.py:400` and returns 42."),
    ])
    agent = build_agent(kit, "demo", llm=llm)
    answer, steps, sources = run_agent(agent, kit, "Where is run defined?")
    assert answer == "`run` is in `src/core.py:400` and returns 42."
    assert [s["name"] for s in steps] == ["grep_repo", "read_file"]
    assert sources == ["src/core.py"]


def test_agent_recovers_from_tool_errors(kit):
    llm = ScriptedLLM(messages=iter([]), script=[
        tool_call("read_file", {"path": "../outside.txt"}, "c1"),
        AIMessage(content="I can only read files inside the repository."),
    ])
    agent = build_agent(kit, "demo", llm=llm)
    answer, steps, _ = run_agent(agent, kit, "Read ../outside.txt")
    assert answer == "I can only read files inside the repository."
    assert len(steps) == 1


def test_agent_stops_after_max_rounds(kit):
    endless = [tool_call("find_files", {"pattern": "*.py"}, f"c{i}") for i in range(50)]
    llm = ScriptedLLM(messages=iter([AIMessage(content="forced answer")]), script=endless)
    agent = build_agent(kit, "demo", llm=llm)
    answer, steps, _ = run_agent(agent, kit, "loop forever")
    assert answer == "forced answer"
    assert len(steps) == MAX_TOOL_ROUNDS


def test_repeated_tool_calls_are_not_rerun(kit):
    llm = ScriptedLLM(messages=iter([]), script=[
        tool_call("grep_repo", {"pattern": "def run"}, "c1"),
        tool_call("grep_repo", {"pattern": "def run"}, "c2"),
        AIMessage(content="done"),
    ])
    agent = build_agent(kit, "demo", llm=llm)
    results = [e["content"] for e in stream_agent(agent, kit, "q") if e["type"] == "tool_result"]
    assert results[0] == "src/core.py:400: def run():"
    assert "already ran" in results[1]
    # A new question starts with a clean slate.
    kit.start_question()
    assert kit.once("grep_repo", "def run", "") is None
