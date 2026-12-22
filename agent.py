"""
agent.py — Agentic Codebase Assistant (LangGraph).

The quick Q&A mode in summarizer.py retrieves chunks ONCE and answers. That
fails when the answer needs several hops ("where is X defined, and what calls
it?") or when the relevant code isn't similar to the wording of the question.

This module adds an AGENT: an LLM that decides, step by step, which tool to
use next, looks at the result, and keeps going until it can answer.

    ┌──────────┐  tool calls   ┌─────────┐
    │  agent   │ ────────────▶ │  tools  │
    │  (LLM)   │ ◀──────────── │         │
    └────┬─────┘   results     └─────────┘
         │ no more tool calls
         ▼
     final answer (+ the files it used, as sources)

Tools the agent can use (all sandboxed to the cloned repository):
    search_code     semantic search over the FAISS index
    grep_repo       exact text / regex search, with line numbers
    find_files      find files by name pattern
    list_directory  list a folder
    read_file       read a file (or a line range) with line numbers

Safety limits: at most MAX_TOOL_ROUNDS rounds of tool calls per question,
tool outputs are truncated, and paths can never escape the repository.
"""

import fnmatch
import os
import re
from typing import Annotated, Iterator, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from ingestion import MAX_FILE_SIZE, is_text_file
from summarizer import get_llm
from utils import list_repo_files

MAX_TOOL_ROUNDS = 6        # agent → tools loops per question
MAX_TOOL_OUTPUT = 3000     # characters returned by one tool call (Groq free tier: 8k tokens/min)
MAX_READ_LINES = 120       # lines returned by one read_file call


# ─── Repository Toolkit ───────────────────────────────────────────────────────

class RepoToolkit:
    """
    Holds the repository the agent works on, and records which files it used.

    One toolkit is created per analyzed repo; `sources` is reset per question.
    """

    def __init__(self, repo_path: str, vector_store):
        self.root = os.path.realpath(repo_path)
        self.vector_store = vector_store
        self.files = list_repo_files(repo_path)
        self.sources: list[str] = []
        self.calls_done: set = set()   # (tool, args) already run for this question

    def start_question(self):
        """Reset per-question state."""
        self.sources = []
        self.calls_done = set()

    def once(self, name: str, *args) -> str | None:
        """
        Return a short note if this exact call was already made for this
        question. Repeats would resend the same text and waste the token budget.
        """
        key = (name,) + args
        if key in self.calls_done:
            return f"You already ran {name}{args} for this question; use that earlier result instead of repeating it."
        self.calls_done.add(key)
        return None

    # -- helpers --------------------------------------------------------------

    def resolve(self, path: str) -> str:
        """Turn a repo-relative path into an absolute one, refusing anything outside the repo."""
        rel = (path or ".").strip().replace("\\", "/").lstrip("/")
        full = os.path.realpath(os.path.join(self.root, rel))
        root_nc, full_nc = os.path.normcase(self.root), os.path.normcase(full)
        if os.path.commonpath([root_nc, full_nc]) != root_nc:
            raise ValueError(f"'{path}' is outside the repository.")
        if ".git" in os.path.relpath(full, self.root).replace("\\", "/").split("/"):
            raise ValueError("The .git folder is not available.")
        return full

    def rel(self, full: str) -> str:
        return os.path.relpath(full, self.root).replace("\\", "/")

    def note_source(self, rel_path: str):
        if rel_path and rel_path not in self.sources:
            self.sources.append(rel_path)

    @staticmethod
    def clip(text: str) -> str:
        if len(text) <= MAX_TOOL_OUTPUT:
            return text
        return text[:MAX_TOOL_OUTPUT] + "\n… [output truncated — narrow the request to see more]"

    # -- tool implementations -------------------------------------------------

    def search_code(self, query: str) -> str:
        docs = self.vector_store.similarity_search(query, k=4)
        if not docs:
            return "No matches."
        out = []
        for i, doc in enumerate(docs, 1):
            src = doc.metadata.get("source", "?")
            self.note_source(src)
            out.append(f"[{i}] {src}\n{doc.page_content[:700]}")
        return self.clip("\n\n".join(out))

    def read_file(self, path: str, start_line: int = 1, end_line: int = 0) -> str:
        full = self.resolve(path)
        if not os.path.isfile(full):
            return f"'{path}' is not a file. Use find_files or list_directory to find the right path."
        if os.path.getsize(full) > MAX_FILE_SIZE:
            return f"'{path}' is larger than {MAX_FILE_SIZE // 1024} KB; use grep_repo to find the part you need."
        with open(full, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.read().splitlines()
        total = len(lines)
        start = max(1, int(start_line or 1))
        end = int(end_line or 0)
        end = min(total, end if end >= start else start + MAX_READ_LINES - 1, start + MAX_READ_LINES - 1)
        if start > total:
            return f"'{path}' has only {total} lines."
        self.note_source(self.rel(full))
        body = "\n".join(f"{n:>5}  {lines[n - 1]}" for n in range(start, end + 1))
        header = f"{self.rel(full)} (lines {start}-{end} of {total})"
        if end < total:
            header += f" — call again with start_line={end + 1} to continue"
        return self.clip(f"{header}\n{body}")

    def list_directory(self, path: str = ".") -> str:
        full = self.resolve(path)
        if not os.path.isdir(full):
            return f"'{path}' is not a directory."
        prefix = self.rel(full)
        prefix = "" if prefix == "." else prefix + "/"
        entries = sorted({f[len(prefix):].split("/")[0] + ("/" if "/" in f[len(prefix):] else "")
                          for f in self.files if f.startswith(prefix)})
        if not entries:
            return "(empty)"
        return self.clip("\n".join(entries))

    def find_files(self, pattern: str) -> str:
        pat = pattern.strip().lower()
        if not any(ch in pat for ch in "*?["):
            pat = f"*{pat}*"
        hits = [f for f in self.files if fnmatch.fnmatch(f.lower(), pat) or fnmatch.fnmatch(os.path.basename(f).lower(), pat)]
        if not hits:
            return f"No files match '{pattern}'."
        more = f"\n… and {len(hits) - 50} more" if len(hits) > 50 else ""
        return "\n".join(hits[:50]) + more

    def grep_repo(self, pattern: str, file_pattern: str = "") -> str:
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(pattern), re.IGNORECASE)
        fpat = file_pattern.strip().lower()
        matches, files_hit = [], []
        for rel in self.files:
            if not is_text_file(os.path.basename(rel)):
                continue
            if fpat and not (fnmatch.fnmatch(rel.lower(), fpat) or fnmatch.fnmatch(os.path.basename(rel).lower(), fpat)):
                continue
            full = os.path.join(self.root, rel)
            try:
                if os.path.getsize(full) > MAX_FILE_SIZE:
                    continue
                with open(full, "r", encoding="utf-8", errors="ignore") as f:
                    for n, line in enumerate(f, 1):
                        if regex.search(line):
                            matches.append(f"{rel}:{n}: {line.strip()[:200]}")
                            if rel not in files_hit:
                                files_hit.append(rel)
                            if len(matches) >= 40:
                                break
            except OSError:
                continue
            if len(matches) >= 40:
                break
        if not matches:
            return f"No lines match '{pattern}'."
        for rel in files_hit[:5]:
            self.note_source(rel)
        return self.clip("\n".join(matches))


def make_tools(kit: RepoToolkit) -> list:
    """Wrap the toolkit's methods as LangChain tools the LLM can call."""

    @tool
    def search_code(query: str) -> str:
        """Semantic search over the repository's code and docs. Use it to find where a concept or feature is handled when you don't know the exact names. Returns the 4 most relevant snippets with their file paths."""
        return kit.once("search_code", query) or kit.search_code(query)

    @tool
    def grep_repo(pattern: str, file_pattern: str = "") -> str:
        """Find exact text or a regex (case-insensitive) in the repository and return matching lines as path:line: text. Use it for function, class, variable or config names. file_pattern optionally limits the search, e.g. '*.py' or 'src/*'."""
        return kit.once("grep_repo", pattern, file_pattern) or kit.grep_repo(pattern, file_pattern)

    @tool
    def find_files(pattern: str) -> str:
        """Find files by name or glob, e.g. 'test', '*.yml' or 'src/**/*.ts'. Returns matching repository-relative paths."""
        return kit.once("find_files", pattern) or kit.find_files(pattern)

    @tool
    def list_directory(path: str = ".") -> str:
        """List the files and sub-folders of a repository folder ('.' is the root). Folders end with '/'."""
        return kit.once("list_directory", path) or kit.list_directory(path)

    @tool
    def read_file(path: str, start_line: int = 1, end_line: int = 0) -> str:
        """Read a file with line numbers. path is repository-relative. Returns up to 120 lines from start_line; set end_line to read a specific range. Use it to confirm details before answering."""
        return kit.once("read_file", path, start_line, end_line) or kit.read_file(path, start_line, end_line)

    return [search_code, grep_repo, find_files, list_directory, read_file]


# ─── The Agent Graph ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are RepoAgent, an expert software engineer exploring the GitHub repository "{repo_name}" with tools.

How to work:
1. Plan briefly, then use tools to gather evidence. Prefer grep_repo for exact names and search_code for concepts; use read_file to confirm details.
2. Be efficient: most questions need 2-4 tool calls, and you have at most {max_rounds} rounds. Call several tools at once when they are independent, read only the line ranges you need (grep_repo gives line numbers), and stop as soon as you have enough evidence.
3. Base every claim on what the tools returned. If you could not find something, say so — never invent files, functions or behaviour.

How to answer:
- Use Markdown. Cite code as `path/to/file.py:LINE` and show short code snippets in fenced blocks.
- If the user asks for a diagram (flow, architecture, sequence, dependencies), first use the tools to learn the real flow, then include ONE diagram in a ```mermaid fenced block. Quote every node label, e.g. A["Load files"], and avoid ( ) " < > & inside labels.
- Keep the answer focused on the question.
"""

FINAL_NUDGE = "You have used all your tool calls. Write the final answer now, using only what you have found so far."


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _tool_rounds_this_turn(messages: list[BaseMessage]) -> int:
    """Count agent tool-call rounds since the user's latest message."""
    rounds = 0
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            break
        if isinstance(msg, AIMessage) and msg.tool_calls:
            rounds += 1
    return rounds


def _flatten_tool_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Rewrite tool calls and results as plain text messages (for a tool-free final call)."""
    flat = []
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            calls = ", ".join(f"{c['name']}({c['args']})" for c in msg.tool_calls)
            text = msg.content if isinstance(msg.content, str) else ""
            flat.append(AIMessage(content=f"{text}\n[I called: {calls}]".strip()))
        elif isinstance(msg, ToolMessage):
            flat.append(HumanMessage(content=f"[Result of {msg.name}]\n{msg.content}"))
        else:
            flat.append(msg)
    return flat


def build_agent(kit: RepoToolkit, repo_name: str, llm=None):
    """
    Build the LangGraph agent:  START → agent ⇄ tools → END.

    Args:
        kit:       RepoToolkit for the analyzed repository.
        repo_name: Shown to the model in the system prompt.
        llm:       Optional chat model (defaults to the Groq model from summarizer.get_llm).

    Returns:
        A compiled LangGraph graph.
    """
    tools = make_tools(kit)
    llm = llm or get_llm(temperature=0.1)
    llm_with_tools = llm.bind_tools(tools)
    system = SystemMessage(SYSTEM_PROMPT.format(repo_name=repo_name, max_rounds=MAX_TOOL_ROUNDS))

    def agent_node(state: AgentState):
        if _tool_rounds_this_turn(state["messages"]) >= MAX_TOOL_ROUNDS:
            # Budget used up: force a final answer. The model gets the evidence
            # as plain text and no tool schemas, so it cannot call a tool
            # (some models ignore tool_choice="none").
            messages = [system] + _flatten_tool_history(state["messages"]) + [HumanMessage(FINAL_NUDGE)]
            return {"messages": [llm.invoke(messages)]}

        messages = [system] + state["messages"]
        try:
            return {"messages": [llm_with_tools.invoke(messages)]}
        except Exception as e:
            # Groq rejects malformed tool calls with code "tool_use_failed";
            # these are random, so one retry usually succeeds.
            if "tool_use_failed" not in str(e):
                raise
            return {"messages": [llm_with_tools.invoke(messages)]}

    def route(state: AgentState):
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    # handle_tool_errors=True: a failing tool (bad path, outside the repo…) returns
    # the error text to the model so it can correct itself, instead of crashing.
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


# ─── Running the Agent ────────────────────────────────────────────────────────

def _history_to_messages(chat_history: list, limit: int = 8) -> list[BaseMessage]:
    msgs = []
    for msg in chat_history[-limit:]:
        cls = HumanMessage if msg["role"] == "user" else AIMessage
        msgs.append(cls(content=msg["content"]))
    return msgs


def stream_agent(agent, kit: RepoToolkit, question: str, chat_history: list | None = None) -> Iterator[dict]:
    """
    Run the agent and yield events as they happen, for a live UI.

    Event types:
        {"type": "thought",     "content": str}               text the model wrote alongside tool calls
        {"type": "tool_call",   "name": str, "args": dict}
        {"type": "tool_result", "name": str, "content": str}
        {"type": "answer",      "content": str}
        {"type": "sources",     "sources": list[str]}          always last
    """
    kit.start_question()
    inputs = {"messages": _history_to_messages(chat_history or []) + [HumanMessage(content=question)]}
    config = {"recursion_limit": 2 * MAX_TOOL_ROUNDS + 6}

    for update in agent.stream(inputs, config=config, stream_mode="updates"):
        for node_output in update.values():
            for msg in (node_output or {}).get("messages", []):
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    if isinstance(msg.content, str) and msg.content.strip():
                        yield {"type": "thought", "content": msg.content.strip()}
                    for call in msg.tool_calls:
                        yield {"type": "tool_call", "name": call["name"], "args": call["args"]}
                elif isinstance(msg, ToolMessage):
                    yield {"type": "tool_result", "name": msg.name, "content": str(msg.content)}
                elif isinstance(msg, AIMessage):
                    yield {"type": "answer", "content": msg.content if isinstance(msg.content, str) else str(msg.content)}

    yield {"type": "sources", "sources": list(kit.sources)}


def run_agent(agent, kit: RepoToolkit, question: str, chat_history: list | None = None) -> tuple[str, list[dict], list[str]]:
    """
    Run the agent to completion (for the CLI and tests).

    Returns:
        (answer, steps, sources) — steps are the tool_call events, in order.
    """
    answer, steps, sources = "", [], []
    for event in stream_agent(agent, kit, question, chat_history):
        if event["type"] == "tool_call":
            steps.append(event)
        elif event["type"] == "answer":
            answer = event["content"]
        elif event["type"] == "sources":
            sources = event["sources"]
    return answer, steps, sources


def describe_tool_call(name: str, args: dict) -> str:
    """Human-readable one-liner for a tool call, for the UI."""
    icons = {
        "search_code": "🔎", "grep_repo": "🔤", "find_files": "📂",
        "list_directory": "🗂️", "read_file": "📖",
    }
    if name == "read_file":
        rng = ""
        if args.get("start_line") not in (None, 1) or args.get("end_line"):
            rng = f" (lines {args.get('start_line', 1)}-{args.get('end_line') or '…'})"
        detail = f"`{args.get('path', '')}`{rng}"
    elif name == "grep_repo":
        detail = f"`{args.get('pattern', '')}`" + (f" in `{args['file_pattern']}`" if args.get("file_pattern") else "")
    else:
        detail = f"`{next(iter(args.values()), '.') if args else '.'}`"
    return f"{icons.get(name, '🔧')} **{name}** {detail}"
