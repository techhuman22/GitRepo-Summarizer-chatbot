"""
app.py — Streamlit Web UI for the GitHub Repository Summarizer.

Run with:
    streamlit run app.py

This provides a web interface for analyzing GitHub repositories:
summary, README, rendered diagrams, and a chat with a tool-using agent.
"""

import base64
import html
import json
import re

import streamlit as st
import streamlit.components.v1 as components

from agent import RepoToolkit, build_agent, describe_tool_call, stream_agent
from ingestion import chunk_documents, clone_repo, get_commit_sha, load_repo_documents
from retriever import build_vector_store, get_embeddings, get_retriever, load_vector_store, save_vector_store
from summarizer import (
    ask_question_with_history,
    build_repo_overview,
    detect_project_type,
    generate_mermaid_diagram,
    generate_readme,
    generate_suggested_questions,
    generate_summary,
)
from utils import (
    build_dependency_diagram,
    get_file_tree,
    get_repo_key,
    get_repo_name,
    highlight_important_files,
    list_repo_files,
)


# ─── Page Configuration ───────────────────────────────────────────────────────

st.set_page_config(
    page_title="GitHub Repo Summarizer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Custom Styling ───────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .main-header h1 { color: white; font-size: 2.2rem; margin-bottom: 0.5rem; }
    .main-header p { color: rgba(255,255,255,0.9); font-size: 1.1rem; }

    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.2rem;
        border-radius: 10px;
        text-align: center;
        border: 1px solid #e2e8f0;
    }
    .metric-card h3 { margin: 0; font-size: 1.5rem; color: #4a5568; }
    .metric-card p { margin: 0; color: #718096; font-size: 0.9rem; }

    .stTabs [data-baseweb="tab-panel"] { padding-top: 1rem; }
    .stCodeBlock { border-radius: 8px; }

    .chat-welcome {
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
        border: 1px solid #667eea30;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        text-align: center;
    }
    .chat-welcome h3 { color: #667eea; margin-bottom: 0.3rem; }
    .chat-welcome p { color: #718096; font-size: 0.95rem; margin: 0; }

    .sources { color: #718096; font-size: 0.85rem; margin-top: 0.4rem; }
</style>
""", unsafe_allow_html=True)


# ─── Header ───────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🔍 GitHub Repository Summarizer</h1>
    <p>Powered by RAG · LangGraph Agent · LangChain · Groq · FAISS</p>
</div>
""", unsafe_allow_html=True)


# ─── Cached Resources ─────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def cached_embeddings():
    """Load the embedding model once per server, not once per analysis."""
    return get_embeddings()


# ─── Mermaid Rendering ────────────────────────────────────────────────────────

def render_mermaid(code: str, height: int = 520):
    """
    Render Mermaid code as a real diagram (st.markdown only shows it as text).

    The diagram is drawn by Mermaid.js in a sandboxed iframe, with zoom
    buttons. If the code has a syntax error, the error is shown instead of a
    blank box, so the user knows to regenerate or edit it.
    """
    # json.dumps makes a safe JS string; also stop "</script>" from closing the tag.
    code_js = json.dumps(code).replace("</", "<\\/")
    components.html(
        f"""
<div id="toolbar" style="font-family:sans-serif;font-size:13px;margin-bottom:6px">
  <button onclick="zoom(1.2)">＋</button>
  <button onclick="zoom(1/1.2)">－</button>
  <button onclick="reset()">Fit</button>
</div>
<div id="wrap" style="overflow:auto;height:{height - 40}px;border:1px solid #e2e8f0;border-radius:8px;background:#fff">
  <div id="diagram" style="transform-origin:0 0;padding:12px"></div>
</div>
<script type="module">
  import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
  mermaid.initialize({{ startOnLoad: false, theme: "default", securityLevel: "strict" }});
  const el = document.getElementById("diagram");
  let scale = 1;
  window.zoom = (f) => {{ scale *= f; el.style.transform = `scale(${{scale}})`; }};
  window.reset = () => {{ scale = 1; el.style.transform = ""; }};
  try {{
    const {{ svg }} = await mermaid.render("m" + Date.now(), {code_js});
    el.innerHTML = svg;
    const s = el.querySelector("svg");
    if (s) {{ s.style.maxWidth = "100%"; s.style.height = "auto"; }}
  }} catch (err) {{
    el.innerHTML = '<div style="font-family:sans-serif;color:#c53030;padding:8px">' +
      '<b>⚠️ This diagram has a Mermaid syntax error.</b><br>Try “Regenerate”, or fix it in “Edit diagram code”.' +
      '<pre style="white-space:pre-wrap;color:#742a2a">' +
      String(err && err.message || err).replace(/[&<>]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;"}})[c]) +
      '</pre></div>';
  }}
</script>
""",
        height=height,
    )


def mermaid_live_url(code: str) -> str:
    """Link that opens the diagram in mermaid.live (edit, export PNG/SVG)."""
    state = json.dumps({"code": code, "mermaid": {"theme": "default"}})
    return "https://mermaid.live/edit#base64:" + base64.urlsafe_b64encode(state.encode()).decode()


_MERMAID_BLOCK = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL)


def render_rich_markdown(text: str):
    """Show Markdown, rendering any ```mermaid blocks in it as diagrams."""
    pos = 0
    for match in _MERMAID_BLOCK.finditer(text):
        if text[pos:match.start()].strip():
            st.markdown(text[pos:match.start()])
        code = match.group(1).strip()
        render_mermaid(code, height=420)
        st.markdown(f"[🔗 Open in Mermaid Live]({mermaid_live_url(code)}) · export as PNG/SVG there")
        pos = match.end()
    if text[pos:].strip():
        st.markdown(text[pos:])


# ─── Initialize Session State ─────────────────────────────────────────────────

# Session state keeps data between reruns so you can switch tabs without re-analyzing
DEFAULTS = {
    "analyzed": False,
    "retriever": None,
    "repo_path": None,
    "repo_name": None,
    "commit": None,
    "overview": "",
    "summary": None,
    "readme": None,
    "diagrams": {},
    "project_type": None,
    "file_tree": None,
    "important_files": None,
    "file_count": 0,
    "chunk_count": 0,
    "chat_history": [],
    "suggested_questions": [],
    "pending_question": None,
    "agent": None,
    "toolkit": None,
}
for _key, _value in DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _value if not isinstance(_value, (list, dict)) else type(_value)()


# ─── Input Section ─────────────────────────────────────────────────────────────

col1, col2 = st.columns([4, 1])

with col1:
    repo_url = st.text_input(
        "🔗 GitHub Repository URL",
        placeholder="https://github.com/username/repository",
        help="Enter any public GitHub repository URL to analyze it.",
    )

with col2:
    st.markdown("<br>", unsafe_allow_html=True)  # Vertical spacing
    analyze_btn = st.button("🚀 Analyze", type="primary", use_container_width=True)


# ─── Analysis Pipeline ────────────────────────────────────────────────────────

def analyze(url: str):
    """Run the full pipeline and store every result in session state."""
    ss = st.session_state
    repo_key = get_repo_key(url)          # validates the URL first (ValueError)
    repo_name = get_repo_name(url)

    with st.status("🔍 Analyzing repository...", expanded=True) as status:
        # Step 1: Clone (or update the cached clone)
        st.write("📥 Cloning repository...")
        repo_path = clone_repo(url)
        commit = get_commit_sha(repo_path)

        # Step 2: File tree & important files
        st.write("📁 Scanning file structure...")
        all_files = list_repo_files(repo_path)
        important = highlight_important_files(all_files)
        file_tree = get_file_tree(repo_path)
        overview = build_repo_overview(repo_path, file_tree, important)

        # Step 3-5: Load, chunk and embed — skipped when this commit is cached
        st.write("🧠 Building the search index...")
        embeddings = cached_embeddings()
        vector_store = load_vector_store(repo_key, commit, embeddings)
        if vector_store is None:
            chunks = chunk_documents(load_repo_documents(repo_path))
            if not chunks:
                raise ValueError("No readable source files were found in this repository.")
            vector_store = build_vector_store(chunks, embeddings)
            save_vector_store(vector_store, repo_key, commit)
        else:
            st.write("⚡ Using the cached index for this commit")
        retriever = get_retriever(vector_store)

        # Step 6: Module dependency diagram — computed from imports, no LLM needed
        st.write("🕸️ Mapping module dependencies...")
        diagrams = {}
        deps = build_dependency_diagram(repo_path)
        if deps:
            diagrams["dependencies"] = deps

        # Step 7-10: LLM generation (the README and sequence diagram are made
        # on demand in their tabs, to stay inside the free-tier rate limit)
        st.write("🏷️ Detecting project type...")
        project_type = detect_project_type(retriever, overview)
        st.write("📝 Generating summary...")
        summary = generate_summary(retriever, overview)
        st.write("📊 Drawing the architecture diagram...")
        diagrams["architecture"] = generate_mermaid_diagram(retriever, overview, "architecture")
        st.write("💡 Preparing smart Q&A suggestions...")
        suggested = generate_suggested_questions(retriever, overview)

        # Step 12: The agent gets tools over this repo
        st.write("🤖 Starting the codebase agent...")
        toolkit = RepoToolkit(repo_path, vector_store)
        agent = build_agent(toolkit, repo_name)

        status.update(label="✅ Analysis complete!", state="complete", expanded=False)

    ss.update({
        "repo_path": repo_path, "repo_name": repo_name, "commit": commit,
        "overview": overview, "file_tree": file_tree, "important_files": important,
        "file_count": len(all_files), "chunk_count": vector_store.index.ntotal,
        "retriever": retriever, "project_type": project_type, "summary": summary,
        "diagrams": diagrams, "readme": None, "suggested_questions": suggested,
        "toolkit": toolkit, "agent": agent, "chat_history": [], "analyzed": True,
    })


if analyze_btn and repo_url:
    st.session_state.analyzed = False
    try:
        analyze(repo_url)
    except ValueError as e:          # bad URL, missing API key, empty repo
        st.error(f"❌ {e}")
    except RuntimeError as e:        # clone failed
        st.error(f"❌ {e}")
    except Exception as e:           # LLM / network errors
        st.error(f"❌ Error: {e}")
        st.info("💡 Check your GROQ_API_KEY in .env. On the free tier, wait a minute if you hit a rate limit.")

elif analyze_btn and not repo_url:
    st.warning("⚠️ Please enter a GitHub repository URL.")


# ─── Chat Helpers ─────────────────────────────────────────────────────────────

def show_sources(sources: list[str]):
    if sources:
        items = " · ".join(f"<code>{html.escape(s)}</code>" for s in sources[:8])
        st.markdown(f'<div class="sources">📎 Sources: {items}</div>', unsafe_allow_html=True)


def show_steps(steps: list[str]):
    if steps:
        with st.expander(f"🧠 Agent steps ({len(steps)})"):
            for step in steps:
                st.markdown(step)


def answer_with_agent(question: str, history: list) -> tuple[str, list[str], list[str]]:
    """Run the agent with a live view of each tool call. Returns (answer, steps, sources)."""
    ss = st.session_state
    steps, answer, sources = [], "", []
    with st.status("🤖 Agent is exploring the repo...", expanded=True) as status:
        for event in stream_agent(ss.agent, ss.toolkit, question, history):
            if event["type"] == "tool_call":
                line = describe_tool_call(event["name"], event["args"])
                steps.append(line)
                st.markdown(line)
            elif event["type"] == "thought":
                st.caption(event["content"])
            elif event["type"] == "answer":
                answer = event["content"]
            elif event["type"] == "sources":
                sources = event["sources"]
        status.update(label=f"✅ Done — {len(steps)} tool call(s)", state="complete", expanded=False)
    return answer, steps, sources


# ─── Results Section ───────────────────────────────────────────────────────────

if st.session_state.analyzed:
    ss = st.session_state

    # ── Sidebar ──────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"### 📦 {ss.repo_name}")
        m1, m2 = st.columns(2)
        m1.metric("Files", ss.file_count)
        m2.metric("Chunks", ss.chunk_count)
        if ss.commit and ss.commit != "unknown":
            st.caption(f"Commit `{ss.commit[:7]}`")

        if ss.project_type:
            st.markdown("**Project Type**")
            st.markdown(ss.project_type)

        if ss.important_files:
            st.markdown("### ⭐ Important Files")
            for f in ss.important_files[:15]:
                st.markdown(f"- `{f}`")

        st.markdown("### 📁 File Structure")
        st.code(ss.file_tree, language="text")

    # ── Main Content Tabs ─────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📝 Summary",
        "📄 README",
        "📊 Diagrams",
        "🤖 Ask the Agent",
    ])

    # Summary tab
    with tab1:
        st.markdown(ss.summary)
        st.download_button(
            "⬇️ Download Summary", ss.summary,
            f"{ss.repo_name}_summary.md", mime="text/markdown",
        )

    # README tab
    with tab2:
        if not ss.readme:
            st.markdown("Write a complete, GitHub-ready README.md for this repository from its code.")
            if st.button("✨ Generate README", type="primary"):
                with st.spinner("Writing the README..."):
                    try:
                        ss.readme = generate_readme(ss.retriever, ss.overview)
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ Could not generate the README: {e}")
        else:
            view = st.radio("View", ["Preview", "Markdown source"], horizontal=True, label_visibility="collapsed")
            if view == "Preview":
                st.markdown(ss.readme)
            else:
                st.code(ss.readme, language="markdown")
            c1, c2, _ = st.columns([1, 1, 3])
            with c1:
                st.download_button("⬇️ Download README.md", ss.readme, "README.md",
                                   mime="text/markdown", use_container_width=True)
            with c2:
                if st.button("🔄 Regenerate", key="regen_readme", use_container_width=True):
                    ss.readme = None
                    st.rerun()

    # Diagrams tab
    with tab3:
        DIAGRAM_LABELS = {
            "architecture": "🏗️ Architecture flow (AI)",
            "sequence": "🔁 Runtime sequence (AI)",
            "dependencies": "🕸️ Module dependencies (from code)",
        }
        kind = st.radio(
            "Diagram type", list(DIAGRAM_LABELS), format_func=DIAGRAM_LABELS.get,
            horizontal=True, key="diagram_kind",
        )

        if kind == "dependencies" and "dependencies" not in ss.diagrams:
            st.info("No internal imports were found between Python/JS/TS files in this repository, so there is no dependency graph to draw.")
        else:
            if kind == "dependencies":
                st.caption("Built directly from `import` statements, so every arrow is a real import. The most-connected files are shown.")
            else:
                st.caption("Generated by the LLM from the repo overview and the most relevant code.")

            is_ai = kind != "dependencies"
            needs_generate = is_ai and kind not in ss.diagrams
            if is_ai:
                label = "✨ Generate" if needs_generate else "🔄 Regenerate"
                if st.button(label, key=f"gen_{kind}"):
                    with st.spinner("Drawing the diagram..."):
                        try:
                            ss.diagrams[kind] = generate_mermaid_diagram(ss.retriever, ss.overview, kind)
                            ss.pop(f"edit_{kind}", None)
                            st.rerun()
                        except Exception as e:
                            st.error(f"❌ Could not generate the diagram: {e}")

            if kind in ss.diagrams:
                code = ss.diagrams[kind]
                with st.expander("✏️ Edit diagram code"):
                    edited = st.text_area("Mermaid code", code, height=260, key=f"edit_{kind}", label_visibility="collapsed")
                    if edited != code:
                        ss.diagrams[kind] = code = edited
                render_mermaid(code, height=600)

                d1, d2, _ = st.columns([1, 1, 3])
                with d1:
                    st.download_button(
                        "⬇️ Download .mmd", code, f"{ss.repo_name}_{kind}.mmd",
                        mime="text/plain", use_container_width=True,
                    )
                with d2:
                    st.link_button("🔗 Open in Mermaid Live", mermaid_live_url(code), use_container_width=True,
                                   help="Edit online and export as PNG or SVG")

    # Agent chat tab
    with tab4:
        header_col1, header_col2, header_col3 = st.columns([6, 1, 1])
        with header_col1:
            mode = st.radio(
                "Answer mode",
                ["🤖 Agent", "⚡ Quick"],
                horizontal=True,
                help=(
                    "Agent: plans, searches, greps and reads files over several steps, then answers with sources. "
                    "Quick: a single retrieval + answer — faster, and lighter on the API rate limit."
                ),
            )
        with header_col2:
            if st.button("🗑️ Clear", help="Clear chat history", use_container_width=True):
                ss.chat_history = []
                ss.pending_question = None
                st.rerun()
        with header_col3:
            if ss.chat_history:
                chat_export = f"# Chat — {ss.repo_name}\n\n"
                for msg in ss.chat_history:
                    role = "**You**" if msg["role"] == "user" else "**Assistant**"
                    chat_export += f"{role}:\n{msg['content']}\n\n"
                    if msg.get("sources"):
                        chat_export += "Sources: " + ", ".join(msg["sources"]) + "\n\n"
                    chat_export += "---\n\n"
                st.download_button(
                    "📥 Export", chat_export, f"{ss.repo_name}_chat.md",
                    mime="text/markdown", use_container_width=True, help="Download chat as Markdown",
                )
            else:
                st.button("📥 Export", disabled=True, use_container_width=True, help="Chat is empty")

        # ── Welcome message (only when chat is empty) ──
        if not ss.chat_history:
            st.markdown(f"""
            <div class="chat-welcome">
                <h3>👋 Hi! I'm the codebase agent for <em>{html.escape(ss.repo_name)}</em></h3>
                <p>I search, grep and read the actual files before answering, and I list the files I used.
                Ask about architecture, how a feature works, where something is defined — or ask me to draw a diagram.</p>
            </div>
            """, unsafe_allow_html=True)

            starters = ss.suggested_questions + ["Draw a diagram of how a request flows through this project"]
            st.markdown("**💡 Try one of these questions:**")
            q_cols = st.columns(3)
            for idx, question in enumerate(starters):
                with q_cols[idx % 3]:
                    if st.button(f"💬 {question}", key=f"sq_{idx}", use_container_width=True):
                        ss.pending_question = question
                        st.rerun()
            st.markdown("---")

        # ── Display chat history ──
        for msg in ss.chat_history:
            with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
                if msg["role"] == "assistant":
                    show_steps(msg.get("steps", []))
                    render_rich_markdown(msg["content"])
                    show_sources(msg.get("sources", []))
                else:
                    st.markdown(msg["content"])

        # ── Pick up a question (typed, or from a suggestion button) ──
        active_question = None
        if ss.pending_question:
            active_question = ss.pending_question
            ss.pending_question = None
        if user_question := st.chat_input("Ask the agent about the repository..."):
            active_question = user_question

        # ── Answer it ──
        if active_question:
            history = list(ss.chat_history)
            ss.chat_history.append({"role": "user", "content": active_question})
            with st.chat_message("user", avatar="🧑‍💻"):
                st.markdown(active_question)

            with st.chat_message("assistant", avatar="🤖"):
                steps, sources, answer = [], [], ""
                try:
                    if mode == "🤖 Agent":
                        answer, steps, sources = answer_with_agent(active_question, history)
                    if not answer:
                        with st.spinner("🧠 Thinking..."):
                            answer, sources = ask_question_with_history(ss.retriever, active_question, history)
                except Exception as e:
                    # Agent failed (e.g. the model sent a malformed tool call):
                    # fall back to quick RAG so the user still gets an answer.
                    st.warning(f"The agent hit an error ({type(e).__name__}); answering in quick mode instead.")
                    try:
                        answer, sources = ask_question_with_history(ss.retriever, active_question, history)
                        steps = []
                    except Exception as e2:
                        answer = f"❌ Sorry, I couldn't answer that: {e2}"
            ss.chat_history.append({"role": "assistant", "content": answer, "steps": steps, "sources": sources})
            st.rerun()

else:
    # Show a placeholder when no repo has been analyzed yet
    st.markdown("---")
    cards = [
        ("📝", "Smart Summaries"),
        ("📊", "Rendered Diagrams"),
        ("🤖", "Codebase Agent"),
        ("📄", "README Generator"),
    ]
    for col, (icon, label) in zip(st.columns(len(cards)), cards):
        with col:
            st.markdown(f'<div class="metric-card"><h3>{icon}</h3><p>{label}</p></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.info("👆 Enter a GitHub repository URL above and click **Analyze** to get started!")
