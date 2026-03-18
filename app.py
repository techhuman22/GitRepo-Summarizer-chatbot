"""
app.py — Streamlit Web UI for the GitHub Repository Summarizer.

Run with:
    streamlit run app.py

This provides a beautiful web interface for analyzing GitHub repositories.
"""

import streamlit as st
import os

from ingestion import clone_repo, load_repo_documents, chunk_documents
from retriever import build_vector_store, get_retriever, save_vector_store, load_vector_store, get_embeddings
from summarizer import generate_summary, generate_readme, generate_mermaid_diagram, detect_project_type, ask_question_with_history, generate_suggested_questions
from utils import get_repo_name, get_file_tree, highlight_important_files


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
    /* Main header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        color: white;
        font-size: 2.2rem;
        margin-bottom: 0.5rem;
    }
    .main-header p {
        color: rgba(255,255,255,0.9);
        font-size: 1.1rem;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.2rem;
        border-radius: 10px;
        text-align: center;
        border: 1px solid #e2e8f0;
    }
    .metric-card h3 {
        margin: 0;
        font-size: 1.5rem;
        color: #4a5568;
    }
    .metric-card p {
        margin: 0;
        color: #718096;
        font-size: 0.9rem;
    }

    /* Sidebar styling */
    .sidebar-section {
        background: #f7fafc;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        border-left: 4px solid #667eea;
    }

    /* Tab content padding */
    .stTabs [data-baseweb="tab-panel"] {
        padding-top: 1rem;
    }

    /* Code block styling */
    .stCodeBlock {
        border-radius: 8px;
    }

    /* ─── Chat Styling ─── */
    .chat-welcome {
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
        border: 1px solid #667eea30;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        text-align: center;
    }
    .chat-welcome h3 {
        color: #667eea;
        margin-bottom: 0.3rem;
    }
    .chat-welcome p {
        color: #718096;
        font-size: 0.95rem;
        margin: 0;
    }

    .suggested-q-btn > button {
        background: linear-gradient(135deg, #f0f4ff 0%, #e8ecf7 100%) !important;
        border: 1px solid #667eea40 !important;
        color: #4a5568 !important;
        border-radius: 20px !important;
        padding: 0.4rem 1rem !important;
        font-size: 0.85rem !important;
        transition: all 0.2s ease !important;
        text-align: left !important;
        width: 100% !important;
    }
    .suggested-q-btn > button:hover {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border-color: transparent !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3) !important;
    }

    .chat-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.5rem 0;
        margin-bottom: 0.5rem;
        border-bottom: 1px solid #e2e8f0;
    }
    .chat-header h3 {
        margin: 0;
        color: #4a5568;
    }
</style>
""", unsafe_allow_html=True)


# ─── Header ───────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🔍 GitHub Repository Summarizer</h1>
    <p>Powered by RAG · LangChain · Llama 3.3 70B · FAISS</p>
</div>
""", unsafe_allow_html=True)


# ─── Initialize Session State ─────────────────────────────────────────────────

# Session state keeps data between reruns so you can switch tabs without re-analyzing
if "analyzed" not in st.session_state:
    st.session_state.analyzed = False
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "repo_path" not in st.session_state:
    st.session_state.repo_path = None
if "repo_name" not in st.session_state:
    st.session_state.repo_name = None
if "summary" not in st.session_state:
    st.session_state.summary = None
if "readme" not in st.session_state:
    st.session_state.readme = None
if "diagram" not in st.session_state:
    st.session_state.diagram = None
if "project_type" not in st.session_state:
    st.session_state.project_type = None
if "file_tree" not in st.session_state:
    st.session_state.file_tree = None
if "important_files" not in st.session_state:
    st.session_state.important_files = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "suggested_questions" not in st.session_state:
    st.session_state.suggested_questions = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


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

if analyze_btn and repo_url:
    # Reset previous analysis
    st.session_state.analyzed = False
    st.session_state.chat_history = []

    try:
        with st.status("🔍 Analyzing repository...", expanded=True) as status:
            # Step 1: Clone
            st.write("📥 Cloning repository...")
            repo_path = clone_repo(repo_url)
            repo_name = get_repo_name(repo_url)
            st.session_state.repo_path = repo_path
            st.session_state.repo_name = repo_name

            # Step 2: File tree & important files
            st.write("📁 Scanning file structure...")
            st.session_state.file_tree = get_file_tree(repo_path)

            all_files = []
            for root, dirs, files in os.walk(repo_path):
                dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", "node_modules", "venv"}]
                for f in files:
                    all_files.append(os.path.relpath(os.path.join(root, f), repo_path))
            st.session_state.important_files = highlight_important_files(all_files)

            # Step 3: Load documents
            st.write("📄 Loading documents...")
            documents = load_repo_documents(repo_path)

            # Step 4: Chunk
            st.write("🔪 Chunking documents...")
            chunks = chunk_documents(documents)

            # Step 5: Embeddings & vector store
            st.write("🧠 Building embeddings (this may take a moment)...")
            embeddings = get_embeddings()
            vector_store = load_vector_store(repo_name, embeddings)

            if vector_store is None:
                vector_store = build_vector_store(chunks, embeddings)
                save_vector_store(vector_store, repo_name)

            retriever = get_retriever(vector_store)
            st.session_state.retriever = retriever

            # Step 6: Detect project type
            st.write("🏷️ Detecting project type...")
            st.session_state.project_type = detect_project_type(retriever)

            # Step 7: Generate summary
            st.write("📝 Generating summary...")
            st.session_state.summary = generate_summary(retriever)

            # Step 8: Generate diagram
            st.write("📊 Generating flow diagram...")
            st.session_state.diagram = generate_mermaid_diagram(retriever)

            # Step 9: Generate README
            st.write("📄 Generating README...")
            st.session_state.readme = generate_readme(retriever)

            # Step 10: Generate suggested questions for chatbot
            st.write("💡 Preparing smart Q&A suggestions...")
            st.session_state.suggested_questions = generate_suggested_questions(retriever)

            status.update(label="✅ Analysis complete!", state="complete", expanded=False)

        st.session_state.analyzed = True

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        st.info("💡 Make sure you have a valid GROQ_API_KEY in your .env file and the repo URL is correct.")

elif analyze_btn and not repo_url:
    st.warning("⚠️ Please enter a GitHub repository URL.")


# ─── Results Section ───────────────────────────────────────────────────────────

if st.session_state.analyzed:

    # ── Sidebar ──────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"### 📦 {st.session_state.repo_name}")

        # Project type
        if st.session_state.project_type:
            st.markdown(f"""<div class="sidebar-section">
                <strong>Project Type</strong><br>
                {st.session_state.project_type}
            </div>""", unsafe_allow_html=True)

        # Important files
        if st.session_state.important_files:
            st.markdown("### ⭐ Important Files")
            for f in st.session_state.important_files[:15]:
                st.markdown(f"- `{f}`")

        # File tree
        st.markdown("### 📁 File Structure")
        st.code(st.session_state.file_tree, language="text")

    # ── Main Content Tabs ─────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📝 Summary",
        "📄 README",
        "📊 Flow Diagram",
        "💬 Q&A Chat",
    ])

    # Summary tab
    with tab1:
        st.markdown(st.session_state.summary)

        # Download button
        st.download_button(
            "⬇️ Download Summary",
            st.session_state.summary,
            f"{st.session_state.repo_name}_summary.md",
            mime="text/markdown",
        )

    # README tab
    with tab2:
        st.markdown(st.session_state.readme)

        # Download button
        st.download_button(
            "⬇️ Download README.md",
            st.session_state.readme,
            "README.md",
            mime="text/markdown",
        )

    # Flow Diagram tab
    with tab3:
        st.markdown("### 📊 Architecture Flow Diagram")
        st.markdown(st.session_state.diagram)

        # Also show raw mermaid code
        with st.expander("🔧 View raw Mermaid.js code"):
            st.code(st.session_state.diagram, language="markdown")

        st.download_button(
            "⬇️ Download Diagram",
            st.session_state.diagram,
            f"{st.session_state.repo_name}_diagram.md",
            mime="text/markdown",
        )

    # Q&A Chat tab
    with tab4:
        # ── Chat Header with action buttons ──
        header_col1, header_col2, header_col3 = st.columns([6, 1, 1])
        with header_col1:
            st.markdown("### 💬 Ask anything about this repository")
        with header_col2:
            if st.button("🗑️ Clear", help="Clear chat history", use_container_width=True):
                st.session_state.chat_history = []
                st.session_state.pending_question = None
                st.rerun()
        with header_col3:
            # Export chat as markdown
            if st.session_state.chat_history:
                chat_export = f"# Chat — {st.session_state.repo_name}\n\n"
                for msg in st.session_state.chat_history:
                    role = "**You**" if msg["role"] == "user" else "**Assistant**"
                    chat_export += f"{role}:\n{msg['content']}\n\n---\n\n"
                st.download_button(
                    "📥 Export",
                    chat_export,
                    f"{st.session_state.repo_name}_chat.md",
                    mime="text/markdown",
                    use_container_width=True,
                    help="Download chat as Markdown",
                )
            else:
                st.button("📥 Export", disabled=True, use_container_width=True, help="Chat is empty")

        # ── Welcome message (only when chat is empty) ──
        if not st.session_state.chat_history:
            st.markdown(f"""
            <div class="chat-welcome">
                <h3>👋 Hi! I'm your repo assistant for <em>{st.session_state.repo_name}</em></h3>
                <p>Ask me anything about the codebase — architecture, how features work, setup instructions, or specific files.</p>
            </div>
            """, unsafe_allow_html=True)

            # ── Suggested starter questions ──
            if st.session_state.suggested_questions:
                st.markdown("**💡 Try one of these questions:**")
                q_cols = st.columns(min(len(st.session_state.suggested_questions), 3))
                for idx, question in enumerate(st.session_state.suggested_questions):
                    col = q_cols[idx % len(q_cols)]
                    with col:
                        with st.container():
                            st.markdown('<div class="suggested-q-btn">', unsafe_allow_html=True)
                            if st.button(f"💬 {question}", key=f"sq_{idx}", use_container_width=True):
                                st.session_state.pending_question = question
                                st.rerun()
                            st.markdown('</div>', unsafe_allow_html=True)
                st.markdown("---")

        # ── Display chat history ──
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
                st.markdown(msg["content"])

        # ── Handle pending question (from suggested question buttons) ──
        active_question = None
        if st.session_state.pending_question:
            active_question = st.session_state.pending_question
            st.session_state.pending_question = None

        # ── Chat input ──
        if user_question := st.chat_input("Ask a question about the repository..."):
            active_question = user_question

        # ── Process the active question ──
        if active_question:
            # Add user message
            st.session_state.chat_history.append({"role": "user", "content": active_question})
            with st.chat_message("user", avatar="🧑‍💻"):
                st.markdown(active_question)

            # Generate answer with conversation memory
            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("🧠 Thinking..."):
                    answer = ask_question_with_history(
                        st.session_state.retriever,
                        active_question,
                        st.session_state.chat_history[:-1],  # exclude current question
                    )
                st.markdown(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.rerun()

else:
    # Show a placeholder when no repo has been analyzed yet
    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>📝</h3>
            <p>Smart Summaries</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>📊</h3>
            <p>Flow Diagrams</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>💬</h3>
            <p>Interactive Q&A</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.info("👆 Enter a GitHub repository URL above and click **Analyze** to get started!")


# ─── Footer ───────────────────────────────────────────────────────────────────


