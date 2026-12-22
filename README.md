# 🔍 GitHub Repository Summarizer

> A RAG + agentic AI tool that analyzes any public GitHub repository: it writes summaries and READMEs, draws architecture diagrams, and answers questions with an agent that searches and reads the code before it answers.

## 🚀 Overview

The project combines two ways of using an LLM on a codebase:

1. **RAG pipeline**: clone the repo, chunk and embed every source file into FAISS, and retrieve the relevant code for each task (summary, README, diagrams).
2. **Codebase agent (LangGraph)**: a tool-calling agent that decides which step to take next. It can do semantic search, grep, find files, list folders and read files, and it repeats until it has the evidence for an answer. Each step is shown live in the UI, and every answer lists the files it came from.

**What can it do?**
- 📝 Generate a detailed summary of any public repo
- 📄 Write a professional README.md
- 📊 Draw diagrams, rendered right in the app:
  - 🏗️ **Architecture flowchart** (LLM)
  - 🔁 **Runtime sequence diagram** (LLM)
  - 🕸️ **Module dependency graph** built from real `import` statements, so it is always accurate
- 🤖 Answer questions with the **codebase agent**, including "draw a diagram of…" requests
- 🏷️ Detect the project type, and highlight the most important files

## ✨ Features

| Feature | Description |
|---|---|
| **Codebase Agent** | LangGraph agent with 5 sandboxed tools, live step view, file citations and sources |
| **Quick Q&A mode** | Single-step RAG answer with sources; faster and lighter on rate limits |
| **Smart Summary** | Architecture, tech stack, how it works, use cases, key files |
| **README Generator** | GitHub-ready README.md, previewed or shown as Markdown source |
| **Rendered Diagrams** | Mermaid.js diagrams with zoom, an in-app editor, `.mmd` download and "Open in Mermaid Live" (PNG/SVG export) |
| **Dependency Graph** | Python and JS/TS imports turned into a diagram without any LLM call |
| **Repo Overview Context** | File tree, README and manifests go into every prompt, so large repos are understood as a whole |
| **Commit-aware Caching** | Clones are refreshed with `git fetch`; FAISS indexes are cached per commit, so new pushes are picked up |
| **Streamlit UI** | Tabs for summary, README, diagrams and agent chat; chat export to Markdown |

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| **LangGraph** | Agent loop (agent ⇄ tools state graph) |
| **LangChain** | LCEL chains, tool definitions, retrievers |
| **FAISS** | Vector store for similarity search (MMR retrieval) |
| **HuggingFace** | Free local embeddings (`all-MiniLM-L6-v2`) |
| **Groq** | Fast LLM inference with tool calling (default `openai/gpt-oss-120b`) |
| **GitPython** | Repository cloning and refreshing |
| **Mermaid.js** | Diagram rendering |
| **Streamlit** | Web UI |
| **pytest** | Tests for the tools, the agent loop and the utilities |

## 🤖 How the Agent Works

```mermaid
graph LR
    Q("User question") --> A["Agent - LLM with tools"]
    A -->|"tool calls"| T["Tools"]
    T -->|"results"| A
    A -->|"enough evidence"| R("Answer + sources")
    subgraph TOOLS["Sandboxed repo tools"]
        T1["search_code"]
        T2["grep_repo"]
        T3["find_files"]
        T4["list_directory"]
        T5["read_file"]
    end
    T --- TOOLS
```

- **search_code**: semantic search over the FAISS index
- **grep_repo**: exact or regex search, returns `path:line: text`
- **find_files** / **list_directory**: explore the repo structure
- **read_file**: read a file or a line range, with line numbers

**Safety limits:** every path is resolved inside the cloned repo (`../` and `.git` are refused). There are at most 6 tool rounds per question, after which the agent must answer with what it has. Tool output is truncated. A tool error goes back to the model so it can correct itself, and if the agent fails completely, the app falls back to quick RAG mode.

## 🧠 RAG Pipeline

```
1. INGESTION   Clone (or refresh) the repo → read every source/doc file → Documents
2. CHUNKING    1500-char chunks, 200 overlap, split at class/def boundaries first
3. EMBEDDING   all-MiniLM-L6-v2, locally on CPU (free)
4. STORAGE     FAISS index, cached on disk per commit
5. RETRIEVAL   MMR: the 8 most relevant and varied chunks per task
6. GENERATION  Repo overview + retrieved chunks + task prompt → LLM
```

## 📊 Architecture

```mermaid
graph TD
    U("GitHub URL") --> I["ingestion.py - clone and load"]
    I --> R["retriever.py - embed and FAISS"]
    I --> D["utils.py - dependency graph"]
    R --> S["summarizer.py - summary, README, diagrams"]
    R --> G["agent.py - LangGraph agent"]
    S --> UI["app.py - Streamlit UI"]
    G --> UI
    D --> UI
```

## 📦 Installation

### Prerequisites
- Python 3.10+
- Git
- A free [Groq API key](https://console.groq.com)

### Setup

```bash
# 1. Clone this project
git clone https://github.com/techhuman22/GitRepo-Summarizer-chatbot.git
cd GitRepo-Summarizer-chatbot

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up your API key
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

## 🎮 Usage

### Option 1: Streamlit Web UI (recommended)

```bash
streamlit run app.py
```

Open `http://localhost:8501`, paste a GitHub URL and click **Analyze**. Then:
- **📊 Diagrams**: switch between architecture, sequence and dependency diagrams; edit them, or open them in Mermaid Live to export
- **🤖 Ask the Agent**: ask anything, and watch the agent's steps live. Switch to **⚡ Quick** for single-step answers.

### Option 2: Command Line

```bash
python main.py https://github.com/tiangolo/fastapi           # agent Q&A
python main.py https://github.com/tiangolo/fastapi --quick   # single-step RAG Q&A
```

Outputs are saved to `_output/<owner>__<repo>/` (README.md, SUMMARY.md, DIAGRAMS.md).

### Running the tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a scripted fake LLM, so they need no API key.

## 📁 Project Structure

```
reposummarizer/
├── app.py               # 🌐 Streamlit web UI (tabs, diagram rendering, agent chat)
├── main.py              # 🖥️ CLI entry point
├── agent.py             # 🤖 LangGraph codebase agent + sandboxed repo tools
├── ingestion.py         # 📥 Clone/refresh repos, load files, chunking
├── retriever.py         # 🧠 Embeddings, FAISS, per-commit index cache
├── summarizer.py        # ✍️ LLM chains: summary, README, diagrams, quick Q&A
├── utils.py             # 🔧 URL parsing, file tree, dependency graph, Mermaid cleanup
├── tests/               # 🧪 pytest suite
├── requirements.txt     # 📦 Dependencies
├── requirements-dev.txt # 📦 + test dependencies
├── .env.example         # 🔑 API key template
└── README.md            # 📄 This file
```

## 🔧 Configuration

| Environment Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | ✅ | Your Groq API key ([get one free](https://console.groq.com)) |
| `GROQ_MODEL` | ❌ | Groq model to use (default `openai/gpt-oss-120b`). It must support tool calling for the agent. |

> **Free-tier note:** Groq's free tier is limited to about 8,000 tokens per minute and 100 requests per day per model. Analysis makes 4 LLM calls, and each agent question makes 2–7. If you hit the per-minute limit, the app waits and retries automatically. **⚡ Quick** mode uses a single call.

## 🗺️ Future Improvements

- [ ] Support private repos (GitHub token auth)
- [ ] Support more LLM providers (e.g. OpenAI)
- [ ] Multi-agent analysis (architecture, security and code-quality specialists)
- [ ] Multi-repo comparison
- [ ] Export to PDF
- [ ] GitHub Action for auto-generating READMEs

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is open source under the MIT License.

---

<p align="center">
Built with ❤️ using LangGraph · LangChain · FAISS · Groq · Streamlit
</p>
