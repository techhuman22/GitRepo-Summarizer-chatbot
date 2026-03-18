# 🔍 GitHub Repository Summarizer

> A RAG-powered tool that analyzes any GitHub repository and generates comprehensive summaries, READMEs, flow diagrams, and lets you ask questions about the codebase.

## 🚀 Overview

This project uses **Retrieval-Augmented Generation (RAG)** to understand GitHub repositories. It clones a repo, reads all the code and documentation, builds a searchable knowledge base, and uses an LLM to generate insights.

**What can it do?**
- 📝 Generate detailed summaries of any public repo
- 📄 Auto-generate professional README.md files
- 📊 Create architecture flow diagrams (Mermaid.js)
- 🏷️ Detect project type (ML / Web / API / CLI / etc.)
- ⭐ Highlight the most important files
- 💬 Answer questions about the codebase (interactive Q&A)

## ✨ Features

| Feature | Description |
|---|---|
| **Smart Summary** | Architecture, tech stack, how it works, use cases |
| **README Generator** | Professional, GitHub-ready README.md |
| **Flow Diagram** | Visual Mermaid.js architecture diagram |
| **Project Detection** | Classifies repo type automatically |
| **Important Files** | Highlights key files developers should look at first |
| **Interactive Q&A** | Ask anything about the repo and get answers |
| **Caching** | Caches cloned repos and embeddings for speed |
| **Streamlit UI** | Beautiful web interface with tabs and chat |

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| **LangChain** | RAG pipeline framework |
| **FAISS** | Vector store for similarity search |
| **HuggingFace** | Free local embeddings (`all-MiniLM-L6-v2`) |
| **Groq (Llama 3.3 70B)** | Fast LLM inference (free tier) |
| **GitPython** | Repository cloning |
| **Streamlit** | Web UI |
| **Python** | Core language |

## 🧠 RAG Pipeline Explained

```
Step 1: DATA INGESTION
    Clone the GitHub repo → Read all source files → Create Documents

Step 2: CHUNKING
    Split documents into 1500-char chunks with 200-char overlap
    (So the LLM can digest them in pieces)

Step 3: EMBEDDING
    Convert each chunk into a vector (list of numbers)
    Using HuggingFace's all-MiniLM-L6-v2 model (runs locally, free)

Step 4: VECTOR STORE
    Store all vectors in FAISS (Facebook AI Similarity Search)
    This lets us quickly find relevant chunks for any query

Step 5: RETRIEVAL
    Given a question, find the 8 most similar chunks from FAISS

Step 6: GENERATION
    Send the retrieved chunks + a prompt to Llama 3.3 70B via Groq
    The LLM generates summaries, READMEs, diagrams, or answers
```

## 📊 Flow Diagram

```mermaid
graph TD
    A[🔗 User inputs GitHub URL] --> B[📥 Clone Repository]
    B --> C[📄 Load Files as Documents]
    C --> D[🔪 Chunk Documents]
    D --> E[🧠 Generate Embeddings]
    E --> F[📊 Store in FAISS]
    F --> G[🔍 Retriever]
    G --> H{What to generate?}
    H --> I[📝 Summary]
    H --> J[📄 README.md]
    H --> K[📊 Mermaid Diagram]
    H --> L[💬 Q&A Answer]
    H --> M[🏷️ Project Type]
```

## 📦 Installation

### Prerequisites
- Python 3.10+
- Git
- A free [Groq API key](https://console.groq.com)

### Setup

```bash
# 1. Clone this project
git clone https://github.com/yourusername/reposummarizer.git
cd reposummarizer

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up your API key
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

## 🎮 Usage

### Option 1: Streamlit Web UI (Recommended)

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser, paste a GitHub URL, and click **Analyze**.

### Option 2: Command Line

```bash
python main.py https://github.com/tiangolo/fastapi
```

## 📁 Project Structure

```
reposummarizer/
├── app.py              # 🌐 Streamlit web UI
├── main.py             # 🖥️ CLI entry point
├── ingestion.py        # 📥 Repo cloning + document loading + chunking
├── retriever.py        # 🧠 Embeddings + FAISS vector store
├── summarizer.py       # 🤖 LLM chains (summary, README, diagram, QA)
├── utils.py            # 🔧 Helper functions
├── requirements.txt    # 📦 Dependencies
├── .env.example        # 🔑 API key template
└── README.md           # 📄 This file
```

## 📊 Example

**Input:**
```
https://github.com/tiangolo/fastapi
```

**Output includes:**
- ✅ Summary: Overview, architecture, tech stack, how it works, use cases
- ✅ README.md: Professional, ready to use on GitHub
- ✅ Flow Diagram: Mermaid.js architecture diagram
- ✅ Project Type: 🔧 Web Application (Backend / API)
- ✅ Important Files: `main.py`, `setup.py`, `requirements.txt`, etc.
- ✅ Q&A: "How does dependency injection work?" → detailed answer

## 🔧 Configuration

| Environment Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | ✅ | Your Groq API key ([get one free](https://console.groq.com)) |

## 🗺️ Future Improvements

- [ ] Support private repos (GitHub token auth)
- [ ] Add OpenAI / Anthropic as alternative LLM providers
- [ ] Multi-repo comparison
- [ ] Code quality analysis
- [ ] Dependency graph visualization
- [ ] Export to PDF
- [ ] GitHub Action for auto-generating READMEs

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
Built with ❤️ using LangChain · FAISS · Groq · Streamlit
</p>
