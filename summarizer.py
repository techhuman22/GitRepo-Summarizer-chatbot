"""
summarizer.py — LLM Generation Module for the GitHub Repository Summarizer.

This module handles stage 5 of the RAG pipeline:
5. GENERATION: Use an LLM to generate summaries, READMEs, diagrams, and answer questions.

It uses the Groq API (openai/gpt-oss-120b by default — set GROQ_MODEL to change it).
Each function creates an LCEL chain with a special prompt template.

Every prompt gets two kinds of context:
    1. A repo OVERVIEW — file tree, README and manifests (always included), so
       the model sees the whole project's shape, not just a few chunks.
    2. RETRIEVED CHUNKS — the code most relevant to the task, from FAISS.

Think of it like this:
    Overview + Retriever (relevant chunks) + Prompt Template + LLM → Generated Output
"""

import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_groq import ChatGroq

from utils import clean_mermaid

# Load environment variables (GROQ_API_KEY, GROQ_MODEL)
load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-120b"


# ─── LLM Setup ────────────────────────────────────────────────────────────────

def get_llm(temperature: float = 0.3):
    """
    Create and return the Groq LLM instance.

    We use an open-weight model (gpt-oss-120b) via Groq's API because:
    - It's very fast (Groq has custom AI chips)
    - The free tier is generous (allows many requests)
    - It supports tool calling, which the agent (agent.py) needs

    Make sure you have GROQ_API_KEY in your .env file!

    Returns:
        A ChatGroq LLM instance.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "❌ GROQ_API_KEY not found! "
            "Please create a .env file with your API key. "
            "Get one free at: https://console.groq.com"
        )

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", DEFAULT_MODEL),
        temperature=temperature,   # Low temperature = more focused/consistent output
        groq_api_key=api_key,
        max_retries=4,             # Retries with backoff on free-tier rate limits
    )


# ─── Repo Overview ────────────────────────────────────────────────────────────

_OVERVIEW_FILES = (
    "readme.md", "readme.rst", "readme.txt", "readme",
    "package.json", "requirements.txt", "pyproject.toml", "setup.py",
    "cargo.toml", "go.mod", "pom.xml", "build.gradle", "docker-compose.yml",
    "docker-compose.yaml", "dockerfile",
)


def build_repo_overview(repo_path: str, file_tree: str, important_files: list[str], max_chars: int = 5000) -> str:
    """
    Build a compact, always-included description of the whole repository.

    Retrieval alone only shows the model the ~8 chunks most similar to a
    query; for big repos that misses the overall structure. The overview
    fixes that with the file tree plus the start of the README and manifests.

    Args:
        repo_path:       Local path of the clone.
        file_tree:       Output of utils.get_file_tree.
        important_files: Output of utils.highlight_important_files.
        max_chars:       Budget for the whole overview (keeps token use low).
    """
    parts = [f"## File tree\n{file_tree[:2000]}"]
    budget = max_chars - len(parts[0])

    # Top-level overview files first, in the order of _OVERVIEW_FILES.
    def rank(path: str) -> tuple:
        name = os.path.basename(path).lower()
        return (path.count("/"), _OVERVIEW_FILES.index(name) if name in _OVERVIEW_FILES else 99)

    for rel in sorted(important_files, key=rank):
        if budget <= 300:
            break
        if os.path.basename(rel).lower() not in _OVERVIEW_FILES:
            continue
        try:
            with open(os.path.join(repo_path, rel), "r", encoding="utf-8", errors="ignore") as f:
                text = f.read(min(2500, budget))
        except OSError:
            continue
        block = f"## {rel}\n{text.strip()}"
        parts.append(block)
        budget -= len(block)

    return "\n\n".join(parts)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _format_docs(docs):
    """Join retrieved document contents into a single string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def _sources(docs) -> list[str]:
    """Unique source files of the retrieved docs, in retrieval order."""
    seen = []
    for doc in docs:
        src = doc.metadata.get("source")
        if src and src not in seen:
            seen.append(src)
    return seen


def _context_runnable(retriever, overview: str):
    """retriever → 'overview + relevant chunks' string."""
    def combine(docs):
        chunks = _format_docs(docs)
        if overview:
            return f"# Repository overview\n{overview}\n\n# Relevant code\n{chunks}"
        return chunks
    return retriever | RunnableLambda(combine)


def _run_chain(retriever, prompt_template: str, query: str, overview: str = "", temperature: float = 0.3) -> str:
    """
    Internal helper: creates an LCEL chain and runs a query.

    How it works:
    1. The retriever fetches the most relevant chunks for the query.
    2. Overview + chunks are inserted into the prompt as {context}.
    3. The LLM reads the prompt + context and generates a response.

    Args:
        retriever:       The vector store retriever.
        prompt_template: A string template with {context} and {question} placeholders.
        query:           The question/instruction to send to the LLM.
        overview:        Output of build_repo_overview (optional).

    Returns:
        The LLM's response as a string.
    """
    prompt = ChatPromptTemplate.from_template(prompt_template)

    # LCEL chain: retriever → overview + chunks → prompt → LLM → parse output
    chain = (
        {"context": _context_runnable(retriever, overview), "question": RunnablePassthrough()}
        | prompt
        | get_llm(temperature)
        | StrOutputParser()
    )
    return chain.invoke(query)


# ─── Summary Generation ───────────────────────────────────────────────────────

SUMMARY_PROMPT = """You are an expert software analyst. Based on the following code and documentation from a GitHub repository, provide a comprehensive summary.

Context from the repository:
{context}

Instruction: {question}

Please provide a well-structured summary with the following sections:

## 📝 Project Overview
A clear, concise description of what this project does.

## 🏗️ Architecture & Key Components
Explain the main components, their responsibilities, and how they interact.

## 🛠️ Tech Stack
List all technologies, frameworks, libraries, and tools used.

## 🔄 How It Works (Step-by-Step Flow)
Explain the step-by-step flow of how the project works, from input to output.

## 🎯 Use Cases & Real-World Applications
Describe practical scenarios where this project would be useful.

## 📁 Key Files & Their Roles
List the most important files and what each one does.

Be specific and reference actual code, filenames, and technologies found in the repository.
Only describe what the context supports; do not invent files or features.
"""


def generate_summary(retriever, overview: str = "") -> str:
    """Generate a comprehensive, structured summary of the repository."""
    print("📝 Generating repository summary...")
    result = _run_chain(
        retriever,
        SUMMARY_PROMPT,
        "Analyze this repository and provide a comprehensive summary covering its purpose, architecture, tech stack, how it works, use cases, and key files.",
        overview,
    )
    print("✅ Summary generated")
    return result


# ─── README Generation ─────────────────────────────────────────────────────────

README_PROMPT = """You are a technical writer creating a professional README.md for a GitHub repository. Based on the following code and documentation, generate a complete README.

Context from the repository:
{context}

Instruction: {question}

Generate a professional README.md in Markdown format with these sections:

# [Project Name]

[One-line description]

## 🚀 Overview
A compelling description of the project.

## ✨ Features
- List key features with brief descriptions

## 🛠️ Tech Stack
| Technology | Purpose |
|---|---|
| ... | ... |

## 📦 Installation

```bash
# Step-by-step installation commands
```

## 🎮 Usage

```bash
# How to run the project
```

## 📁 Project Structure
```
Show the directory structure
```

## 🔧 Configuration
Explain any configuration needed.

## 📊 Example
Show an example input and output.

## 🗺️ Roadmap / Future Improvements
- List potential improvements

## 🤝 Contributing
Brief contributing guidelines.

## 📄 License
License information (say "Not specified" if the repository has no license file).

Make the README professional, well-formatted, and ready to use on GitHub.
Use real commands, file names and environment variables from the context.
"""


def generate_readme(retriever, overview: str = "") -> str:
    """Generate a professional README.md for the repository."""
    print("📄 Generating README.md...")
    result = _run_chain(
        retriever,
        README_PROMPT,
        "Create a complete, professional README.md file for this repository. Include all standard sections with accurate information from the codebase.",
        overview,
    )
    print("✅ README generated")
    return result


# ─── Mermaid Diagram Generation ────────────────────────────────────────────────

MERMAID_PROMPT = """You are a software architect creating a clean, visually appealing Mermaid.js flowchart.

Context from the repository:
{context}

Instruction: {question}

STRICT OUTPUT RULES — follow these EXACTLY:
1. Output ONLY the raw Mermaid code. NO markdown fences (no ```mermaid), NO explanations, NO text before or after.
2. Start directly with "graph TD" on the first line.
3. Use UNIQUE short IDs for nodes (A, B, C... or IN, OUT, DB etc.).
4. Every node MUST have a quoted label: A["Label Here"]
5. Use --> for connections. Add link labels with |text| syntax: A -->|"sends data"| B
6. Group related nodes with subgraph blocks using an ID and a quoted title: subgraph UI["Frontend"]
7. Use these shapes for variety:
   - ["Rectangle"] for processes
   - ("Rounded") for start/end points
   - {{"Decision"}} for decisions
   - [("Database")] for storage
8. Keep it to 8-15 nodes maximum — focus on the MAIN flow.
9. Define nodes inside subgraphs first, then write ALL connections after the last "end".
10. Do NOT use special characters like &, <, >, ", ( or ) inside labels — spell them out.
11. Each node label should be short (3-5 words max).
12. Only include components that really exist in the context.

EXAMPLE OUTPUT FORMAT:
graph TD
    subgraph UI["Frontend"]
        A("User Input")
    end
    subgraph CORE["Backend Logic"]
        B["Process Request"]
        C{{"Validate Data"}}
        D["Transform Data"]
        E["Return Error"]
    end
    subgraph STORE["Storage"]
        F[("Save to Database")]
    end
    G("Return Response")
    A -->|"submits"| B
    B --> C
    C -->|"valid"| D
    C -->|"invalid"| E
    D --> F
    F --> G

Now generate a clean diagram for the repository described in the context above.
"""

SEQUENCE_PROMPT = """You are a software architect drawing a Mermaid.js sequence diagram of this project's main runtime flow.

Context from the repository:
{context}

Instruction: {question}

STRICT OUTPUT RULES — follow these EXACTLY:
1. Output ONLY raw Mermaid code. NO markdown fences, NO explanations.
2. The first line must be exactly: sequenceDiagram
3. Declare 3-7 participants first, with short IDs and readable names: participant U as User
4. Use ->> for calls and -->> for responses: U->>A: Submits URL
5. Use at most 16 messages. Message text must be short and must NOT contain ; # or :
6. You may use one "loop" or "alt" block, closed with "end".
7. Only show components and calls that really exist in the context.

Now generate the sequence diagram.
"""

DIAGRAM_KINDS = {
    "architecture": (
        MERMAID_PROMPT,
        "Create a Mermaid.js flow diagram showing the complete architecture and data flow of this project. Show how components interact from start to finish.",
    ),
    "sequence": (
        SEQUENCE_PROMPT,
        "Create a sequence diagram of what happens at runtime when a user uses the main feature of this project, from first request to final result.",
    ),
}


def generate_mermaid_diagram(retriever, overview: str = "", kind: str = "architecture") -> str:
    """
    Generate a Mermaid.js diagram of the repository.

    Args:
        retriever: The vector store retriever.
        overview:  Output of build_repo_overview (optional).
        kind:      "architecture" (flowchart) or "sequence" (sequence diagram).

    Returns:
        Clean Mermaid code (no fences or extra prose), ready to render.
    """
    prompt, query = DIAGRAM_KINDS[kind]
    print(f"📊 Generating {kind} diagram...")
    result = clean_mermaid(_run_chain(retriever, prompt, query, overview, temperature=0.1))
    print("✅ Diagram generated")
    return result


# ─── Project Type Detection ────────────────────────────────────────────────────

PROJECT_TYPE_PROMPT = """You are a software analyst. Based on the following code and documentation, determine the type of this project.

Context from the repository:
{context}

Instruction: {question}

Classify the project into ONE of these categories:
- 🤖 Machine Learning / AI
- 🌐 Web Application (Frontend)
- 🔧 Web Application (Backend / API)
- 🌐 Full-Stack Web Application
- 📱 Mobile Application
- 📦 Library / Package
- 🖥️ CLI Tool
- 🎮 Game
- 📊 Data Science / Analytics
- 🔌 DevOps / Infrastructure
- 📝 Documentation
- 🧪 Other

Respond with ONLY:
1. The category emoji and name
2. A one-sentence explanation of why

Format:
**Type:** [emoji] [category name]
**Reason:** [one sentence explanation]
"""


def detect_project_type(retriever, overview: str = "") -> str:
    """Detect what type of project the repository is (ML, Web, API, etc.)."""
    print("🔍 Detecting project type...")
    result = _run_chain(
        retriever,
        PROJECT_TYPE_PROMPT,
        "What type of software project is this? Classify it based on the code and documentation.",
        overview,
        temperature=0.0,
    )
    print("✅ Project type detected")
    return result


# ─── Q&A System (quick RAG mode) ───────────────────────────────────────────────
#
# This is the fast, single-step mode: retrieve once, answer once.
# The agent in agent.py is the multi-step mode that can read files and search.

QA_PROMPT_WITH_HISTORY = """You are a helpful, expert coding assistant having a conversation about a GitHub repository. You have access to the source code and documentation.

Context from the repository:
{context}

Previous conversation:
{chat_history}

User's latest question: {question}

Guidelines:
- Provide a clear, well-structured answer using Markdown formatting.
- Reference specific **files**, **functions**, **classes**, or **code snippets** when relevant.
- Use code blocks (```) with the appropriate language for any code you show.
- If asked for a diagram, return it in a ```mermaid code block.
- If the question is a follow-up, use the conversation history for context.
- If you're not sure about something, say so honestly — don't make things up.
- Keep answers focused and concise but thorough.
"""


def _format_history(chat_history: list) -> str:
    if not chat_history:
        return "(No previous conversation)"
    lines = []
    for msg in chat_history[-10:]:  # Keep last 10 messages to avoid token limits
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def ask_question_with_history(retriever, question: str, chat_history: list) -> tuple[str, list[str]]:
    """
    Answer a question about the repository with conversation memory.

    This builds the conversation history into the prompt so the LLM can
    understand follow-ups like "what about its tests?".

    Args:
        retriever:    The vector store retriever.
        question:     The user's latest question.
        chat_history: List of dicts with 'role' and 'content' keys.

    Returns:
        (answer, sources) — sources are the files the answer was based on.
    """
    # Retrieve once, so the same docs feed the prompt and the sources list.
    docs = retriever.invoke(question)

    prompt = ChatPromptTemplate.from_template(QA_PROMPT_WITH_HISTORY)
    chain = prompt | get_llm() | StrOutputParser()

    print(f"💬 Answering (with {len(chat_history)} history messages): {question}")
    answer = chain.invoke({
        "context": _format_docs(docs),
        "chat_history": _format_history(chat_history),
        "question": question,
    })
    print("✅ Answer generated")
    return answer, _sources(docs)


def ask_question(retriever, question: str) -> str:
    """Answer a single question about the repository (no history)."""
    answer, _ = ask_question_with_history(retriever, question, [])
    return answer


# ─── Suggested Questions ───────────────────────────────────────────────────────

SUGGESTED_QUESTIONS_PROMPT = """You are analyzing a GitHub repository. Based on the code and documentation provided, suggest exactly 5 interesting questions a developer would want to ask about this repository.

Context from the repository:
{context}

Instruction: {question}

Return ONLY a numbered list of 5 questions, one per line. Each question should be:
- Specific to THIS repository (reference actual technologies, features, or components)
- Useful for understanding the codebase
- Varied in scope (mix of architecture, usage, implementation, and troubleshooting questions)

Format (no extra text, no intro, no explanation):
1. [question]
2. [question]
3. [question]
4. [question]
5. [question]
"""

FALLBACK_QUESTIONS = [
    "What is the main purpose of this project?",
    "How is the project structured?",
    "What technologies and frameworks does it use?",
    "How do I set up and run this project locally?",
    "What are the key files and their responsibilities?",
]


def generate_suggested_questions(retriever, overview: str = "") -> list[str]:
    """Generate 5 starter questions tailored to the analyzed repository."""
    print("💡 Generating suggested questions...")
    raw = _run_chain(
        retriever,
        SUGGESTED_QUESTIONS_PROMPT,
        "Suggest 5 interesting and specific questions a developer would ask about this repository.",
        overview,
    )

    # Parse the numbered list
    questions = []
    for line in raw.strip().splitlines():
        line = line.strip()
        if line and line[0].isdigit():
            # Remove the number prefix (e.g., "1. ", "2) ")
            cleaned = line.lstrip("0123456789.)- ").strip()
            if cleaned:
                questions.append(cleaned)

    # Fallback if parsing failed
    if len(questions) < 3:
        questions = list(FALLBACK_QUESTIONS)

    print(f"✅ Generated {len(questions)} suggested questions")
    return questions[:5]
