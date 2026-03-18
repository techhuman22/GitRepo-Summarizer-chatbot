"""
summarizer.py — LLM Generation Module for the GitHub Repository Summarizer.

This module handles stage 5 of the RAG pipeline:
5. GENERATION: Use an LLM to generate summaries, READMEs, diagrams, and answer questions.

It uses the Groq API with Llama 3.3 70B — a fast, powerful, and free-tier LLM.
Each function creates an LCEL chain with a special prompt template.

Think of it like this:
    Retriever (relevant chunks) + Prompt Template + LLM → Generated Output
"""

import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

# Load environment variables (GROQ_API_KEY)
load_dotenv()


# ─── LLM Setup ────────────────────────────────────────────────────────────────

def get_llm():
    """
    Create and return the Groq LLM instance.

    We use Llama 3.3 70B via Groq's API because:
    - It's very fast (Groq has custom AI chips)
    - The free tier is generous (allows many requests)
    - Llama 3.3 70B is a top-tier open-source model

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
        model="llama-3.3-70b-versatile",
        temperature=0.3,   # Low temperature = more focused/consistent output
        groq_api_key=api_key,
    )


# ─── Helper to format retrieved docs ──────────────────────────────────────────

def _format_docs(docs):
    """Join retrieved document contents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


# ─── Helper to run a chain ─────────────────────────────────────────────────────

def _run_chain(retriever, prompt_template: str, query: str) -> str:
    """
    Internal helper: creates an LCEL chain and runs a query.

    How it works:
    1. The retriever fetches the most relevant chunks for the query.
    2. Those chunks are formatted and inserted into the prompt as {context}.
    3. The LLM reads the prompt + context and generates a response.

    Args:
        retriever:       The vector store retriever.
        prompt_template: A string template with {context} and {question} placeholders.
        query:           The question/instruction to send to the LLM.

    Returns:
        The LLM's response as a string.
    """
    llm = get_llm()

    prompt = ChatPromptTemplate.from_template(prompt_template)

    # LCEL chain: retriever → format docs → prompt → LLM → parse output
    chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    result = chain.invoke(query)
    return result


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
"""


def generate_summary(retriever) -> str:
    """
    Generate a comprehensive summary of the repository.

    Args:
        retriever: The vector store retriever.

    Returns:
        A structured summary string.
    """
    print("📝 Generating repository summary...")
    result = _run_chain(
        retriever,
        SUMMARY_PROMPT,
        "Analyze this repository and provide a comprehensive summary covering its purpose, architecture, tech stack, how it works, use cases, and key files."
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
License information.

Make the README professional, well-formatted, and ready to use on GitHub.
"""


def generate_readme(retriever) -> str:
    """
    Generate a professional README.md for the repository.

    Args:
        retriever: The vector store retriever.

    Returns:
        A complete README.md content string.
    """
    print("📄 Generating README.md...")
    result = _run_chain(
        retriever,
        README_PROMPT,
        "Create a complete, professional README.md file for this repository. Include all standard sections with accurate information from the codebase."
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
3. Use UNIQUE single-letter or short IDs for nodes (A, B, C... or IN, OUT, DB etc.).
4. Every node MUST have a label in square brackets: A["Label Here"]
5. Use --> for connections. Add link labels with |text| syntax: A -->|"sends data"| B
6. Group related nodes with subgraph blocks using quoted titles: subgraph "Section Name"
7. Use these shapes for variety:
   - ["Rectangle"] for processes
   - ("Rounded") for start/end points
   - {{"Hexagon"}} for decisions
   - [("Database")] for storage
8. Keep it to 8-15 nodes maximum — focus on the MAIN flow.
9. Define ALL connections AFTER all subgraph blocks, not inside them.
10. Do NOT use special characters like &, <, > inside labels — spell them out.
11. Each node label should be short (3-5 words max).

EXAMPLE OUTPUT FORMAT:
graph TD
    A("User Input") -->|"submits"| B["Process Request"]
    B --> C{{"Validate Data"}}
    C -->|"valid"| D["Transform Data"]
    C -->|"invalid"| E["Return Error"]
    D --> F[("Save to Database")]
    F --> G("Return Response")

    subgraph "Frontend"
        A
    end
    subgraph "Backend Logic"
        B
        C
        D
        E
    end
    subgraph "Storage"
        F
    end

Now generate a clean diagram for the repository described in the context above.
"""


def generate_mermaid_diagram(retriever) -> str:
    """
    Generate a Mermaid.js flow diagram of the repository's architecture.

    Args:
        retriever: The vector store retriever.

    Returns:
        A Mermaid.js diagram string.
    """
    print("📊 Generating flow diagram...")
    result = _run_chain(
        retriever,
        MERMAID_PROMPT,
        "Create a Mermaid.js flow diagram showing the complete architecture and data flow of this project. Show how components interact from start to finish."
    )
    print("✅ Flow diagram generated")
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


def detect_project_type(retriever) -> str:
    """
    Detect what type of project the repository is (ML, Web, API, etc.).

    Args:
        retriever: The vector store retriever.

    Returns:
        A string with the detected project type and reason.
    """
    print("🔍 Detecting project type...")
    result = _run_chain(
        retriever,
        PROJECT_TYPE_PROMPT,
        "What type of software project is this? Classify it based on the code and documentation."
    )
    print("✅ Project type detected")
    return result


# ─── Q&A System ────────────────────────────────────────────────────────────────

QA_PROMPT = """You are a helpful coding assistant. You have access to the source code and documentation of a GitHub repository. Answer the user's question based on the context provided.

Context from the repository:
{context}

User's question: {question}

Provide a clear, detailed answer. Reference specific files, functions, or code snippets when relevant. If you're not sure about something, say so — don't make things up.
"""

# Enhanced prompt that includes conversation history for follow-up questions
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
- If the question is a follow-up, use the conversation history for context.
- If you're not sure about something, say so honestly — don't make things up.
- Keep answers focused and concise but thorough.
"""


def ask_question(retriever, question: str) -> str:
    """
    Answer a question about the repository (simple, no history).

    Args:
        retriever: The vector store retriever.
        question:  The user's question about the repository.

    Returns:
        The LLM's answer as a string.
    """
    print(f"💬 Answering: {question}")
    result = _run_chain(retriever, QA_PROMPT, question)
    print("✅ Answer generated")
    return result


def ask_question_with_history(retriever, question: str, chat_history: list) -> str:
    """
    Answer a question about the repository with conversation memory.

    This builds the full conversation history into the prompt so the LLM
    can understand follow-up questions like "what about its tests?" or
    "can you explain that in more detail?".

    Args:
        retriever:    The vector store retriever.
        question:     The user's latest question.
        chat_history: List of dicts with 'role' and 'content' keys.

    Returns:
        The LLM's answer as a string.
    """
    # Format chat history into a readable string
    if chat_history:
        history_lines = []
        for msg in chat_history[-10:]:  # Keep last 10 messages to avoid token limits
            role = "User" if msg["role"] == "user" else "Assistant"
            history_lines.append(f"{role}: {msg['content']}")
        history_str = "\n".join(history_lines)
    else:
        history_str = "(No previous conversation)"

    # Build the chain manually with the extra history variable
    llm = get_llm()
    prompt = ChatPromptTemplate.from_template(QA_PROMPT_WITH_HISTORY)

    chain = (
        {
            "context": retriever | _format_docs,
            "question": RunnablePassthrough(),
            "chat_history": lambda _: history_str,
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    print(f"💬 Answering (with {len(chat_history)} history messages): {question}")
    result = chain.invoke(question)
    print("✅ Answer generated")
    return result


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


def generate_suggested_questions(retriever) -> list[str]:
    """
    Generate smart starter questions tailored to the analyzed repository.

    Args:
        retriever: The vector store retriever.

    Returns:
        A list of 5 suggested question strings.
    """
    print("💡 Generating suggested questions...")
    raw = _run_chain(
        retriever,
        SUGGESTED_QUESTIONS_PROMPT,
        "Suggest 5 interesting and specific questions a developer would ask about this repository.",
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
        questions = [
            "What is the main purpose of this project?",
            "How is the project structured?",
            "What technologies and frameworks does it use?",
            "How do I set up and run this project locally?",
            "What are the key files and their responsibilities?",
        ]

    print(f"✅ Generated {len(questions)} suggested questions")
    return questions[:5]
