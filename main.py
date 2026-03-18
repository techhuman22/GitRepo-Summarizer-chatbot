"""
main.py — CLI Entry Point for the GitHub Repository Summarizer.

Run this file to analyze a GitHub repository from the command line.

Usage:
    python main.py https://github.com/user/repo

This is the simplest way to use the tool. For a nicer UI, use:
    streamlit run app.py
"""

import sys
import os

from ingestion import clone_repo, load_repo_documents, chunk_documents
from retriever import build_vector_store, get_retriever, save_vector_store, load_vector_store, get_embeddings
from summarizer import generate_summary, generate_readme, generate_mermaid_diagram, detect_project_type, ask_question
from utils import get_repo_name, get_file_tree, highlight_important_files


def analyze_repo(url: str):
    """
    Run the complete analysis pipeline on a GitHub repository.

    Steps:
    1. Clone the repo (or use cached version)
    2. Load all files as documents
    3. Chunk the documents
    4. Build embeddings & vector store (or load from cache)
    5. Generate outputs using the LLM

    Args:
        url: GitHub repository URL.
    """
    repo_name = get_repo_name(url)
    print(f"\n{'='*60}")
    print(f"🔍 Analyzing: {repo_name}")
    print(f"{'='*60}\n")

    # ── Step 1: Clone the repository ──────────────────────────────
    repo_path = clone_repo(url)

    # ── Step 2: Show file tree & important files ──────────────────
    print(f"\n📁 Repository Structure:")
    print("-" * 40)
    tree = get_file_tree(repo_path)
    print(tree)

    # Find important files
    all_files = []
    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", "node_modules", "venv"}]
        for f in files:
            all_files.append(os.path.relpath(os.path.join(root, f), repo_path))

    important = highlight_important_files(all_files)
    if important:
        print("⭐ Important Files:")
        for f in important[:15]:  # Show top 15
            print(f"   • {f}")
        print()

    # ── Step 3: Load & chunk documents ────────────────────────────
    documents = load_repo_documents(repo_path)
    chunks = chunk_documents(documents)

    # ── Step 4: Build or load vector store ────────────────────────
    embeddings = get_embeddings()
    vector_store = load_vector_store(repo_name, embeddings)

    if vector_store is None:
        vector_store = build_vector_store(chunks, embeddings)
        save_vector_store(vector_store, repo_name)

    retriever = get_retriever(vector_store)

    # ── Step 5: Generate outputs ──────────────────────────────────

    # 5a. Detect project type
    print(f"\n{'='*60}")
    print("🏷️  PROJECT TYPE")
    print(f"{'='*60}")
    project_type = detect_project_type(retriever)
    print(project_type)

    # 5b. Generate summary
    print(f"\n{'='*60}")
    print("📝 REPOSITORY SUMMARY")
    print(f"{'='*60}")
    summary = generate_summary(retriever)
    print(summary)

    # 5c. Generate Mermaid diagram
    print(f"\n{'='*60}")
    print("📊 FLOW DIAGRAM (Mermaid.js)")
    print(f"{'='*60}")
    diagram = generate_mermaid_diagram(retriever)
    print(diagram)

    # 5d. Generate README
    print(f"\n{'='*60}")
    print("📄 GENERATED README.md")
    print(f"{'='*60}")
    readme = generate_readme(retriever)
    print(readme)

    # Save the generated README to a file
    output_dir = f"_output/{repo_name}"
    os.makedirs(output_dir, exist_ok=True)

    with open(f"{output_dir}/README.md", "w", encoding="utf-8") as f:
        f.write(readme)
    with open(f"{output_dir}/SUMMARY.md", "w", encoding="utf-8") as f:
        f.write(summary)
    with open(f"{output_dir}/DIAGRAM.md", "w", encoding="utf-8") as f:
        f.write(diagram)

    print(f"\n✅ Output saved to: {output_dir}/")

    # ── Step 6: Interactive Q&A ───────────────────────────────────
    print(f"\n{'='*60}")
    print("💬 INTERACTIVE Q&A (type 'quit' to exit)")
    print(f"{'='*60}")

    while True:
        question = input("\n❓ Ask a question about the repo: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            print("👋 Goodbye!")
            break
        if not question:
            continue

        answer = ask_question(retriever, question)
        print(f"\n💡 Answer:\n{answer}")


# ─── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python main.py <github-repo-url>")
        print("Example: python main.py https://github.com/tiangolo/fastapi")
        sys.exit(1)

    repo_url = sys.argv[1]
    analyze_repo(repo_url)
