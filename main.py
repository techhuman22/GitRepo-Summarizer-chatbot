"""
main.py — CLI Entry Point for the GitHub Repository Summarizer.

Run this file to analyze a GitHub repository from the command line.

Usage:
    python main.py https://github.com/user/repo
    python main.py https://github.com/user/repo --quick   # single-step RAG Q&A instead of the agent

For the full UI (rendered diagrams, live agent steps), use:
    streamlit run app.py
"""

import argparse
import os
import sys

# Windows consoles and pipes default to cp1252, which can't print emoji.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from agent import RepoToolkit, build_agent, describe_tool_call, run_agent
from ingestion import chunk_documents, clone_repo, get_commit_sha, load_repo_documents
from retriever import build_vector_store, get_embeddings, get_retriever, load_vector_store, save_vector_store
from summarizer import (
    ask_question,
    build_repo_overview,
    detect_project_type,
    generate_mermaid_diagram,
    generate_readme,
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


def section(title: str):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def analyze_repo(url: str, quick: bool = False):
    """
    Run the complete analysis pipeline on a GitHub repository.

    Steps:
    1. Clone the repo (or update the cached clone)
    2. Load all files as documents and chunk them
    3. Build embeddings & vector store (or load the cache for this commit)
    4. Generate outputs using the LLM, plus a dependency diagram from imports
    5. Interactive Q&A with the codebase agent
    """
    repo_key = get_repo_key(url)
    repo_name = get_repo_name(url)
    section(f"🔍 Analyzing: {repo_name}")

    # ── Step 1: Clone the repository ──────────────────────────────
    repo_path = clone_repo(url)
    commit = get_commit_sha(repo_path)

    # ── Step 2: Show file tree & important files ──────────────────
    print("\n📁 Repository Structure:")
    print("-" * 40)
    tree = get_file_tree(repo_path)
    print(tree)

    important = highlight_important_files(list_repo_files(repo_path))
    if important:
        print("⭐ Important Files:")
        for f in important[:15]:
            print(f"   • {f}")
    overview = build_repo_overview(repo_path, tree, important)

    # ── Step 3: Build or load vector store ────────────────────────
    embeddings = get_embeddings()
    vector_store = load_vector_store(repo_key, commit, embeddings)
    if vector_store is None:
        chunks = chunk_documents(load_repo_documents(repo_path))
        if not chunks:
            raise SystemExit("❌ No readable source files were found in this repository.")
        vector_store = build_vector_store(chunks, embeddings)
        save_vector_store(vector_store, repo_key, commit)
    retriever = get_retriever(vector_store)

    # ── Step 4: Generate outputs ──────────────────────────────────
    section("🏷️  PROJECT TYPE")
    print(detect_project_type(retriever, overview))

    section("📝 REPOSITORY SUMMARY")
    summary = generate_summary(retriever, overview)
    print(summary)

    section("📊 ARCHITECTURE DIAGRAM (Mermaid.js)")
    diagrams = {"architecture": generate_mermaid_diagram(retriever, overview, "architecture")}
    print(diagrams["architecture"])
    deps = build_dependency_diagram(repo_path)
    if deps:
        diagrams["dependencies"] = deps

    section("📄 GENERATED README.md")
    readme = generate_readme(retriever, overview)
    print(readme)

    # Save everything to _output/<owner>__<repo>/
    output_dir = os.path.join("_output", repo_key)
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)
    with open(os.path.join(output_dir, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write(summary)
    with open(os.path.join(output_dir, "DIAGRAMS.md"), "w", encoding="utf-8") as f:
        for kind, code in diagrams.items():
            f.write(f"## {kind.title()}\n\n```mermaid\n{code}\n```\n\n")
    print(f"\n✅ Output saved to: {output_dir}/  (DIAGRAMS.md renders on GitHub)")

    # ── Step 5: Interactive Q&A ───────────────────────────────────
    section(f"💬 {'QUICK Q&A' if quick else 'CODEBASE AGENT'} (type 'quit' to exit)")
    kit = RepoToolkit(repo_path, vector_store)
    agent = build_agent(kit, repo_name)
    history = []

    while True:
        question = input("\n❓ Ask a question about the repo: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            print("👋 Goodbye!")
            break
        if not question:
            continue

        if quick:
            print(f"\n💡 Answer:\n{ask_question(retriever, question)}")
            continue

        answer, steps, sources = run_agent(agent, kit, question, history)
        for step in steps:
            print("   " + describe_tool_call(step["name"], step["args"]).replace("**", "").replace("`", ""))
        print(f"\n💡 Answer:\n{answer}")
        if sources:
            print("\n📎 Sources: " + ", ".join(sources))
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


# ─── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze a GitHub repository with RAG and an agent.")
    parser.add_argument("url", help="e.g. https://github.com/tiangolo/fastapi")
    parser.add_argument("--quick", action="store_true", help="use single-step RAG Q&A instead of the agent")
    args = parser.parse_args()
    analyze_repo(args.url, quick=args.quick)
