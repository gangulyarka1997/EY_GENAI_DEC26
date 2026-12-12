"""
MINI PROJECT · Build your own RAG chatbot  (~60 min, use GitHub Copilot)

Your idea: a chatbot that answers from YOUR team's documents, with sources.
  • my_docs/ already has the Meridian ENGINEERING HANDBOOK (coding standards,
    release process, payments incident runbook). Or copy sample_docs/hr_policies/
    into my_docs/, or put your own .md / .txt files there (no client data!).
  • You write 3 functions below. Copilot Chat can write most of the code: each
    TODO has a prompt you can paste into Copilot Chat (Ctrl+Alt+I).
  • You can re-use anything from today: _shared.lc (chat model, embeddings),
    rag.search (BM25, rrf), Chroma, Qdrant.

Test your code:      python day2/mini_project/my_rag.py "When can we release to production?"
Run the chat app:    streamlit run day2/mini_project/chat_app.py --server.port 8502
Get your code:       python day2/labs/lab6_mini_project.py   (uses your my_golden.json)
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))     # so "from _shared..." works
sys.path.insert(0, str(HERE.parent))         # so "from rag..." works

from _shared.lc import chat_model, embeddings  # noqa: E402,F401  (ready to use)

DOCS_DIR = HERE / "my_docs"
IDK = "I don't know based on these documents."


def load_docs() -> list[dict]:
    """Done for you: every .md / .txt file in my_docs → {"name": file name, "text": its text}."""
    return [{"name": p.name, "text": p.read_text(encoding="utf-8")}
            for p in sorted(DOCS_DIR.glob("*")) if p.suffix.lower() in (".md", ".txt")]


# ─────────────────────────────────────────────────────────────────────────────
# TODO 1 — CHUNK + INDEX
# Copilot prompt:
#   "Write build_index(docs). Split each doc into chunks, one chunk per '## ' heading
#    (keep the heading text as 'section'). Embed all chunks with embeddings().embed_documents.
#    Store them in a chromadb EphemeralClient collection named 'my_docs' with
#    embedding_function=None and metadata {'hnsw:space': 'cosine'}, saving name and
#    section as metadata. Return a dict with the collection and the list of chunks."
# ─────────────────────────────────────────────────────────────────────────────
def build_index(docs: list[dict]):
    raise NotImplementedError("TODO 1: build_index")


# ─────────────────────────────────────────────────────────────────────────────
# TODO 2 — RETRIEVE
# Copilot prompt:
#   "Write retrieve(index, question, k=3) that embeds the question with
#    embeddings().embed_query, queries the Chroma collection and returns the top k
#    chunks as dicts with text, name, section and similarity (1 - distance)."
# ─────────────────────────────────────────────────────────────────────────────
def retrieve(index, question: str, k: int = 3) -> list[dict]:
    raise NotImplementedError("TODO 2: retrieve")


# ─────────────────────────────────────────────────────────────────────────────
# TODO 3 — ANSWER WITH SOURCES
# Copilot prompt:
#   "Write answer(question). Build the index once (cache it in a global), retrieve 3 chunks,
#    number them [1] [2] [3], and call chat_model() with a LangChain ChatPromptTemplate whose
#    rules say: use ONLY the numbered sources, cite like [1] after every fact, and if the
#    sources do not answer, reply exactly IDK. Return {'answer': text, 'sources': [...]}
#    where sources are strings like 'release_process.md · Rollback'."
# ─────────────────────────────────────────────────────────────────────────────
def answer(question: str) -> dict:
    raise NotImplementedError("TODO 3: answer")


# EXTRA CHALLENGE ideas (pick one): hybrid search with rag.search.BM25 + rrf; a "best similarity"
# guard that says IDK without calling the model; a file uploader in chat_app.py.

if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "When are production releases allowed?"
    out = answer(q)
    print("\nQ:", q, "\nA:", out["answer"], "\nSources:", out["sources"])
