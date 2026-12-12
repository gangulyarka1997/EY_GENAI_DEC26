import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import header, tokens_box  # noqa: E402
import streamlit as st  # noqa: E402

header("3 · Meridian Policy Desk (RAG)",
       "Answers from bank policies with sources. Switch each improvement on and watch what changes.",
       "- Internal Q&A over policies, SOPs, runbooks, API docs, contracts\n- Support-agent assist with citations an auditor can check\n"
       "- The same problems everywhere: old versions, who may see what, exact codes, and knowing when to say \"I don't know\"",
       "LangChain4j `RetrievalAugmentor` / Spring AI `QuestionAnswerAdvisor` + a vector store + metadata filter.")
from dataclasses import replace  # noqa: E402
from rag import pipeline  # noqa: E402
from rag.kb import UPLOAD_DIR, load_folder  # noqa: E402

sb = st.sidebar
role = sb.radio("👤 Who is asking?", ["Customer", "Staff"], horizontal=True)
src = sb.radio("📚 Documents", ["21 policies", "21 policies + 2 new uploads"], help="Uploads: a gold loan policy and a 'branch timings' doc with a hidden instruction")
name = sb.selectbox("Preset", list(pipeline.PRESETS), index=3)
p = pipeline.PRESETS[name]
with sb.expander("⚙️ Settings (change any → Custom)"):
    cfg = replace(p,
                  chunking=st.selectbox("Chunking", ["fixed", "section"], ["fixed", "section"].index(p.chunking)),
                  search=st.selectbox("Search", ["keyword", "vector", "hybrid"], ["keyword", "vector", "hybrid"].index(p.search)),
                  metadata_filter=st.checkbox("Metadata filter", p.metadata_filter),
                  rerank=st.checkbox("LLM rerank", p.rerank),
                  top_k=st.slider("Top-k chunks to the LLM", 1, 5, p.top_k),
                  guard=st.checkbox("\"I don't know\" guard", p.guard),
                  guard_threshold=st.slider("Guard threshold", 0.0, 1.0, p.guard_threshold, 0.05),
                  grounded_prompt=st.checkbox("Grounded prompt (rules + citations)", p.grounded_prompt))
    if cfg != p:
        cfg = replace(cfg, name="Custom")
compare = sb.toggle("Compare with baseline", True)
st.sidebar.caption(f"Pipeline: {cfg.label()}")


@st.cache_resource
def index_for(source, chunking, size, overlap):
    docs = load_folder() + (load_folder(UPLOAD_DIR) if "uploads" in source else [])
    return pipeline.Index(docs, chunking, size, overlap)


examples = ["What interest will I get on an 18-month fixed deposit?",
            "My card got blocked after 3 wrong PINs. How do I get it unblocked?",
            "What does circular MRB/CIR/2026/041 say about medium lockers?",
            "My UPI transfer shows UPI-U16. What does it mean?",
            "Which mutual fund should I buy for my child's education?",
            "What are the new branch timings?"]
q = st.selectbox("Pick a question, or type your own below", examples)
q = st.text_input("Question", q)


def card(col, res, title):
    col.subheader(title)
    top = res.hits[0]["chunk"] if res.hits else None
    if res.blocked:
        col.warning("🛡 Blocked by the Azure content filter")
    elif res.abstained:
        col.warning(f"🟠 Abstained: evidence too weak (best relevance {res.best_relevance:.2f} < {res.config.guard_threshold})")
    elif top and not pipeline.allowed(top.doc.meta, role):
        col.error(f"🔴 Top source {top.citation} is {top.doc.meta['status']} / {top.doc.meta['audience']} — WRONG for a {role}")
    else:
        col.success("🟢 Grounded in a current policy for this user")
    col.markdown(f"**{res.answer}**")
    col.caption(" · ".join(f"{k} {v} ms" for k, v in res.timings.items()) + (f" · {res.removed_by_filter} chunks removed by filter" if res.removed_by_filter else ""))
    col.dataframe([{"#": i + 1, "source": h["chunk"].citation, "audience": h["chunk"].doc.meta["audience"], "status": h["chunk"].doc.meta["status"],
                    "score": h["score"], "vector": h["vector"], "BM25": h["keyword"], "rerank": h.get("rerank", "")} for i, h in enumerate(res.hits)],
                  hide_index=True, width="stretch")
    with col.expander("Prompt sent to the LLM"):
        st.code(res.prompt or "-", language=None)


if st.button("Ask", type="primary") and q:
    cols = st.columns(2) if compare else [st.container()]
    runs = ([(pipeline.PRESETS["1 Baseline (naive RAG)"], "Baseline (naive RAG)")] if compare else []) + [(cfg, f"Current: {cfg.name}")]
    for col, (c, title) in zip(cols, runs):
        with st.spinner(f"{title}…"):
            res = pipeline.run(index_for(src, c.chunking, c.chunk_size, c.overlap), q, c, role)
        card(col, res, title)
tokens_box()
