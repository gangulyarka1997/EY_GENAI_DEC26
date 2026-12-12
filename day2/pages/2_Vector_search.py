import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import header, tokens_box  # noqa: E402
import streamlit as st  # noqa: E402

header("2 · Policy finder (vector databases)",
       "21 Meridian policies as vectors + metadata, in Chroma and in Qdrant. Search by meaning, filter by metadata.",
       "- Search Confluence / SharePoint / runbooks by meaning\n- Find similar past incidents or tickets\n"
       "- 'Only current versions' and 'only what this user may see' = metadata filters",
       "LangChain4j `EmbeddingStore` (Chroma, Qdrant, PGVector, Elasticsearch…) or Spring AI `VectorStore` with filter expressions.")
import chromadb  # noqa: E402
from chromadb.config import Settings  # noqa: E402
from qdrant_client import QdrantClient, models  # noqa: E402
from _shared.lc import embeddings  # noqa: E402
from rag.kb import chunk_docs, load_folder  # noqa: E402


@st.cache_resource
def stores():
    chunks = chunk_docs(load_folder(), "section")
    vecs = embeddings().embed_documents([c.doc.title + ". " + c.text for c in chunks])
    col = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False)).get_or_create_collection(
        "app-policies", embedding_function=None, metadata={"hnsw:space": "cosine"})
    if col.count() == 0:
        col.add(ids=[c.id for c in chunks], embeddings=vecs, documents=[c.text for c in chunks], metadatas=[c.metadata() for c in chunks])
    qd = QdrantClient(":memory:")
    qd.create_collection("p", vectors_config=models.VectorParams(size=len(vecs[0]), distance=models.Distance.COSINE))
    qd.upsert("p", points=[models.PointStruct(id=i, vector=v, payload=c.metadata()) for i, (c, v) in enumerate(zip(chunks, vecs))])
    return chunks, col, qd


chunks, col, qd = stores()
st.sidebar.header("Filters (metadata)")
only_active = st.sidebar.checkbox("Only active (hide superseded)", False)
aud = st.sidebar.multiselect("Audience", ["All", "Customer", "Staff"], ["All", "Customer", "Staff"])
prods = sorted({c.doc.meta["product"] for c in chunks})
prod = st.sidebar.multiselect("Product", prods, [])
k = st.sidebar.slider("Top k", 1, 8, 4)
q = st.text_input("Search the policies", "What is the interest rate on a fixed deposit?")
st.caption("Try: “my card got nicked” · “card blocked wrong PIN unblock” (then untick Staff) · “locker rent circular”")

conds = ([{"status": "active"}] if only_active else []) + ([{"audience": {"$in": aud}}] if aud else []) + ([{"product": {"$in": prod}}] if prod else [])
where = None if not conds else conds[0] if len(conds) == 1 else {"$and": conds}
must = ([models.FieldCondition(key="status", match=models.MatchValue(value="active"))] if only_active else []) + \
       ([models.FieldCondition(key="audience", match=models.MatchAny(any=aud))] if aud else []) + \
       ([models.FieldCondition(key="product", match=models.MatchAny(any=prod))] if prod else [])
if q:
    qv = embeddings().embed_query(q)
    c1, c2 = st.columns(2)
    r = col.query(query_embeddings=[qv], n_results=k, where=where)
    c1.subheader("Chroma")
    c1.code(f"where = {where}", language="python")
    for d, m, t in zip(r["distances"][0], r["metadatas"][0], r["documents"][0]):
        flag = "🔴" if m["status"] != "active" else "🟠" if m["audience"] == "Staff" else "🟢"
        c1.markdown(f"{flag} **{1 - d:.3f}** · `{m['code']} {m['version']}` {m['title']} · *{m['section']}* · {m['audience']}/{m['status']}")
        c1.caption(t[:220])
    hits = qd.query_points("p", query=qv, limit=k, query_filter=models.Filter(must=must) if must else None).points
    c2.subheader("Qdrant")
    c2.code(f"Filter(must={len(must)} conditions)", language="python")
    for h in hits:
        m = h.payload
        flag = "🔴" if m["status"] != "active" else "🟠" if m["audience"] == "Staff" else "🟢"
        c2.markdown(f"{flag} **{h.score:.3f}** · `{m['code']} {m['version']}` {m['title']} · *{m['section']}* · {m['audience']}/{m['status']}")
    st.caption("🟢 current · 🟠 staff-only (must never reach a customer) · 🔴 superseded (old version)")
tokens_box()
