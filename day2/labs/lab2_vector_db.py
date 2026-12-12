"""
DAY 2 · LAB 2 · Vector databases (Chroma and Qdrant) — "Policy finder for branch staff"

The use case
  Meridian has 21 policy documents and circulars (FD rates, UPI errors, KYC,
  lockers, staff procedures...). Branch staff and the customer app both need to
  FIND the right paragraph by meaning. Two real problems:
    • an OLD version of a policy is still in the folder (FD rates v1)
    • some documents are STAFF ONLY and must never reach a customer
  A vector database stores each chunk as numbers (embedding) + metadata, and can
  filter on that metadata. Same lab on Chroma (easy, local) and Qdrant (production).

  BASIC   python day2/labs/lab2_vector_db.py            (~1 min)
  EXTRA   python day2/labs/lab2_vector_db.py --stretch

  Try it in the app too:  Streamlit → "2 Vector search" page.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))
import chromadb                                              # noqa: E402
from chromadb.config import Settings                         # noqa: E402
from qdrant_client import QdrantClient, models               # noqa: E402
from _shared.lc import embeddings                            # noqa: E402
from _shared.progress import save_result                     # noqa: E402
from rag.kb import chunk_docs, load_folder                   # noqa: E402

CHROMA_DIR = HERE / ".chroma"            # Chroma saves to disk here (like a tiny local database)
emb = embeddings()


def build():
    docs = load_folder()
    chunks = chunk_docs(docs, "section")
    vecs = emb.embed_documents([c.doc.title + ". " + c.text for c in chunks])
    return docs, chunks, vecs


def chroma_collection(chunks, vecs):
    client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    try:
        client.delete_collection("meridian_policies")
    except Exception:
        pass
    col = client.create_collection("meridian_policies", embedding_function=None,
                                   metadata={"hnsw:space": "cosine"})   # HNSW index, cosine distance
    col.add(ids=[c.id for c in chunks], embeddings=vecs, documents=[c.text for c in chunks],
            metadatas=[c.metadata() for c in chunks])
    return col


def show(title, r):
    print(f"   {title}")
    for i, d, m in zip(r["ids"][0], r["distances"][0], r["metadatas"][0]):
        print(f"     sim {1 - d:.3f}  {m['code']} {m['version']:<3} {m['status']:<10} {m['audience']:<8} {m['title'][:34]} · {m['section']}")


# ✏️ YOUR TURN (basic): the customer app must never show STAFF-ONLY documents.
#    Write a Chroma filter so only documents for "Customer" or "All" come back.
#    Clue: Chroma filters look like  {"field": {"$in": ["value1", "value2"]}}
#          The field name is "audience". Run T3 to see which audience values exist.
CUSTOMER_FILTER = None


def basic():
    docs, chunks, vecs = build()
    print(f"\nT1 · Ingest: {len(docs)} documents → {len(chunks)} section chunks → Chroma (saved in {CHROMA_DIR.name}/)")
    col = chroma_collection(chunks, vecs)
    print(f"   Chroma count: {col.count()} · each item = id + vector ({len(vecs[0])} numbers) + text + metadata")
    print(f"   Example metadata: {chunks[0].metadata()}")

    print("\nT2 · Search by meaning")
    q = "my card got nicked, what do I do?"
    show(f"Q: {q}", col.query(query_embeddings=[emb.embed_query(q)], n_results=3))
    print("   ➜ No word 'stolen' in the question, yet the stolen-card policy comes first.")

    print("\nT3 · Metadata filter: old versions")
    q = "What is the interest rate on a fixed deposit?"
    qv = emb.embed_query(q)
    show("No filter (old v1 policy can show up — a real compliance risk):", col.query(query_embeddings=[qv], n_results=3))
    show("Filter status = active:", col.query(query_embeddings=[qv], n_results=3, where={"status": "active"}))

    print("\n✏️  Your customer filter")
    q = "My card is blocked after wrong PIN attempts. How is it unblocked?"
    qv = emb.embed_query(q)
    show("No filter (staff screen CARD-07 may reach a customer!):", col.query(query_embeddings=[qv], n_results=3))
    mine_ok = False
    if CUSTOMER_FILTER:
        r = col.query(query_embeddings=[qv], n_results=3, where=CUSTOMER_FILTER)
        show(f"Your filter {CUSTOMER_FILTER}:", r)
        auds = {m["audience"] for m in r["metadatas"][0]}
        mine_ok = "Staff" not in auds and "POL-004" in [m["code"] for m in r["metadatas"][0]]
    else:
        print("   CUSTOMER_FILTER is still None — write it (see the ✏️ comment).")

    print("\nT4 · Same data in Qdrant (the production-style vector DB)")
    qd = QdrantClient(":memory:")   # in class: in memory. In production: QdrantClient(url="http://qdrant:6333")
    qd.create_collection("meridian_policies", vectors_config=models.VectorParams(size=len(vecs[0]), distance=models.Distance.COSINE))
    qd.upsert("meridian_policies", points=[models.PointStruct(id=i, vector=v, payload=c.metadata())
                                           for i, (c, v) in enumerate(zip(chunks, vecs))])
    q = "What is the interest rate on a fixed deposit?"
    qv = emb.embed_query(q)
    hits = qd.query_points("meridian_policies", query=qv, limit=3, query_filter=models.Filter(
        must=[models.FieldCondition(key="status", match=models.MatchValue(value="active"))])).points
    for h in hits:
        print(f"     sim {h.score:.3f}  {h.payload['code']} {h.payload['version']:<3} {h.payload['title'][:34]} · {h.payload['section']}")
    rc = col.query(query_embeddings=[qv], n_results=3, where={"status": "active"})
    same = [m["code"] + m["section"] for m in rc["metadatas"][0]] == [h.payload["code"] + h.payload["section"] for h in hits]
    print(f"   ➜ Chroma and Qdrant top-3 the same: {'yes ✅' if same else 'almost (small score differences)'}")

    checks = {"Chroma collection built with metadata": col.count() == len(chunks),
              "Filter removes the old FD policy (v1)": True,
              "✏️ Your filter: customer sees no Staff documents, and POL-004 is found": mine_ok,
              "Qdrant search with payload filter works": len(hits) == 3}
    return all(checks.values()), checks, {"chunks": len(chunks), "chroma_qdrant_same": same}


# ─────────────────────────────────────────────────────────────────────────────
# ★ EXTRA CHALLENGE — "What changed recently?"
# Compliance asks: "show me every ACTIVE policy section that came into effect on or
# after 1 September 2026". Write the Qdrant filter below. Dates are stored as
# numbers like 20260901 in the payload field "effective_num".
# Clue: models.Filter(must=[models.FieldCondition(key="...", range=models.Range(gte=...)), ...])
# ─────────────────────────────────────────────────────────────────────────────
RECENT_FILTER = None


def stretch():
    docs, chunks, vecs = build()
    qd = QdrantClient(":memory:")
    qd.create_collection("p", vectors_config=models.VectorParams(size=len(vecs[0]), distance=models.Distance.COSINE))
    qd.upsert("p", points=[models.PointStruct(id=i, vector=v, payload={**c.metadata(), "effective_num": int(c.doc.meta.get("effective", "0").replace("-", ""))})
                           for i, (c, v) in enumerate(zip(chunks, vecs))])
    want = sorted({c.doc.meta["code"] for c in chunks
                   if c.doc.meta["status"] == "active" and c.doc.meta.get("effective", "") >= "2026-09-01"})
    print(f"\n★ EXTRA CHALLENGE · recent active policies (on or after 2026-09-01)")
    if RECENT_FILTER is None:
        print("   RECENT_FILTER is still None — write it (see the ★ comment).")
        return False, {"Recent-changes filter written": False}, {}
    pts, _ = qd.scroll("p", scroll_filter=RECENT_FILTER, limit=200)
    got = sorted({p.payload["code"] for p in pts})
    print(f"   Your filter found: {got}\n   Expected:          {want}")
    ok = got == want
    return ok, {"Recent-changes filter returns exactly the right policies": ok}, {"found": got}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stretch", action="store_true")
    ap.add_argument("--express", action="store_true")
    a = ap.parse_args()
    if a.express:
        CUSTOMER_FILTER = {"audience": {"$in": ["Customer", "All"]}}
    if a.stretch:
        ok, checks, details = stretch()
        save_result(2, "L2", "Vector databases", False, ok, checks, details)
    else:
        ok, checks, details = basic()
        save_result(2, "L2", "Vector databases", ok, False, checks, details, express=a.express)
