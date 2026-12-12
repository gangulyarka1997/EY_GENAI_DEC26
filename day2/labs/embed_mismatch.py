"""
EXTRA DEMO · What if ingestion and question use DIFFERENT embedding models?

    python day2/labs/embed_mismatch.py

  Case 1  model A (1536 numbers) for documents, 512 numbers for the question  -> the DB refuses (error)
  Case 2  same size, different model                                          -> no error, wrong results
          (if you set EMBED_B in ~/labs/.env to a 2nd Azure deployment, e.g. text-embedding-3-large,
           it uses that real model; otherwise it simulates "model B" by mixing up the vector positions)
"""
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))
import chromadb                                              # noqa: E402
from chromadb.config import Settings                         # noqa: E402
from _shared.llm import EMBED_MODEL, client                  # noqa: E402
from rag.kb import chunk_docs, load_folder                   # noqa: E402


def embed(texts, model=EMBED_MODEL, dims=None):
    extra = {"dimensions": dims} if dims else {}
    return [d.embedding for d in client.embeddings.create(model=model, input=texts, **extra).data]


QUESTIONS = [("What interest will I get on an 18-month fixed deposit?", "POL-001"),
             ("My card got blocked after 3 wrong PINs. How do I unblock it?", "POL-004"),
             ("my card got nicked, what now?", "POL-003"),
             ("How often must a low-risk customer redo KYC?", "POL-009")]

chunks = chunk_docs(load_folder(), "section")
doc_vecs = embed([c.doc.title + ". " + c.text for c in chunks])          # model A at ingestion
col = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False)).get_or_create_collection(
    "mismatch", embedding_function=None, metadata={"hnsw:space": "cosine"})
col.add(ids=[c.id for c in chunks], embeddings=doc_vecs, metadatas=[{"code": c.doc.meta["code"]} for c in chunks])
print(f"Ingested {len(chunks)} chunks with {EMBED_MODEL} ({len(doc_vecs[0])} numbers each)")

print("\nCase 1 · question embedded with a DIFFERENT SIZE (512 numbers)")
try:
    col.query(query_embeddings=embed([QUESTIONS[0][0]], dims=512), n_results=3)
    print("   no error (unexpected)")
except Exception as e:
    print(f"   ❌ DB error: {str(e)[:150]}")
print("   ➜ Loud failure: you find it on day 1.")

model_b = os.getenv("EMBED_B")
if model_b:
    print(f"\nCase 2 · same size, different model: {model_b}")
    to_b = lambda qs: embed(qs, model=model_b, dims=len(doc_vecs[0]))
else:
    print("\nCase 2 · same size, different model (simulated: same numbers, positions mixed up)")
    order = list(range(len(doc_vecs[0])))
    random.Random(7).shuffle(order)
    to_b = lambda qs: [[v[i] for i in order] for v in embed(qs)]

print(f"   {'Question':<62} {'A+A rank':>9} {'A+B rank':>9}")
for q, want in QUESTIONS:
    row = []
    for qv in (embed([q])[0], to_b([q])[0]):
        r = col.query(query_embeddings=[qv], n_results=len(chunks))
        codes = [m["code"] for m in r["metadatas"][0]]
        row.append(codes.index(want) + 1 if want in codes else "-")
    print(f"   {q[:60]:<62} {row[0]:>9} {row[1]:>9}")
print("   ➜ Silent failure: no error, but the right policy drops out of the top 3.")
