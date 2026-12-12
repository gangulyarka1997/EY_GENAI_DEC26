"""
LAB 4 · Embeddings & Semantic Search — "Find the right policy, even with different words"
Customers never use the bank's words ("my card got nicked" vs "stolen").
Build an in-memory semantic search — the engine under tomorrow's RAG.

  BASIC   python day1/labs/lab4_semantic_search.py            (~1 min)
  STRETCH tune CHUNK_* and ALPHA below, then
          python day1/labs/lab4_semantic_search.py --stretch
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared.llm import client, EMBED_MODEL  # noqa: E402
from _shared.progress import save_result     # noqa: E402

DATA = Path(__file__).parent / "data"
CACHE = Path(__file__).resolve().parents[2] / ".cache" / "embeddings.json"
STOP = set("a an the is are am i my me we you your to of in on for and or what how do does can with from this that it at be by".split())


def embed(texts):
    """Text → vectors (1536 numbers each). Cached on disk so re-runs cost nothing."""
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    key = lambda t: hashlib.sha1(f"{EMBED_MODEL}|{t}".encode()).hexdigest()
    todo = [t for t in texts if key(t) not in cache]
    for i in range(0, len(todo), 64):                       # batch: one call, many texts
        r = client.embeddings.create(model=EMBED_MODEL, input=todo[i:i + 64])
        for t, d in zip(todo[i:i + 64], r.data):
            cache[key(t)] = d.embedding
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(cache))
    return np.array([cache[key(t)] for t in texts])


def cosine(q, M):
    """Cosine similarity of one vector against many: 1 = same meaning, ~0 = unrelated."""
    return (M @ q) / (np.linalg.norm(M, axis=1) * np.linalg.norm(q))


def words(t):
    return [w for w in re.findall(r"[a-z0-9-]+", t.lower()) if w not in STOP]


def keyword_scores(query, docs):
    """Classic keyword search: share of query words that appear in each doc."""
    q = set(words(query))
    return np.array([len(q & set(words(d))) / max(len(q), 1) for d in docs])


# ✏️ YOUR TURN (basic): write 2 questions the way a real customer would ask,
#    and the passage id that should answer each. Clue: the T2 run prints all
#    passage ids. Use your own words, not the policy's words.
MY_QUESTIONS = [
    ("", 0),   # ("your question", passage_id)
    ("", 0),
]


def basic(express=False):
    # T1 ── Meaning becomes geometry.
    print("\nT1 · Which sentence is closest to the query?")
    s = ["Freeze your card in the app if it is stolen.",
         "Savings accounts earn 3.2% interest.",
         "Our branches open at 9:30 am."]
    q = "my card got nicked"
    v = embed(s + [q])
    for sent, score in sorted(zip(s, cosine(v[-1], v[:-1])), key=lambda x: -x[1]):
        print(f"   {score:.3f}  {'█' * int(score * 40):<30} {sent}")
    print("   ➜ No shared keywords with 'stolen', yet it ranks first. That's semantic search.")

    # T2 ── Search 14 policy passages: keyword vs semantic.
    print("\nT2 · Keyword vs semantic on 8 customer questions")
    passages = json.loads((DATA / "passages.json").read_text())
    queries = json.loads((DATA / "queries.json").read_text())
    texts = [p["text"] for p in passages]
    P = embed(texts)
    Q = embed([x["query"] for x in queries])
    kw1 = sem1 = sem3 = 0
    print("   query                                         keyword  semantic  top-3")
    for i, x in enumerate(queries):
        ids_kw = int(np.argmax(keyword_scores(x["query"], texts)))
        ranked = np.argsort(-cosine(Q[i], P))[:3]
        k_ok = passages[ids_kw]["id"] == x["expected_id"]
        s_ok = passages[ranked[0]]["id"] == x["expected_id"]
        t3_ok = x["expected_id"] in [passages[j]["id"] for j in ranked]
        kw1, sem1, sem3 = kw1 + k_ok, sem1 + s_ok, sem3 + t3_ok
        print(f"   {x['query'][:44]:<45} {'✅' if k_ok else '❌':^7}  {'✅' if s_ok else '❌':^8}  {'✅' if t3_ok else '❌':^5}")
    print(f"   hit@1 keyword {kw1}/8 · semantic {sem1}/8 · semantic hit@3 {sem3}/8")
    print("   ➜ Where did keyword search WIN or tie? (hint: exact codes like UPI-U30)")

    print("\n   Passage ids:")
    for p in passages:
        print(f"   {p['id']:>3}  {p['text'][:80]}")

    print("\n✏️  Your questions")
    mine_ok = 0
    qs = [(q.strip(), pid) for q, pid in MY_QUESTIONS if len(q.split()) >= 5]
    if len(qs) < 2:
        print("   Fill MY_QUESTIONS at the top of basic(): 2 questions (5+ words) with their passage id.")
    for q, pid in qs:
        top = [passages[j]["id"] for j in np.argsort(-cosine(embed([q])[0], P))[:3]]
        hit = pid in top
        mine_ok += hit
        print(f"   {'✅' if hit else '❌'} {q[:60]}  → top-3 {top} (want {pid})")

    checks = {"Semantic search finds the answer in top-3 for 7+/8": sem3 >= 7,
              "Keyword baseline compared": True,
              "✏️ Your 2 questions found the right policy": express or mine_ok >= 2}
    return all(checks.values()), checks, {"kw_hit1": kw1, "sem_hit1": sem1, "sem_hit3": sem3}


# ─────────────────────────────────────────────────────────────────────────────
# ★ STRETCH CHALLENGE — "Chunk it right"
# A 900-word handbook must be split into chunks before search. Tune the knobs so
# the TOP chunk contains the answer for 5+ of 6 questions, AND chunks average
# ≤ 120 words (big chunks = expensive, noisy context for the LLM tomorrow).
#   CHUNK_MODE: "words" (fixed size) or "sections" (split on 'Section N.')
#   ALPHA: 1.0 = pure semantic, 0.0 = pure keyword, in between = hybrid
# ─────────────────────────────────────────────────────────────────────────────
CHUNK_MODE = "words"
CHUNK_SIZE = 400   # words per chunk
OVERLAP = 0        # words repeated between neighbouring chunks
ALPHA = 1.0


def chunk(text):
    if CHUNK_MODE == "sections":
        return [c.strip() for c in re.split(r"(?=Section \d+\.)", text) if len(c.split()) > 5]
    w = text.split()
    step = max(CHUNK_SIZE - OVERLAP, 1)
    return [" ".join(w[i:i + CHUNK_SIZE]) for i in range(0, len(w), step) if w[i:i + CHUNK_SIZE]]


def stretch():
    print(f"\n★ STRETCH · mode={CHUNK_MODE} size={CHUNK_SIZE} overlap={OVERLAP} alpha={ALPHA}")
    chunks = chunk((DATA / "policy_handbook.txt").read_text())
    avg = sum(len(c.split()) for c in chunks) / len(chunks)
    C = embed(chunks)
    qs = json.loads((DATA / "policy_queries.json").read_text())
    hits = 0
    for x in qs:
        sem = cosine(embed([x["query"]])[0], C)
        score = ALPHA * sem + (1 - ALPHA) * keyword_scores(x["query"], chunks)
        top = chunks[int(np.argmax(score))]
        ok = x["key"].lower() in top.lower()
        hits += ok
        print(f"   {x['id']} {'✅' if ok else '❌'} {x['query'][:60]}")
    print(f"   {len(chunks)} chunks, avg {avg:.0f} words · top-1 hits {hits}/6")
    checks = {f"Stretch: top-1 hits 5+/6 ({hits}/6)": hits >= 5,
              f"Stretch: avg chunk ≤120 words ({avg:.0f})": avg <= 120}
    return all(checks.values()), checks, {"mode": CHUNK_MODE, "size": CHUNK_SIZE, "overlap": OVERLAP,
                                          "alpha": ALPHA, "hits": hits, "avg_words": round(avg)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stretch", action="store_true")
    ap.add_argument("--express", action="store_true")
    a = ap.parse_args()
    if a.stretch:
        ok, checks, details = stretch()
        save_result(1, "L4", "Semantic Search", False, ok, checks, details)
    else:
        ok, checks, details = basic(a.express)
        save_result(1, "L4", "Semantic Search", ok, False, checks, details, express=a.express)
