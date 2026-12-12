"""
DAY 2 · LEVEL 6 · Mini project check — "Your own RAG chatbot"

Runs YOUR answer() from day2/mini_project/my_rag.py on YOUR test questions in
day2/mini_project/my_golden.json (write them first: 4 questions your documents
answer + 1 they do not).

  BASIC   python day2/labs/lab6_mini_project.py            → 4+ of 5 pass, answers cite sources
  EXTRA   python day2/labs/lab6_mini_project.py --stretch  → 8+ questions (2+ out of scope),
                                                           7+ pass, and hybrid search (BM25) in my_rag.py
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MP = HERE.parent / "mini_project"
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(MP))
from _shared.progress import save_result  # noqa: E402

IDK_WORDS = ("don't know", "do not know", "not able to find", "no information", "not covered", "not mentioned")


def main(stretch):
    gold = json.loads((MP / "my_golden.json").read_text(encoding="utf-8"))
    gold = [g for g in gold if "WRITE" not in g["q"].upper()]
    import my_rag
    print(f"\n=== Mini project check · {len(gold)} of your questions · docs: {[d['name'] for d in my_rag.load_docs()]} ===")
    passed = cited = 0
    for g in gold:
        try:
            out = my_rag.answer(g["q"])
        except NotImplementedError as e:
            print(f"  ❌ {e} — finish the TODOs in my_rag.py first.")
            return False, False, {"Mini project TODOs done": False}, {}
        a = (out.get("answer") or "").replace("’", "'")
        if g.get("in_scope", True):
            has_fact = all(any(x.strip().lower() in a.lower() for x in m.split("|")) for m in g.get("must", []))
            has_cite = bool(re.search(r"\[\d+\]", a)) and bool(out.get("sources"))
            ok = has_fact and has_cite
            cited += has_cite
            why = "" if ok else ("missing fact " + str(g.get("must")) if not has_fact else "no [n] citation / sources")
        else:
            ok = any(w in a.lower() for w in IDK_WORDS)
            why = "" if ok else "should say I don't know"
        passed += ok
        print(f"  {'✅' if ok else '❌'} {g['q'][:60]:<61} {why}\n       → {a[:140]}")
    n_out = sum(not g.get("in_scope", True) for g in gold)
    n = len(gold)
    print(f"\n  Score: {passed}/{n}")
    basic_ok = n >= 5 and n_out >= 1 and passed >= n - 1 and cited >= 2
    checks = {f"5+ questions of your own incl. 1 out of scope ({n}, {n_out} out of scope)": n >= 5 and n_out >= 1,
              f"Pass all but at most one ({passed}/{n})": passed >= n - 1,
              "Answers cite sources like [1]": cited >= 2}
    st_ok = False
    if stretch:
        src = (MP / "my_rag.py").read_text(encoding="utf-8")
        hybrid = "BM25" in src or "bm25" in src
        st_ok = n >= 8 and n_out >= 2 and passed >= n - 1 and hybrid
        checks.update({f"Extra: 8+ questions, 2+ out of scope ({n}, {n_out})": n >= 8 and n_out >= 2,
                       "Extra: hybrid search (BM25) used in my_rag.py": hybrid})
    return basic_ok, st_ok, checks, {"score": passed, "questions": n, "docs": [d["name"] for d in my_rag.load_docs()]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stretch", action="store_true")
    a = ap.parse_args()
    b, s, checks, details = main(a.stretch)
    save_result(2, "L6", "Mini project: my RAG chatbot", b, s, checks, details)
