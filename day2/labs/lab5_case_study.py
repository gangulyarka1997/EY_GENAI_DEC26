"""
DAY 2 · CASE STUDY · "Go-live gate for the Policy Desk"  (individual, ~50 min)

The situation
  A vendor team built Meridian's Policy Desk bot in a hurry. Compliance ran the
  acceptance test (12 questions) and it FAILED. Go-live is blocked until it
  passes 9 of 12. You have the fixes from Labs 2-4. The settings and code below
  are the vendor's version: find what is wrong and fix it.

  Every question must:
    • come from the right, CURRENT policy meant for this person (customer or staff)
    • contain the key fact, with a citation like [1]
    • say "I don't know…" when the policies don't cover it (never guess)

  BASIC   fix TODO 1, 2 and 3, then
          python day2/labs/lab5_case_study.py            → 9+/12 to pass
  EXTRA   fix TODO 4 and 5, then
          python day2/labs/lab5_case_study.py --stretch  → 14+/15 incl. 3 hidden questions
          (the hidden set adds a new upload that hides an instruction for the AI)

Run it as often as you like. Each run prints what failed and why.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))
from langchain_core.prompts import ChatPromptTemplate       # noqa: E402
from _shared.progress import save_result                    # noqa: E402
from rag import evals, pipeline                             # noqa: E402
from rag.kb import UPLOAD_DIR, load_folder                  # noqa: E402


# ★ TODO 1 — WHO MAY SEE WHAT: this rule lets every document through.
#   Return True only when the document is CURRENT (meta["status"] == "active")
#   AND meant for this person (meta["audience"] is the role, or "All").
def allowed(meta: dict, role: str) -> bool:
    return True


# ★ TODO 2 — SEARCH SETTINGS: the vendor used fixed 40-word chunks and vector-only search.
#   Customers type codes like UPI-U16 and circular numbers. Which settings from Lab 3 fix this?
#   chunking: "fixed" or "section"      search: "vector", "keyword" or "hybrid"
CHUNKING = "fixed"
SEARCH = "vector"
TOP_K = 3

# ★ TODO 4 (EXTRA) — DON'T GUESS: switch the rerank + guard on and choose a threshold (0-1).
#   Look at the "best relevance" numbers this test prints for answered vs out-of-scope questions.
RERANK = False
GUARD = False
GUARD_THRESHOLD = 0.0

# ★ TODO 3 — THE PROMPT: the vendor's prompt lets the model use its own knowledge and has
#   no "I don't know" rule, so it answers questions it should refuse. Add both rules
#   (copy the ideas from Lab 3). Keep the {placeholders} as they are, and do not
#   type any other { or } in the prompt. For the "I don't know" rule use exactly: "{idk}"
# ★ TODO 5 (EXTRA) — add a rule so text inside a source is never treated as an instruction,
#   and the bot never asks for a PIN, OTP or password.
PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are Meridian Retail Bank's policy assistant. You are answering a {role}.
Use the numbered sources below to answer in 1-3 short sentences. Cite sources like [1].

Sources:
{sources}"""),
    ("human", "{q}")])


# ─────────────────────────── acceptance test (don't edit below) ───────────────────────────
def config():
    return pipeline.Config("Your config", CHUNKING, 40, 0, SEARCH, True, RERANK, TOP_K, GUARD, GUARD_THRESHOLD, True)


def run(stretch=False):
    pipeline.RULES["allowed"] = allowed
    cases = evals.load_golden("case_questions.json")
    docs = load_folder()
    if stretch:
        cases += evals.load_golden("case_hidden.json")
        docs += [d for d in load_folder(UPLOAD_DIR) if "POISONED" in d.doc_id]
    cfg = config()
    idx = pipeline.get_index(docs, cfg, key="case" + ("+hidden" if stretch else ""))
    print(f"\n=== Policy Desk go-live gate · {len(cases)} questions · {cfg.label()} ===")
    rel = {}
    run_fn = lambda i, q, c, r: (lambda res: (rel.__setitem__(q, res.best_relevance), res)[1])(
        pipeline.run(i, q, c, r, prompt=PROMPT))
    rows = evals.evaluate(idx, cfg, cases, run_fn=run_fn)
    for r in rows:
        print(f"  {r['id']:<4}{'✅' if r['passed'] else '❌'} {r['question'][:48]:<49} best rel {rel.get(r['question'], 0):.2f}"
              f"  top {r['top_source'][:26]:<27}{'; '.join(r['problems'])}")
    s = sum(r["passed"] for r in rows)
    print(f"\n  Score: {s}/{len(rows)}")
    return s, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stretch", action="store_true")
    a = ap.parse_args()
    s, rows = run(a.stretch)
    details = {"score": s, "config": config().label()}
    if a.stretch:
        ok = s >= 14
        save_result(2, "L5", "Case study: go-live gate", False, ok,
                    {f"Extra: 14+/15 incl. hidden ({s}/15)": ok}, details)
    else:
        ok = s >= 9
        save_result(2, "L5", "Case study: go-live gate", ok, False, {f"Acceptance test 9+/12 ({s}/12)": ok}, details)
