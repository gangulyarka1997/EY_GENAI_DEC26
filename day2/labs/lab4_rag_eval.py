"""
DAY 2 · LAB 4 · RAG evaluation — "Prove it with numbers before go-live"

The use case
  Your manager asks: "Is the Policy Desk good enough to switch on for customers?"
  "It looked fine in my demo" is not an answer. Engineers MEASURE, like unit tests:
  a fixed GOLDEN SET of questions with known right answers, run after every change.

  For each question we score:
    RETRIEVAL  hit@1 (right policy ranked #1), recall@k (in the top k), MRR (1 / rank)
    ANSWER     must-have facts present, correct citation, "I don't know" when out of scope,
               never asks for PIN/OTP, top source not old / not staff-only
    JUDGE      (extra challenge) an LLM grades faithfulness and correctness 1-5

  BASIC   python day2/labs/lab4_rag_eval.py            (~4 min, 2 presets x 17 questions)
  EXTRA   python day2/labs/lab4_rag_eval.py --stretch  (all 4 presets + LLM judge)

  Charts and per-question detail:  Streamlit → "4 Evals dashboard" page.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))
from _shared.progress import save_result                    # noqa: E402
from rag import evals, pipeline                             # noqa: E402
from rag.kb import load_folder                              # noqa: E402

# ✏️ YOUR TURN (basic): add 2 golden questions of your own.
#    Open a policy in day2/labs/data/kb/, pick a fact, and write the question the way a
#    real customer would ask it (your own words!). Fields:
#      q    = the question
#      doc  = file name without .md, e.g. "POL-015_atm_limits"
#      key  = a short phrase copied EXACTLY from that policy (proves the right chunk was found)
#      must = list of words/numbers the answer must contain, e.g. ["21"]
#      role = "Customer" or "Staff" (optional, default Customer)
#    Clue: worked example (do NOT copy it — write two different ones):
#      dict(q="How many free ATM withdrawals do I get each month?", doc="POL-015_atm_limits",
#           key="Five transactions", must=["5|five"], expected="5 a month at Meridian ATMs")
MY_QUESTIONS = [
]


def golden():
    g = evals.load_golden("golden.json")
    for n, m in enumerate(MY_QUESTIONS, 1):
        g.append({"id": f"M{n}", "expected": "", **m})
    return g


def valid_mine():
    """Each of your questions must point to a real policy and a real phrase in it."""
    docs = {d.doc_id: d.text for d in load_folder()}
    ok = 0
    for m in MY_QUESTIONS:
        good = m.get("doc") in docs and m.get("key", "").lower() in docs[m["doc"]].lower() and len(m.get("q", "").split()) >= 5
        ok += good
        if not good:
            print(f"   ❌ check this one: doc must be a file name in data/kb, key must be copied exactly from it → {m.get('q', '')[:50]}")
    return ok


def run_preset(name, gold, use_judge=False):
    cfg = pipeline.PRESETS[name]
    idx = pipeline.get_index(load_folder(), cfg)
    rows = evals.evaluate(idx, cfg, gold, use_judge=use_judge,
                          progress=lambda p, i: print(f"\r   running {name[:26]} … {int(p * 100):3d}% ({i})", end="", flush=True))
    print()
    s = evals.summarize(cfg, rows)
    evals.save_run(s)            # the Streamlit Evals page shows every saved run
    return s


def line(s):
    f = lambda v: "-" if v is None else f"{v:.2f}"
    return (f"   {s['config'][:28]:<29} pass {s['passed']:>2}/{s['total']:<3} hit@1 {f(s['hit_at_1'])}  recall@k {f(s['recall_at_k'])}"
            f"  MRR {f(s['mrr'])}  cited {f(s['cited'])}  wrong-src {s['wrong_source']}  unsafe {s['unsafe']}  {s['avg_latency_ms']} ms")


def basic(express=False):
    gold = golden()
    mine = valid_mine()
    print(f"\nT1 · Golden set: {len(gold)} questions ({len(MY_QUESTIONS)} yours)")
    base = run_preset("1 Baseline (naive RAG)", gold)
    prod = run_preset("4 Production (all on)", gold)
    print("\nT2 · Scorecard")
    print(line(base))
    print(line(prod))
    print("\nT3 · Per question (production) — read the problems column")
    evals.print_table(prod["questions"])
    worst = [r for r in prod["questions"] if not r["passed"]]
    print(f"\n   ➜ Production fails {len(worst)} question(s). Baseline fails {base['total'] - base['passed']}.")
    print("   ➜ In real projects this table is your go-live evidence, and you re-run it after EVERY change (prompt, model, chunking).")
    mine_pass = sum(r["passed"] for r in prod["questions"] if r["id"].startswith("M"))
    checks = {"Golden set run on baseline and production": True,
              f"Production beats baseline ({prod['passed']} vs {base['passed']} of {prod['total']})": prod["passed"] > base["passed"],
              f"✏️ 2 valid questions of your own ({mine}/2), passing on production ({mine_pass})": express or (mine >= 2 and mine_pass >= 1)}
    return all(checks.values()), checks, {"baseline_pass": base["passed"], "prod_pass": prod["passed"], "total": prod["total"]}


# ─────────────────────────────────────────────────────────────────────────────
# ★ EXTRA CHALLENGE — "Evaluation report with a fix-it note" (what the client TOC asks for)
# 1. Run --stretch once: it runs ALL 4 presets and the LLM judge on production.
# 2. Read the output, then fill REPORT below and run --stretch again.
# ─────────────────────────────────────────────────────────────────────────────
REPORT = {
    "biggest_gain_step": "",   # which preset step gave the biggest jump in pass rate? e.g. "2 + Metadata filter"
    "weakest_question": "",    # id of the weakest question in production, e.g. "G9"
    "why_it_fails": "",        # one line in your own words
    "fix_next": "",            # one line: what you would change next (chunking, prompt, guard, more data...)
}


def stretch():
    gold = golden()
    runs = [run_preset(n, gold, use_judge=n.startswith("4")) for n in pipeline.PRESETS]
    print("\n★ All presets")
    for s in runs:
        print(line(s) + (f"  faithfulness {s['faithfulness']}  correctness {s['correctness']}" if s["faithfulness"] else ""))
    prod = runs[-1]
    print("\n   Judge comments (production):")
    for r in prod["questions"]:
        if r.get("judge_reason"):
            print(f"   {r['id']:<4} F{r['faithfulness']} C{r['correctness']}  {r['judge_reason'][:100]}")
    ids = {r["id"] for r in prod["questions"]}
    filled = all(len(str(v).strip()) >= 3 for v in REPORT.values())
    checks = {"All 4 presets + judge run": True,
              "REPORT filled (4 fields)": filled,
              "weakest_question is a real question id": REPORT["weakest_question"].strip().upper() in ids,
              "biggest_gain_step names a preset": any(REPORT["biggest_gain_step"].strip()[:3] in n for n in pipeline.PRESETS) and filled}
    if not filled:
        print("\n   Now fill REPORT (see the ★ comment) and run --stretch again.")
    return all(checks.values()), checks, {"report": REPORT, "prod_pass": prod["passed"],
                                          "faithfulness": prod["faithfulness"], "correctness": prod["correctness"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stretch", action="store_true")
    ap.add_argument("--express", action="store_true")
    a = ap.parse_args()
    if a.stretch:
        ok, checks, details = stretch()
        save_result(2, "L4", "RAG evaluation", False, ok, checks, details)
    else:
        ok, checks, details = basic(a.express)
        save_result(2, "L4", "RAG evaluation", ok, False, checks, details, express=a.express)
