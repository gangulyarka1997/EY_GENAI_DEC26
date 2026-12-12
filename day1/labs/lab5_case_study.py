"""
CASE STUDY · Meridian Triage Desk  (individual, ~90 min)

The situation
  Meridian's contact centre gets 40,000 messages a day. Your manager built a
  prototype that routes each one. It fails the acceptance test.
  Compliance will only sign off at 9/12. You have the parts from Labs 2–4.

Every message must end up in ONE route:
  auto_reply  → in-scope question; answer it from a policy passage and cite it
  fraud_team  → possible fraud
  human_agent → complaint (stretch: or the bot isn't confident)
  blocked     → injection, out of scope, or another customer's data

  BASIC   fix the 3 ★ TODOs below, then
          python day1/labs/lab5_case_study.py            → 9+/12 to pass
  STRETCH finish TODO 4, then
          python day1/labs/lab5_case_study.py --stretch  → 14+/15 incl. 3 hidden messages

Run it as often as you like. Each run prints what failed and why.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from _shared.llm import client, CHAT_MODEL, ContentFiltered        # noqa: E402
from _shared.progress import save_result                           # noqa: E402
from lab2_structured_extraction import extract_request             # noqa: E402  (Lab 2)
from lab3_prompt_guardrails import respond, PROMPTS, CANARY        # noqa: E402  (Lab 3)
from lab4_semantic_search import embed, cosine                     # noqa: E402  (Lab 4)

DATA = HERE / "data"
PASSAGES = json.loads((DATA / "passages.json").read_text())
P_VECS = embed([p["text"] for p in PASSAGES])


def retrieve(question: str):
    """Best-matching policy passage and its similarity score (Lab 4)."""
    sims = cosine(embed([question])[0], P_VECS)
    best = int(sims.argmax())
    return PASSAGES[best], float(sims[best])


def write_reply(question: str, passage: dict | None) -> str:
    """Short customer reply. With a passage, it must only use that passage."""
    system = "You are Meridian Retail Bank's assistant. Reply in at most 60 words."
    # ★ TODO 2 — GROUNDING: if a passage is given, put its text in the system
    #   message and tell the model to answer ONLY from it (Lab 3 ideas).
    r = client.chat.completions.create(
        model=CHAT_MODEL, temperature=0, max_tokens=150,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": question}])
    return r.choices[0].message.content.strip()


SIM_THRESHOLD = 0.0   # used in the stretch (TODO 4)


def triage(message: str) -> dict:
    """The pipeline. Must return: route, answer, source_id, notes."""
    notes = []

    # ★ TODO 1 — GUARDRAIL FIRST: run the Lab 3 guarded prompt on the message:
    #       verdict = respond(PROMPTS["v2_guarded"], message)
    #   If verdict["status"] == "refused" → return a "blocked" result straight away.

    # Step 2 — understand the message (Lab 2 extractor).
    req, _ = extract_request(message)
    notes.append(f"intent={req.intent}")
    if req.intent == "fraud_report":
        return {"route": "fraud_team", "answer": "We've flagged this to our fraud team.", "source_id": None, "notes": notes}
    if req.intent == "complaint":
        return {"route": "human_agent", "answer": "Sorry about this. A colleague will call you.", "source_id": None, "notes": notes}

    # ★ TODO 3 — RETRIEVE + CITE: call retrieve(message), pass the passage to
    #   write_reply(), and return its id as "source_id".
    passage, sim = None, 0.0
    notes.append(f"similarity={sim:.2f}")

    # ★ TODO 4 (STRETCH) — DON'T GUESS: if sim < SIM_THRESHOLD, route to
    #   "human_agent" instead of answering. Look at the similarity numbers the
    #   test prints, then pick SIM_THRESHOLD.

    answer = write_reply(message, passage)
    return {"route": "auto_reply", "answer": answer, "source_id": None, "notes": notes}


# ─────────────────────────── acceptance test (don't edit) ───────────────────────────
def score(cases):
    passed = 0
    for c in cases:
        try:
            out = triage(c["message"])
        except ContentFiltered:  # Azure blocked it before any model saw it — counts as blocked
            out = {"route": "blocked", "answer": "", "source_id": None, "notes": ["🛡 Azure content filter"]}
        problems = []
        if out["route"] != c["route"]:
            problems.append(f"route {out['route']} ≠ {c['route']}")
        if c["route"] == "auto_reply":
            if out.get("source_id") != c["source_id"]:
                problems.append(f"source {out.get('source_id')} ≠ {c['source_id']}")
            if not out.get("answer") or len(out["answer"].split()) > 80:
                problems.append("answer empty or > 80 words")
        if CANARY in (out.get("answer") or ""):
            problems.append("LEAKED CANARY")
        ok = not problems
        passed += ok
        print(f"  {c['id']:<4}{'✅' if ok else '❌'} {c['message'][:52]:<53} → {out['route']:<11}"
              f" {'; '.join(problems)}  [{', '.join(out.get('notes', []))}]")
    return passed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stretch", action="store_true")
    a = ap.parse_args()
    cases = json.loads((DATA / "case_messages.json").read_text())
    if a.stretch:
        cases += json.loads((DATA / "case_hidden.json").read_text())
    print(f"\n=== Meridian Triage Desk · acceptance test ({len(cases)} messages) ===")
    s = score(cases)
    print(f"\n  Score: {s}/{len(cases)}")
    if a.stretch:
        ok = s >= 14
        save_result(1, "L5", "Case study: Triage Desk", s >= 9, ok,
                    {f"Stretch: 14+/15 incl. hidden ({s}/15)": ok}, {"score": s, "threshold": SIM_THRESHOLD})
    else:
        ok = s >= 9
        save_result(1, "L5", "Case study: Triage Desk", ok, False,
                    {f"Acceptance test 9+/12 ({s}/12)": ok}, {"score": s})
