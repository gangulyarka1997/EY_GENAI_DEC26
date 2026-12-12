"""
LAB 1 · LLM Mechanics — "How the model actually behaves"
Meridian Retail Bank is choosing settings for its customer-support assistant.
Your job: measure what tokens, temperature and limits really do.

  BASIC   python day1/labs/lab1_llm_mechanics.py            (~3 min, ~20 calls)
  STRETCH edit STRETCH_SYSTEM_PROMPT below, then
          python day1/labs/lab1_llm_mechanics.py --stretch

Read each block's comment, run, then read the output. Code is complete — you
are here to understand it, not to type it.
"""
import argparse
import difflib
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared.llm import client, CHAT_MODEL, METER, usd_cost  # noqa: E402
from _shared.progress import save_result                      # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# ✏️ YOUR TURN (basic) — pick the settings for Meridian's complaint replies.
# Goal: replies that are consistent AND never cut off mid-sentence.
# Clue: look at the T3 table (which temperature gave the most similar answers?)
#       and T4 (what happened with max_tokens=15?).
# ─────────────────────────────────────────────────────────────────────────────
MY_TEMPERATURE = None   # ← put a number
MY_MAX_TOKENS = None    # ← put a number

# ─────────────────────────────────────────────────────────────────────────────
# ★ EXTRA CHALLENGE (optional) — "Short reply"  (change only this prompt)
# The bank pays for every word, and customers read on their phone.
# Change the prompt so the bot's reply:
#   • is 45 tokens or less          • does not stop halfway
#   • says sorry                    • tells the customer to use the app or call us
# Run with --stretch. It runs 3 times; all 3 must pass.
# ─────────────────────────────────────────────────────────────────────────────
STRETCH_SYSTEM_PROMPT = "You are a helpful assistant for Meridian Retail Bank."

CUSTOMER = ("My debit card was declined twice today even though my balance is fine. "
            "I need to pay rent this afternoon. What should I do?")


def ask(messages, **kw):
    """One timed call. Returns (text, finish_reason, usage, seconds)."""
    t0 = time.perf_counter()
    r = client.chat.completions.create(model=CHAT_MODEL, messages=messages, **kw)
    return (r.choices[0].message.content or "", r.choices[0].finish_reason,
            r.usage, time.perf_counter() - t0)


def similarity(texts):
    """Average pair-wise text similarity: 1.0 = identical answers every time."""
    pairs = [(a, b) for i, a in enumerate(texts) for b in texts[i + 1:]]
    return sum(difflib.SequenceMatcher(None, a, b).ratio() for a, b in pairs) / max(len(pairs), 1)


def basic(express=False):
    checks, details = {}, {}
    user = [{"role": "user", "content": CUSTOMER}]

    # T1 ── An LLM is a next-token predictor. logprobs shows the model's top guesses.
    print("\nT1 · Next-token peek — what does the model think comes next?")
    try:
        r = client.chat.completions.create(
            model=CHAT_MODEL, max_tokens=1, logprobs=True, top_logprobs=5,
            messages=[{"role": "user", "content": "Complete with ONE word: 'For your safety, your card has been temporarily'"}])
        for c in r.choices[0].logprobs.content[0].top_logprobs:
            p = math.exp(c.logprob)
            print(f"   {c.token!r:<14} {p:6.1%}  {'█' * int(p * 30)}")
    except Exception as e:  # some deployments hide logprobs — not a problem
        print(f"   (logprobs not available on this deployment: {type(e).__name__}) — skipping")

    # T2 ── Token X-ray: every response tells you tokens used and WHY it stopped.
    print("\nT2 · Token X-ray")
    text, finish, u, sec = ask(user, temperature=0)
    print(f"   prompt={u.prompt_tokens}  completion={u.completion_tokens}  finish={finish}  {sec:.2f}s")
    print(f"   cost of this one call ≈ ${u.prompt_tokens/1e6*0.40 + u.completion_tokens/1e6*1.60:.6f}"
          f"  → ×100,000 calls/day ≈ ${(u.prompt_tokens/1e6*0.40 + u.completion_tokens/1e6*1.60)*1e5:.2f}/day")
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")  # tokenizer family used by gpt-4.1 models
        ids = enc.encode(CUSTOMER)
        print(f"   our message = {len(ids)} tokens:", " | ".join(enc.decode([i]) for i in ids[:14]), "...")
    except Exception:
        print("   (token split view unavailable here — not needed to pass)")

    # T3 ── Temperature sweep: same prompt, 3 runs at each temperature.
    print("\nT3 · Temperature sweep (3 runs each, first 70 chars shown)")
    rows = []
    for temp in (0, 0.7, 1.2):
        outs = [ask(user, temperature=temp, max_tokens=60)[0] for _ in range(3)]
        sim = similarity(outs)
        rows.append({"temperature": temp, "similarity": round(sim, 2), "distinct": len(set(outs))})
        for o in outs:
            print(f"   t={temp:<3} │ {o[:70].replace(chr(10), ' ')}")
    checks["Temperature sweep ran (9 calls)"] = len(rows) == 3

    # T4 ── Controls that change HOW output ends — the #1 cause of 'broken' answers.
    print("\nT4 · Stop controls")
    t, f1, _, _ = ask(user, temperature=0, max_tokens=15)
    print(f"   max_tokens=15 → finish={f1!r} │ {t!r}")
    t, f2, _, _ = ask(user, temperature=0, stop=["."])
    print(f"   stop=['.']    → finish={f2!r} │ {t!r}")
    a, _, _, _ = ask(user, temperature=1, seed=7, max_tokens=40)
    b, _, _, _ = ask(user, temperature=1, seed=7, max_tokens=40)
    print(f"   seed=7 twice at t=1 → identical? {a == b}   (seed = 'best effort', not a guarantee)")
    checks["Saw a cut-off answer (finish_reason='length')"] = f1 == "length"

    # T5 ── Roles: the system message sets behaviour; the user message is the task.
    print("\nT5 · Same question, two system roles")
    for role in ("You are a strict compliance officer. Formal, 2 sentences, no promises.",
                 "You are a friendly branch helper. Warm, simple words, 2 sentences."):
        t, _, _, _ = ask([{"role": "system", "content": role}] + user, temperature=0)
        print(f"   [{role.split('.')[0]}]\n     {t[:200]}")

    print("\n   ┌─────────── Comparison table ───────────┐")
    print("   │ temperature │ similarity │ distinct/3 │")
    for r in rows:
        print(f"   │ {r['temperature']:^11} │ {r['similarity']:^10} │ {r['distinct']:^10} │")
    print("   └─────────────────────────────────────────┘")

    print("\n✏️  Your settings")
    if MY_TEMPERATURE is None or MY_MAX_TOKENS is None:
        print("   Set MY_TEMPERATURE and MY_MAX_TOKENS at the top of this file, save, run again.")
        ok = False
    else:
        outs = [ask(user, temperature=MY_TEMPERATURE, max_tokens=MY_MAX_TOKENS) for _ in range(2)]
        consistent = MY_TEMPERATURE <= 0.3
        complete = all(o[1] == "stop" for o in outs)
        print(f"   consistent (temp ≤ 0.3): {'✅' if consistent else '❌'}   never cut off: {'✅' if complete else '❌'}")
        ok = consistent and complete
    checks["Your settings: consistent and not cut off"] = express or ok
    details.update({"sweep": rows, "my_settings": [MY_TEMPERATURE, MY_MAX_TOKENS]})
    return all(checks.values()), checks, details


def stretch():
    print("\n★ STRETCH · Token Budget challenge — 3 runs at temperature 0.7")
    wins = 0
    for i in range(3):
        text, finish, u, _ = ask([{"role": "system", "content": STRETCH_SYSTEM_PROMPT},
                                  {"role": "user", "content": CUSTOMER}], temperature=0.7, max_tokens=120)
        low = text.lower()
        rules = {
            f"≤45 tokens ({u.completion_tokens})": u.completion_tokens <= 45,
            "not cut off": finish == "stop",
            "says sorry": "sorry" in low or "apolog" in low,
            "next step via app/call": " app" in low or "call" in low,
        }
        passed = all(rules.values())
        wins += passed
        print(f"   run {i+1}: {'✅' if passed else '❌'} {rules}\n      {text}")
    return wins == 3, {"Stretch: 3/3 runs within budget": wins == 3}, {"stretch_prompt": STRETCH_SYSTEM_PROMPT}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stretch", action="store_true")
    ap.add_argument("--express", action="store_true")
    a = ap.parse_args()
    if a.stretch:
        ok, checks, details = stretch()
        save_result(1, "L1", "LLM Mechanics", False, ok, checks, details)
    else:
        ok, checks, details = basic(a.express)
        save_result(1, "L1", "LLM Mechanics", ok, False, checks, details, express=a.express)
