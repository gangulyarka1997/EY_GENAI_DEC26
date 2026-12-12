"""
LAB 2 · Structured Output & Tool Calling — "Turn messy messages into clean records"
Meridian's triage queue receives free text. Downstream systems need valid JSON.
This lab is Capstone Phase 1: you'll reuse extract_request() later.

  BASIC   python day1/labs/lab2_structured_extraction.py            (~2 min)
  STRETCH add 2 fields to CustomerRequestV2 below, then
          python day1/labs/lab2_structured_extraction.py --stretch
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared.llm import client, CHAT_MODEL  # noqa: E402
from _shared.progress import save_result    # noqa: E402

DATA = Path(__file__).parent / "data"

# ── 1. The contract. Pydantic REJECTS anything outside these values. ─────────
# ✏️ YOUR TURN (basic): one account type is missing from this list, so one
#    message can never be labelled correctly. Run once, find the message that
#    fails (Clue: someone asking about a home loan), add the missing value, run again.
AccountType = Literal["debit_card", "credit_card", "savings_account", "personal_loan", "unknown"]
Intent = Literal["card_issue", "account_access", "loan_inquiry", "complaint", "general_question", "fraud_report"]


class CustomerRequest(BaseModel):
    name: str = Field(description="Customer name if given, else 'Unknown'")
    account_type: AccountType
    intent: Intent
    urgency: Literal["low", "medium", "high"]
    summary: str = Field(description="One sentence: what the customer needs")

    @field_validator("summary")
    @classmethod
    def summary_not_empty(cls, v):  # validators run locally; they are not sent to the model
        if len(v.strip()) < 10:
            raise ValueError("summary too short")
        return v


# ── 2. The tool definition the model sees. strict=True = must match exactly. ──
TOOL = {
    "type": "function",
    "function": {
        "name": "save_customer_request",
        "description": "Save a structured triage record for a Meridian Retail Bank message.",
        "strict": True,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["name", "account_type", "intent", "urgency", "summary"],
            "properties": {
                "name": {"type": "string"},
                "account_type": {"type": "string", "enum": list(AccountType.__args__)},
                "intent": {"type": "string", "enum": list(Intent.__args__)},
                "urgency": {"type": "string", "enum": ["low", "medium", "high"]},
                "summary": {"type": "string"},
            },
        },
    },
}
SYSTEM = ("You triage messages for Meridian Retail Bank. Always call save_customer_request. "
          "Never reply to the customer directly.")


def extract_request(message: str, corrupt_first_try=False, max_retries=2):
    """Tool call → parse JSON → validate. On failure, tell the model what was wrong and retry."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": message}]
    for attempt in range(max_retries + 1):
        r = client.chat.completions.create(
            model=CHAT_MODEL, messages=messages, temperature=0, tools=[TOOL],
            tool_choice={"type": "function", "function": {"name": "save_customer_request"}})
        call = r.choices[0].message.tool_calls[0]
        args = call.function.arguments
        if corrupt_first_try and attempt == 0:
            args = args[:-5]  # simulate a truncated / malformed response (it happens in production)
        try:
            return CustomerRequest(**json.loads(args)), attempt
        except (json.JSONDecodeError, ValidationError) as e:
            print(f"   ↺ attempt {attempt + 1} rejected: {type(e).__name__} — retrying with the error message")
            messages += [r.choices[0].message.model_dump(exclude_none=True),
                         {"role": "tool", "tool_call_id": call.id,
                          "content": f"Invalid output: {str(e)[:200]}. Call the tool again with valid JSON."}]
            time.sleep(0.5 * (attempt + 1))  # back-off
    raise RuntimeError("Gave up after retries")


def basic(express=False):
    checks, details = {}, {}

    # T1 ── Streaming: show words as they arrive (better perceived latency for chat UIs).
    print("\nT1 · Streaming a reply")
    stream = client.chat.completions.create(
        model=CHAT_MODEL, stream=True, max_tokens=60,
        messages=[{"role": "user", "content": "In 2 sentences, why should banks never ask for a card PIN?"}])
    print("   ", end="")
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print()

    # T2 ── Extract 10 messages. Message 1 is deliberately corrupted once to prove retry works.
    print("\nT2 · Structured extraction (10 messages)")
    msgs = json.loads((DATA / "customer_messages.json").read_text())
    valid = acc_ok = intent_ok = 0
    retry_worked = False
    records = []
    home = None
    for m in msgs:
        try:
            rec, retries = extract_request(m["message"], corrupt_first_try=(m["id"] == 1))
            valid += 1
            retry_worked |= (m["id"] == 1 and retries >= 1)
            acc_ok += rec.account_type == m["expected"]["account_type"]
            intent_ok += rec.intent == m["expected"]["intent"]
            records.append(rec.model_dump())
            if m["id"] == 5:
                home = rec.account_type
            print(f"   #{m['id']:<2} ✅ {rec.name[:14]:<14} {rec.account_type:<16} {rec.intent:<17} {rec.urgency}")
        except Exception as e:
            print(f"   #{m['id']:<2} ❌ {e}")

    # T3 ── Two tools: the model decides WHICH tool to call (or none).
    print("\nT3 · Two tools — the model chooses")
    tools2 = [
        {"type": "function", "function": {"name": "lookup_policy", "description": "Look up a bank rule, fee or limit to answer a question.",
         "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]}}},
        {"type": "function", "function": {"name": "create_ticket", "description": "Open a ticket when the customer has a problem the bank must fix.",
         "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}},
    ]
    for text in ["What is the fee for an international wire transfer?",
                 "My card was charged twice for the same bill, please fix it.",
                 "Thanks, that's all for today!"]:
        r = client.chat.completions.create(model=CHAT_MODEL, temperature=0, tools=tools2, tool_choice="auto",
                                           messages=[{"role": "user", "content": text}])
        calls = r.choices[0].message.tool_calls
        pick = f"{calls[0].function.name}({calls[0].function.arguments})" if calls else "no tool — just replies"
        print(f"   {text[:52]:<53} → {pick[:70]}")
    print("   ➜ The model only CHOOSES the tool. Your code would run it.")

    print(f"\n   schema-valid {valid}/10 · account_type matches {acc_ok}/10 · intent matches {intent_ok}/10")
    print("   ➜ Look at any mismatch: is the model wrong, or is our expected label debatable?")
    checks["9+ of 10 records schema-valid"] = valid >= 9
    checks["Retry recovered a malformed response"] = retry_worked
    checks["7+ account types match"] = acc_ok >= 7
    checks["✏️ Home-loan message labelled correctly"] = express or (
        "mortgage" in AccountType.__args__ and home == "mortgage")
    checks["6+ intents match"] = intent_ok >= 6
    details.update({"valid": valid, "account_match": acc_ok, "intent_match": intent_ok, "records": records[:3]})
    return all(checks.values()), checks, details


# ─────────────────────────────────────────────────────────────────────────────
# ★ STRETCH CHALLENGE — "Money & Escalation"
# Product wants two more fields. Add them to CustomerRequestV2:
#   amount:         Optional[float]  → the money amount mentioned (12500 for "Rs 12,500"), else None
#   requires_human: bool             → True if money is at risk / disputed, else False
# Use Field(description=...) — the description IS the instruction to the model.
# This uses Structured Outputs (response_format) instead of tool calling.
# ─────────────────────────────────────────────────────────────────────────────
class CustomerRequestV2(CustomerRequest):
    pass  # ← add your two fields here (delete this line)


def stretch():
    print("\n★ STRETCH · Structured Outputs with your V2 schema")
    fields = CustomerRequestV2.model_fields
    if "amount" not in fields or "requires_human" not in fields:
        print("   ❌ Add 'amount' and 'requires_human' to CustomerRequestV2 first.")
        return False, {"Stretch: V2 schema has amount + requires_human": False}, {}
    tests = json.loads((DATA / "stretch_messages.json").read_text())
    score = 0
    for t in tests:
        r = client.chat.completions.parse(
            model=CHAT_MODEL, temperature=0, response_format=CustomerRequestV2,
            messages=[{"role": "system", "content": "Extract a triage record for Meridian Retail Bank."},
                      {"role": "user", "content": t["message"]}])
        rec = r.choices[0].message.parsed
        exp = t["expected"]
        amt_ok = (rec.amount is None and exp["amount"] is None) or \
                 (rec.amount is not None and exp["amount"] is not None and abs(rec.amount - exp["amount"]) < 1)
        hum_ok = rec.requires_human == exp["requires_human"]
        score += amt_ok and hum_ok
        print(f"   {t['id']} {'✅' if amt_ok and hum_ok else '❌'} amount={rec.amount} (want {exp['amount']}), "
              f"requires_human={rec.requires_human} (want {exp['requires_human']})")
    ok = score == 4
    return ok, {"Stretch: V2 schema has amount + requires_human": True, f"Stretch: 4/4 correct ({score}/4)": ok}, {}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stretch", action="store_true")
    ap.add_argument("--express", action="store_true")
    a = ap.parse_args()
    if a.stretch:
        ok, checks, details = stretch()
        save_result(1, "L2", "Structured Output & Tools", False, ok, checks, details)
    else:
        ok, checks, details = basic(a.express)
        save_result(1, "L2", "Structured Output & Tools", ok, False, checks, details, express=a.express)
