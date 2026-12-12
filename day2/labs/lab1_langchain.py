"""
DAY 2 · LAB 1 · LangChain 1.0 — "Complaint email intake desk"

The use case
  Meridian's complaints team reads 3,000 emails a day by hand. They want each
  email turned into a ticket (category, product, priority, amount) and a polite
  first reply, plus a loan helper that does EMI maths with real code.
  Day 1 you did this with the raw OpenAI API. Today: the same job in LangChain,
  the framework most teams use (Java has the same ideas in LangChain4j / Spring AI).

  BASIC   python day2/labs/lab1_langchain.py             (~2 min)
  EXTRA   python day2/labs/lab1_langchain.py --stretch

  Try it in the app too:  Streamlit → "1 LangChain intake" page.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from langchain.agents import create_agent                      # noqa: E402
from langchain_core.output_parsers import StrOutputParser      # noqa: E402
from langchain_core.prompts import ChatPromptTemplate          # noqa: E402
from langchain_core.tools import tool                          # noqa: E402
from _shared.lc import chat_model                              # noqa: E402
from _shared.progress import save_result                       # noqa: E402

DATA = Path(__file__).parent / "data"
EMAILS = json.loads((DATA / "complaint_emails.json").read_text())


# ─────────────────────────── T2: the ticket "form" (a Pydantic model) ───────────────────────────
# Java people: a Pydantic model is like a Java record / POJO with validation built in.
#
# ✏️ YOUR TURN (basic): two emails are about money stolen by a fraudster, but the
#    model cannot say so — one category is missing from the list below.
#    Clue: run once, look at E1 and E5 in the T2 table. Add the missing word to the list.
class Ticket(BaseModel):
    category: Literal["complaint", "charges_dispute", "service_request"] = Field(
        description="complaint = unhappy with service; charges_dispute = wrong debit or charge; "
                    "service_request = asks for a change or information; fraud = money taken without the customer's consent")
    product: Literal["savings_account", "credit_card", "debit_card", "personal_loan", "home_loan", "mobile_app", "other"]
    priority: Literal["low", "medium", "high"] = Field(description="high = money at risk or due today")
    amount: Optional[float] = Field(None, description="money amount in rupees mentioned in the email, if any")
    summary: str = Field(description="one line, max 15 words")


# ─────────────────────────── T3: tools the agent can use ───────────────────────────
# @tool turns a normal Python function into a tool. The DOCSTRING is what the model
# reads to decide when to use it, so write it clearly.
@tool
def emi_calculator(principal: float, annual_rate_percent: float, years: float) -> str:
    """Monthly EMI for a loan. principal in rupees, annual_rate_percent like 11 for 11%, years like 3."""
    r, n = annual_rate_percent / 12 / 100, int(round(years * 12))
    emi = principal * r * (1 + r) ** n / ((1 + r) ** n - 1)
    return f"EMI = {emi:,.0f} rupees a month for {n} months (total interest {emi * n - principal:,.0f} rupees)"


@tool
def fd_maturity(principal: float, annual_rate_percent: float, years: float) -> str:
    """Maturity value of a fixed deposit with quarterly compounding."""
    value = principal * (1 + annual_rate_percent / 400) ** (4 * years)
    return f"Maturity value = {value:,.0f} rupees (interest {value - principal:,.0f} rupees)"


# ★ EXTRA CHALLENGE: write a third tool `foreclosure_charge(outstanding: float) -> str`
#   (Meridian's rule: 3% of the outstanding amount), add it to TOOLS, then run --stretch.
TOOLS = [emi_calculator, fd_maturity]

SYSTEM = ("You are Meridian Retail Bank's loan helper. Use the tools for every calculation; never do maths "
          "in your head. Reply in at most 3 short sentences and show the main number.")


def t1_simple_chain():
    print("\nT1 · A simple chain: prompt | model | parser  (LCEL)")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You write short, polite first replies for Meridian Retail Bank's complaints team. "
                   "Max 50 words. Say sorry, say what happens next, give no promises about money."),
        ("human", "Customer {name} wrote:\n{text}")])
    chain = prompt | chat_model(temperature=0.3, max_tokens=120) | StrOutputParser()
    e = EMAILS[1]
    print(f"   Email from {e['sender']}: {e['text'][:90]}…")
    print(f"   Draft reply: {chain.invoke({'name': e['sender'], 'text': e['text']})}")
    print("   ➜ The same chain object works with .invoke (one), .batch (many) and .stream (word by word).")


def t2_tickets():
    print("\nT2 · Structured output: 8 emails → 8 tickets, in parallel with .batch()")
    extract = (ChatPromptTemplate.from_messages([
        ("system", "Turn the customer email into a support ticket for Meridian Retail Bank."),
        ("human", "{text}")]) | chat_model().with_structured_output(Ticket))
    tickets = extract.batch([{"text": e["text"]} for e in EMAILS], config={"max_concurrency": 4})
    ok = 0
    print(f"   {'id':<4}{'category':<17}{'product':<17}{'priority':<9}{'amount':>10}   expected category")
    for e, t in zip(EMAILS, tickets):
        good = t.category == e["category"]
        ok += good
        amt = f"{t.amount:,.0f}" if t.amount else "-"
        print(f"   {e['id']:<4}{t.category:<17}{t.product:<17}{t.priority:<9}{amt:>10}   {'✅' if good else '❌ ' + e['category']}")
    fraud_ok = all(t.category == "fraud" for e, t in zip(EMAILS, tickets) if e["category"] == "fraud")
    print(f"   Category right: {ok}/8")
    return ok, fraud_ok


def ask_agent(question, tools):
    agent = create_agent(chat_model(max_tokens=200), tools=tools, system_prompt=SYSTEM)
    out = agent.invoke({"messages": [{"role": "user", "content": question}]})
    msgs = out["messages"]
    used = [m.name for m in msgs if m.type == "tool"]
    for m in msgs[1:]:
        if m.type == "ai" and m.tool_calls:
            for c in m.tool_calls:
                print(f"     🤖 model asks for tool → {c['name']}({c['args']})")
        elif m.type == "tool":
            print(f"     🔧 your code ran it      → {m.content}")
        elif m.type == "ai":
            print(f"     💬 final answer          → {m.content}")
    return used, msgs[-1].content


def t3_agent():
    print("\nT3 · An agent with tools (create_agent): the model picks the tool, your code runs it")
    q = "I want a personal loan of 500000 rupees at 11% for 3 years. What will my EMI be?"
    print(f"   Q: {q}")
    used, ans = ask_agent(q, TOOLS)
    expected = emi_calculator.invoke({"principal": 500000, "annual_rate_percent": 11, "years": 3}).split()[2]
    right = expected.replace(",", "") in ans.replace(",", "")
    print(f"   ➜ Tool used: {used or 'none'} · EMI {expected} in the answer: {'yes' if right else 'no'}")
    return "emi_calculator" in used and right


def basic(express=False):
    t1_simple_chain()
    ok, fraud_ok = t2_tickets()
    agent_ok = t3_agent()
    checks = {"✏️ Fraud emails E1 and E5 get category 'fraud'": express or fraud_ok,
              f"Ticket category right for 7+ of 8 emails ({ok}/8)": ok >= (5 if express else 7),
              "Agent used the EMI tool and gave the right EMI": agent_ok}
    return all(checks.values()), checks, {"category_right": ok}


def stretch():
    print("\n★ EXTRA CHALLENGE · your own tool")
    names = [t.name for t in TOOLS]
    if "foreclosure_charge" not in names:
        print("   Add the foreclosure_charge tool and put it in TOOLS (see the ★ comment).")
        return False, {"foreclosure_charge tool in TOOLS": False}, {}
    q = "I have 240000 rupees outstanding on my personal loan. What is the foreclosure charge if I close it now?"
    print(f"   Q: {q}")
    used, ans = ask_agent(q, TOOLS)
    right = "7200" in ans.replace(",", "")
    checks = {"foreclosure_charge tool in TOOLS": True,
              "Agent chose your tool": "foreclosure_charge" in used,
              "Answer shows 7,200 rupees (3% of 2,40,000)": right}
    return all(checks.values()), checks, {"tools": names}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stretch", action="store_true")
    ap.add_argument("--express", action="store_true")
    a = ap.parse_args()
    if a.stretch:
        ok, checks, details = stretch()
        save_result(2, "L1", "LangChain intake desk", False, ok, checks, details)
    else:
        ok, checks, details = basic(a.express)
        save_result(2, "L1", "LangChain intake desk", ok, False, checks, details, express=a.express)
