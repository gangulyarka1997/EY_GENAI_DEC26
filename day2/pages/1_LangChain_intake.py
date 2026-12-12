import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DAY2, header, tokens_box  # noqa: E402
import streamlit as st  # noqa: E402

sys.path.insert(0, str(DAY2 / "labs"))
header("1 · LangChain intake desk",
       "Customer email → structured ticket + polite first reply. A loan helper agent that does the maths with real code.",
       "- Triage inbound email / chat / Jira tickets into fields your system can route\n"
       "- Draft first replies for an agent to approve\n- Agents that call your existing APIs (EMI, pricing, order status) instead of guessing numbers",
       "LangChain4j `AiServices` with a POJO return type = structured output; `@Tool` methods = tools.")
import lab1_langchain as L1  # noqa: E402  (your lab file: your edits show up here)
from langchain_core.output_parsers import StrOutputParser  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from _shared.lc import chat_model  # noqa: E402

t1, t2 = st.tabs(["📨 Email → ticket", "🧮 Loan helper agent"])
with t1:
    pick = st.selectbox("Sample email", [f"{e['id']} · {e['sender']}" for e in L1.EMAILS])
    e = L1.EMAILS[int(pick.split(" ")[0][1:]) - 1]
    text = st.text_area("Customer email (edit it or paste your own)", e["text"], height=120)
    if st.button("Create ticket + draft reply", type="primary"):
        extract = ChatPromptTemplate.from_messages([("system", "Turn the customer email into a support ticket for Meridian Retail Bank."),
                                                    ("human", "{text}")]) | chat_model().with_structured_output(L1.Ticket)
        reply = ChatPromptTemplate.from_messages([("system", "You write short, polite first replies for Meridian Retail Bank's complaints team. "
                                                   "Max 50 words. Say sorry, say what happens next, give no promises about money."),
                                                  ("human", "{text}")]) | chat_model(temperature=0.3, max_tokens=120) | StrOutputParser()
        with st.spinner("Calling the model…"):
            t = extract.invoke({"text": text})
            r = reply.invoke({"text": text})
        c1, c2 = st.columns(2)
        c1.subheader("Ticket (Pydantic object)")
        c1.json(t.model_dump())
        c2.subheader("Draft reply")
        c2.write(r)
        st.caption("Allowed categories come from your Ticket class in lab1_langchain.py: " + ", ".join(L1.Ticket.model_fields["category"].annotation.__args__))
with t2:
    st.write("Tools the agent can use: " + ", ".join(f"`{t.name}`" for t in L1.TOOLS))
    q = st.text_input("Ask the loan helper", "I want a personal loan of 500000 rupees at 11% for 3 years. What will my EMI be?")
    if st.button("Ask the agent", type="primary"):
        from langchain.agents import create_agent
        with st.spinner("Agent thinking…"):
            out = create_agent(chat_model(max_tokens=200), tools=L1.TOOLS, system_prompt=L1.SYSTEM).invoke(
                {"messages": [{"role": "user", "content": q}]})
        for m in out["messages"][1:]:
            if m.type == "ai" and m.tool_calls:
                for c in m.tool_calls:
                    st.info(f"🤖 model asks for tool **{c['name']}** with {c['args']}")
            elif m.type == "tool":
                st.success(f"🔧 your Python code ran it → {m.content}")
            elif m.type == "ai":
                st.markdown(f"💬 **Answer:** {m.content}")
tokens_box()
