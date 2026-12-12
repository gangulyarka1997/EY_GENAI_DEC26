"""Day 2 app.  Start it once:   streamlit run day2/app.py     → open http://localhost:8501"""
from common import header, tokens_box
import streamlit as st

header("🏦 Meridian GenAI Workbench · Day 2",
       "LangChain · vector databases · RAG · evaluation — the same code as your labs, with buttons.",
       "Every page is a real job a bank IT team gets: complaint intake, policy search, a policy Q&A bot, and the go-live test.",
       "LangChain4j and Spring AI give the same building blocks (ChatModel, EmbeddingStore, retrievers) in Java.")

st.markdown("""
| Page | Lab | You can… |
|---|---|---|
| **1 LangChain intake** | Lab 1 | paste a customer email → ticket JSON + draft reply; ask the loan helper agent |
| **2 Vector search** | Lab 2 | search 21 policies by meaning, filter by status / audience, Chroma vs Qdrant |
| **3 Policy Desk (RAG)** | Lab 3 | ask questions, compare naive RAG with the production pipeline, see sources and the prompt |
| **4 Evals dashboard** | Lab 4 + case study | run the golden set on each preset, compare scores, read every failure |

Pick a page in the left menu. Labs give your proof codes; this app is for trying things out.
""")
try:
    from _shared.llm import ENV_FILE
    st.success(f"Key file found: {ENV_FILE}") if ENV_FILE.exists() else st.error("No key file (~/labs/.env) — tell the trainer in chat.")
except SystemExit as e:
    st.error(str(e))
st.info("Tip: keep this terminal open. Run labs in a second terminal (VS Code → Terminal → New Terminal).")
tokens_box()
