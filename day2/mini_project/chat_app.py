"""Your chatbot's screen. Run:  streamlit run day2/mini_project/chat_app.py --server.port 8502
It calls answer() from my_rag.py, so finish the TODOs there first."""
import streamlit as st

from my_rag import DOCS_DIR, answer, load_docs

st.set_page_config(page_title="My RAG chatbot", page_icon="💬")
st.title("💬 My team's document assistant")
st.caption(f"Answers only from {len(load_docs())} files in {DOCS_DIR.name}/ — with sources.")

if "chat" not in st.session_state:
    st.session_state.chat = []          # list of (role, text, sources)

for role, text, sources in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(text)
        if sources:
            st.caption("Sources: " + " · ".join(sources))

if q := st.chat_input("Ask about your documents…"):
    st.session_state.chat.append(("user", q, []))
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents…"):
                out = answer(q)
            st.markdown(out["answer"])
            if out.get("sources"):
                st.caption("Sources: " + " · ".join(out["sources"]))
            st.session_state.chat.append(("assistant", out["answer"], out.get("sources", [])))
        except NotImplementedError as e:
            st.warning(f"Not built yet: {e}. Open my_rag.py and finish the TODOs.")
