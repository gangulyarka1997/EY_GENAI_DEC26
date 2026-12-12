"""Shared bits for the Day 2 Streamlit app pages."""
import sys
from pathlib import Path

DAY2 = Path(__file__).resolve().parent
ROOT = DAY2.parent
for p in (str(ROOT), str(DAY2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st  # noqa: E402


def header(title, use_case, at_work, java):
    st.set_page_config(page_title=title, page_icon="🏦", layout="wide")
    st.title(title)
    st.caption(use_case)
    with st.expander("💼 Where would I use this at work?  ·  ☕ Java equivalent"):
        st.markdown(at_work)
        st.markdown(f"**Java:** {java}")


def tokens_box():
    from _shared.llm import METER, usd_cost
    st.sidebar.caption(f"This session: {METER['calls']} calls · {METER['prompt_tokens'] + METER['completion_tokens']} chat tokens · "
                       f"{METER['embedding_tokens']} embedding tokens · ≈ ${usd_cost():.4f}")
