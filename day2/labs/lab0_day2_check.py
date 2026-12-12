"""
DAY 2 · LEVEL 0 — Day 2 check.   Run:  python day2/labs/lab0_day2_check.py

Checks the Day 2 tools (LangChain, Chroma, Qdrant, Streamlit) and makes one
LangChain call. Gives your Level 0 code. About 1 minute.
"""
import importlib.metadata as md
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from _shared.progress import load_student, save_result  # noqa: E402

print("\n=== DAY 2 · LEVEL 0 · Day 2 check ===\n")
checks = {}
cfg = load_student()
print(f"  ✅ You are {cfg['student_name']}  ·  lab ID {cfg['student_id']}")

need = {"langchain": "langchain", "langchain_openai": "langchain-openai", "chromadb": "chromadb",
        "qdrant_client": "qdrant-client", "streamlit": "streamlit"}
missing = []
for mod, pkg in need.items():
    try:
        __import__(mod)
        print(f"  ✅ {pkg:<17} {md.version(pkg)}")
    except Exception:
        missing.append(pkg)
        print(f"  ❌ {pkg:<17} missing — run:  pip install {pkg}")
checks["Day 2 packages installed"] = not missing

chat_ok = emb_ok = False
if "langchain" not in missing and "langchain-openai" not in missing:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from _shared.lc import chat_model, embeddings

    try:
        # A LangChain "chain": prompt → model → parser, joined with |  (like a Unix pipe or Java stream)
        chain = ChatPromptTemplate.from_template("Reply with exactly: {word}") | chat_model(max_tokens=5) | StrOutputParser()
        out = chain.invoke({"word": "READY"})
        chat_ok = "READY" in out.upper()
        print(f"  {'✅' if chat_ok else '❌'} LangChain chain replied: {out!r}")
    except SystemExit as e:
        print(f"  ❌ Chat call failed. {e}")
    except Exception as e:
        print(f"  ❌ Chat call failed: {type(e).__name__}: {str(e)[:150]}")
    try:
        v = embeddings().embed_query("hello Meridian")
        emb_ok = len(v) > 100
        print(f"  {'✅' if emb_ok else '❌'} Embeddings: {len(v)} numbers per text")
    except Exception as e:
        print(f"  ❌ Embedding call failed: {type(e).__name__}: {str(e)[:150]}")
checks["LangChain chat call works"] = chat_ok
checks["Embeddings work"] = emb_ok

print("\n  👉 Now start today's app (keep this terminal open, use a NEW terminal for labs):")
print("       streamlit run day2/app.py")
print("     Then open  http://localhost:8501  in Chrome on your lab desktop.")
save_result(2, "L0", "Day 2 check", all(checks.values()), False, checks)
