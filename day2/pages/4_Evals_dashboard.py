import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import header, tokens_box  # noqa: E402
import streamlit as st  # noqa: E402

header("4 · Evals dashboard",
       "Run a golden set on each preset. Retrieval metrics + plain-Python answer checks + optional LLM judge.",
       "- A go-live gate for any GenAI feature: same questions, run after every prompt / model / data change (like a CI test suite)\n"
       "- Evidence for risk & compliance: which questions fail and why\n- Regression check when you swap the model or re-chunk the documents",
       "JUnit-style: each golden question is a test case; this page is the test report. Run the same harness from your CI pipeline.")
import pandas as pd  # noqa: E402
from rag import evals, pipeline  # noqa: E402
from rag.kb import load_folder  # noqa: E402

sb = st.sidebar
gname = sb.selectbox("Golden set", ["golden.json (Lab 4, 15 questions)", "case_questions.json (case study, 12)"])
chosen = sb.multiselect("Presets to run", list(pipeline.PRESETS), list(pipeline.PRESETS))
use_judge = sb.checkbox("LLM-as-judge (faithfulness, correctness) — slower, costs tokens", False)

if st.button(f"▶ Run {len(chosen)} preset(s)", type="primary"):
    gold = evals.load_golden(gname.split(" ")[0])
    docs = load_folder()
    bar = st.progress(0.0)
    for n, name in enumerate(chosen):
        cfg = pipeline.PRESETS[name]
        rows = evals.evaluate(pipeline.get_index(docs, cfg), cfg, gold, use_judge=use_judge,
                              progress=lambda p, i, n=n: bar.progress((n + p) / len(chosen), text=f"{name} · {i}"))
        evals.save_run(evals.summarize(cfg, rows, label=f"{name} · {gname.split('.')[0]}"))
    bar.empty()

runs = evals.load_runs()
if not runs:
    st.info("No runs yet. Click ▶ Run (or run Lab 4).")
else:
    df = pd.DataFrame([{k: r[k] for k in ("run_at", "config", "passed", "total", "pass_rate", "hit_at_1", "recall_at_k", "mrr", "cited",
                                          "faithfulness", "correctness", "wrong_source", "unsafe", "avg_latency_ms")} for r in runs])
    st.subheader("Scorecard (latest runs)")
    st.dataframe(df.iloc[::-1], hide_index=True, width="stretch")
    last = df.drop_duplicates("config", keep="last")
    st.bar_chart(last.set_index("config")[["pass_rate", "hit_at_1", "mrr"]])
    st.subheader("Every question of one run")
    pick = st.selectbox("Run", [f"{i} · {r['run_at']} · {r['config']}" for i, r in enumerate(runs)][::-1])
    run = runs[int(pick.split(" · ")[0])]
    only_fail = st.checkbox("Show only failures", True)
    rows = [r for r in run["questions"] if not (only_fail and r["passed"])]
    st.dataframe(pd.DataFrame([{"id": r["id"], "pass": "✅" if r["passed"] else "❌", "role": r["role"], "question": r["question"],
                                "top source": r["top_source"], "problems": "; ".join(r["problems"]), "answer": r["answer"],
                                "F": r.get("faithfulness"), "C": r.get("correctness"), "judge": r.get("judge_reason", "")} for r in rows]),
                 hide_index=True, width="stretch")
    if st.button("🗑 Clear all runs"):
        evals.RUNS.unlink(missing_ok=True)
        st.rerun()
tokens_box()
