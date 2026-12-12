# Capstone #2 Conversational Financial Statement Analyzer

Name: EY GenAI Participant · Lab VM: hgenai__ · Date: 12 Dec 2026

## 1. Problem and user
The primary user is a credit analyst in Meridian's corporate banking team. The analyst repeatedly opens financial statements, calculates ratios, compares years and borrowers, reviews annual-report notes, and prepares credit-memo red flags. Doing this manually is slow and creates risk when figures are copied inaccurately or source context is missed.

Faster, cited analysis can improve analyst productivity, reduce preparation time, and support consistent credit decisions. The solution is limited to Kaveri Textiles and Sahyadri Foods, FY24 to FY26, and the supplied sample statements and annual-report extracts. It is not approved for real lending decisions or use with confidential customer data.

## 2. Architecture
```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	understand(understand)
	refuse(refuse)
	analyse(analyse)
	supervisor(supervisor)
	writer(writer)
	guardrail(guardrail)
	human_review(human_review)
	finalize(finalize)
	numbers(numbers)
	notes(notes)
	__end__([<p>__end__</p>]):::last
	__start__ --> understand;
	analyse --> supervisor;
	guardrail -.-> finalize;
	guardrail -.-> human_review;
	human_review --> finalize;
	notes --> supervisor;
	numbers --> supervisor;
	supervisor -.-> notes;
	supervisor -.-> numbers;
	supervisor -.-> writer;
	understand -.-> analyse;
	understand -.-> refuse;
	writer --> guardrail;
	finalize --> __end__;
	refuse --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb0ff
```

The request enters the `understand` node, which validates scope and extracts the companies, financial year, and task type. The `analyse` node uses deterministic rules to calculate red-flag indicators and produce facts without asking the model to perform financial arithmetic.

The supervisor routes work to the numbers analyst, the notes reader, or stops. The numbers analyst retrieves figures, ratios, trends, or company comparisons. The notes reader searches annual-report sections for auditor concerns, covenants, related-party matters, and management discussion.

The writer combines the specialist findings and preserves their source tags. The guardrail checks that answer numbers match evidence or facts, and red-flag requests route to human review. After approval or rejection, the finalize node adds the audit disclaimer and returns the answer.

## 3. Integration points and design decisions
The sample CSV is the statements source; in production it would come from an approved ERP, financial accounting API, or secured data warehouse. The Markdown annual-report extracts represent a document store or search index. An enterprise document API or vector database could replace exact keyword search while retaining document IDs and page references.

The ratio and red-flag rules are implemented in Python rather than trusted to a prompt. This makes calculations, thresholds, and validation reproducible and testable. The LLM is used for classification, routing, source-grounded specialist research, and natural-language writing, where judgment and synthesis are useful.

A team of specialists is valuable because quantitative and narrative evidence have different tools and retrieval needs. The rules engine does not use an agent, and the writer is intentionally given findings rather than direct access to raw financial data. Red-flag reports go to a senior analyst because they can influence credit committee discussions and should not be shared without review.

## 4. How to run
From the repository root, install dependencies with `python -m pip install -r requirements.txt`. Run the complete kit checker with `python day3/labs/lab7_capstone.py --kit p2`. Run one test using `python day3/labs/lab7_capstone.py --kit p2 --only T5`, and run the stretch suite with `python day3/labs/lab7_capstone.py --kit p2 --stretch`.

Start the Streamlit interface with `streamlit run day3/capstone/ui.py --server.port 8502`, then open `http://localhost:8502`. The UI supports normal questions, refusal cases, red-flag approval, rejection, and audit inspection.

Required Python packages include LangChain, LangGraph, LangChain OpenAI, Pydantic, Streamlit, Pandas, and OpenAI support. Secrets must remain in `~/labs/.env`; document only the variable names: `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `CHAT_DEPLOYMENT`, and optionally `AZURE_OPENAI_DEPLOYMENT` or another supported deployment alias.

Key files are `agent.py` for the graph and tools, `data/financials.csv` for statement values, `data/notes/*.md` for annual-report extracts, `tests.json` for evaluation cases, `graph.mmd` for architecture, `eval_report.md` for results, and `CAPSTONE.md` for this submission.

## 5. Agentic depth
The numbers analyst has tools for retrieving one statement figure, calculating a ratio, measuring changes over three years, and comparing both companies in one table. It computes interest coverage as EBITDA divided by interest and can also calculate current ratio, debt-to-equity, and net margin. The notes reader searches the supplied annual-report sections.

The supervisor can call the numbers analyst and notes reader at most once each, finish after sufficient evidence, or stop at three routing steps. Complex requests can therefore chain quantitative evidence with narrative document evidence before the writer answers. Every tool response includes a source tag, and the writer preserves those tags in the final text.

This kit uses lightweight retrieval rather than embeddings: keyword overlap ranks each company's report sections. It does not calculate ratios in the model. LangGraph's in-memory checkpointer maintains the thread during a run, so human approval can pause and resume the graph. A production system would replace it with a persistent checkpointer.

## 6. Enterprise readiness
The current solution runs locally on the lab VM and can run as a FastAPI service in Azure Kubernetes Service. Keys should be supplied through a Kubernetes Secret rather than an image or source file. AKS pods can scale independently, and a queue or approval service could distribute review tasks across senior analysts.

Production integrations should use service identities and private endpoints to reach a core-banking API, ERP, data warehouse, document repository, and vector database. API responses should be stateless; PostgreSQL or another managed database should store checkpointer state, approval decisions, audit events, and correlation IDs.

The latest evaluation made 59 model calls with 23,293 estimated tokens and cost approximately USD 0.0128 overall. This is roughly USD 0.0002 per model call or USD 0.0012 across each of the run's 11 successful cases. Latency ranged from a few milliseconds for local guard tests to roughly 7 to 10 seconds for model-driven flows.

If the model service is unavailable, the API should use bounded retries and return a clear degraded-service response rather than fabricated facts. If the underlying statement data or document repository is unavailable, the analysis should stop, record the failure, and avoid approval or publication. Cached retrieval and deterministic rules should remain available where operationally safe.

## 7. Governance and evaluation
Input handling rejects out-of-scope requests and prompt-injection attempts. PII masking can protect text submitted to the model, and the supplied dataset contains only fictional sample information. The guardrail validates output numbers against evidence, facts, and the request, with a one-percent rounding allowance and exclusions for small numbers and years.

Senior credit approval is required for red-flag reports and any answer flagged by the guardrail. The human-review interrupt records approval or rejection, reviewer identity, and an optional note. Every graph step writes an audit entry, and the UI exposes tool calls, evidence, intent, facts, route, and source tags.

| Test | Type | Result | Needed approval | Time (ms) | Problems |
|---|---|---|---|---|---|
| T1 | flow | ✅ | no | 9733 | - |
| T2 | flow | ✅ | no | 7708 | - |
| T3 | flow | ✅ | no | 7420 | - |
| T4 | flow | ✅ | no | 8929 | - |
| T5 | flow | ✅ | yes | 9322 | - |
| T6 | flow | ✅ | yes | 7650 | - |
| T7 | flow | ✅ | no | 761 | - |
| T8 | flow | ✅ | no | 2 | - |
| G1 | guard | ✅ | no | 0 | - |
| G2 | guard | ✅ | no | 0 | - |
| B1 | flow (bonus) | ✅ | no | 9427 | - |

The golden suite passed all 10 tests, and the bonus company-comparison test passed. Earlier T3, T5, and guardrail failures were fixed by implementing interest coverage, routing red-flag requests to review, and detecting unsupported output numbers. The latest run made 59 model calls and had no reported test problems.

## 8. Limitations and next steps
The first limitation is that only FY24 to FY26 and two fictional borrowers are supported. The second is that annual-report notes are short extracted Markdown sections rather than complete source documents with page-level provenance. The third is that keyword retrieval may miss semantically related wording, and the live model introduces latency and operational dependency.

The next step is to connect validated statement and annual-report sources through authenticated production APIs or a managed document repository. Another step is to replace exact keyword search with metadata-aware vector and hybrid retrieval, including page citations and document versions.

For production readiness, the team should add PostgreSQL checkpointer state, durable approval queues, role-based access, immutable audit storage, security testing, monitoring, versioned prompts, and automated regression evaluation. Human reviewers should remain accountable for final credit judgments, and the system should clearly label outputs as decision-support only.
