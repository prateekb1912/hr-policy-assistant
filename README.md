# Agentic HCM Workflow Engine

A multi-agent conversational assistant for HR. A LangGraph orchestrator classifies each
message and routes it to one of two sub-agents — **policy lookup** (RAG, grounded in a PDF
handbook) or **action execution** (mock HR API via tool-calling) — with per-session memory,
a semantic response cache, and per-turn cost metering. Usable from a CLI, a FastAPI service,
or a Streamlit UI.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the component diagram and trade-offs.

---

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env          # then set OPENAI_API_KEY
```

Python 3.11+. The LLM/embedding provider is OpenAI (`gpt-4o-mini`, `text-embedding-3-small`)
behind a thin adapter, so the provider/model are config values.

## Running it

```bash
# CLI — one-shot or interactive
.venv/bin/python ask.py "how many days of annual leave do I get?"
.venv/bin/python ask.py

# HTTP API — POST /chat, GET /sessions/{id}/trace, GET /health, /docs
uvicorn src.main:app --reload

# Streamlit UI (chat + live reasoning trace) — bonus
pip install streamlit && streamlit run ui/streamlit_app.py

# Cost benchmark (naive baseline vs optimised)
python -m scripts.benchmark_cost
```

Point it at your own policy PDF with `POLICY_DOC_PATH=path/to/doc.pdf` (needs a text-based
PDF — `pypdf` reads the text layer, not scanned images).

---

## Design decisions

### Corpus & chunking
The corpus is a **PDF** (`data/hr_policy.pdf`), read with `pypdf`. PDF text extraction does
**not** preserve paragraph breaks, so chunking is **heading-aware + sentence-packed**: split
the text into sections at heading lines, prefix each chunk with its section heading, then pack
sentences up to a size budget with one sentence of overlap. This keeps sections from bleeding
together — an earlier paragraph/whole-doc approach let the boilerplate intro dilute the
annual-leave chunk so a direct "how many leave days" question retrieved the wrong chunks.

### Embeddings & retrieval
`text-embedding-3-small` — strong quality at low cost for a small corpus. Retrieval is top-k
cosine over an in-memory index behind a `PolicyIndex` seam (FAISS/Chroma drop in later).

### Grounding (the hard rule)
Retrieval-gated answers: if retrieval is empty/below threshold the policy agent **declines in
code** rather than inventing policy. A wrong-but-confident HR answer is worse than "I don't
have that in policy," so the guard lives in code, not just the prompt.

### Routing & orchestration
A cheap `gpt-4o-mini` classifier labels each turn `policy` / `action` / `ambiguous`
(ambiguous defaults to policy). The orchestrator is a **LangGraph `StateGraph`**
(`router → {policy_agent | action_agent} → END`); each node emits a trace step + token cost.

### Actions & tools
Mock HR API — leave balance / apply leave / fetch payslip. Tool schemas are **derived from
Pydantic arg models** (single source), so the OpenAI function-calling JSON never drifts from
validation. The action agent lets the model pick a tool and fill the *action* args; identity
is a **single hardcoded user** (no `employee_id` in the tool surface). Real multi-user auth is
the production seam — the id would come from the authenticated principal, injected by the
orchestrator, never from the conversation.

### Tool error handling
The executor classifies failures: **recoverable** (transient) errors get exponential backoff
(max 2 retries) then a generic "temporarily unavailable" message; **unrecoverable** errors
(bad args, insufficient balance) skip retry. Their messages are written to be user-facing and
are **relayed directly** — I tried having the LLM phrase them, but `gpt-4o-mini` inverted
"18 left / 99 requested" into "maximum of 99 days", so deterministic relay is safer.

### Memory
An in-memory per-session store holds a **rolling LLM summary** that is threaded into the
sub-agents, so follow-ups resolve (e.g. "apply 2 more days" reuses the date from a prior
turn). Sending a bounded summary instead of the full transcript keeps the context window
lean — part of the cost story.

### Semantic cache
Before routing, the query is embedded and matched against cached answers; a hit above a
**0.7 cosine** threshold returns immediately, skipping the router, sub-agent, and summary
calls. The threshold was calibrated on real embeddings (paraphrase ≈ 0.77 hits; a
different-intent balance query ≈ 0.51 and a distinct topic ≈ 0.22 miss), so it never serves a
policy answer to an action request. Only grounded policy answers are cached — action results
are stateful.

### Persistence
Everything is **in-memory** (session store + vector index) behind interfaces, so SQLite /
Redis / a managed vector DB drop in later. No DB or migrations ship with this.

---

## Cost optimisation

Levers: cheap router model · semantic cache (≈0 LLM tokens on paraphrased repeats) · rolling
summary instead of full history · top-k context instead of the whole doc. Every turn is
metered (tokens → $) and the cost is returned on the response.

`python -m scripts.benchmark_cost` runs a fixed conversation naive-vs-optimised. A sample run:

| | tokens | cost |
|---|---:|---:|
| Naive (whole doc + full history each turn) | 4,748 | $0.00083 |
| Optimised (router · top-k RAG · summary · cache) | 3,378 | $0.00064 |
| **Reduction** | **−28.9%** | **−23.4%** |

Honest caveat: for a 2-page doc the **cache** does most of the work (repeat/paraphrase turns
drop to ~10 tokens), and the non-cached optimised turns carry router + summary overhead. The
retrieval advantage grows with corpus size — naive re-sends the whole (large) doc every turn
while optimised still sends only top-k. Numbers vary run-to-run with answer length.

---

## Project structure

```
src/
  main.py                app factory, /health, router registration
  api/chat.py            POST /chat, GET /sessions/{id}/trace
  config.py              settings + enums (Intent, AgentName, ToolName, ErrorClass, ...)
  schemas.py             pydantic models (chat, trace, tools, cost, citations)
  services/
    orchestrator.py      LangGraph StateGraph; loads memory, checks cache, routes, meters cost
    policy_agent.py      grounded RAG answers + citations; declines when nothing is retrieved
    action_agent.py      LLM tool-calling → executor → phrased result
    rag.py               pdf load, heading-aware chunking, embeddings, cosine index
    tools.py             mock HR API, OpenAI tool schemas, retry/backoff executor
    memory.py            in-memory session store + rolling summary
    cache.py             semantic response cache
    observability.py     cost meter (tokens → $)
    llm.py               OpenAI adapter (classify / complete / choose_tool) + usage metering
data/hr_policy.pdf       mock policy corpus
ui/streamlit_app.py      chat + live trace UI
scripts/benchmark_cost.py   naive-vs-optimised cost benchmark
ask.py                   CLI entrypoint
```

---

## At production scale

- Real HR API behind the same tool schemas, with per-tool auth, rate limits, and idempotency
  keys on writes (apply-leave). `employee_id` comes from authentication, not the chat.
- Managed vector DB + a self-hosted embedding model to keep sensitive HR data in-house.
- Session state + cache in Postgres/Redis; per-request cost metering for concurrency.
- An eval harness (grounding, routing, tool-arg accuracy) gating deploys.
