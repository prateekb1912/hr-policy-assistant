# Architecture Brief — Agentic HCM Workflow Engine

A multi-agent conversational engine for HR operations. An orchestrator classifies
each request and routes it to one of two specialised sub-agents — **policy lookup
(RAG, grounded)** or **action execution (mock HR API)** — while session state
persists across turns and every step is traced and costed.

## System diagram

```
Streamlit UI ──HTTP──▶ FastAPI ──▶ Orchestrator ──▶ Router (gpt-4o-mini)
                                        │                policy / action / ambiguous
                        ┌───────────────┴───────────────┐
                Policy Agent (RAG)                 Action Agent (tools)
                        │                                 │
                Retriever (top-k + ground)         Tool Executor (retry/classify)
                        │                                 │
                Vector store (embeddings)          Mock HR API (balance/apply/payslip)

cross-cutting : Semantic Cache · Session Memory (facts + summary) · Tracer · CostMeter
persistence   : SQLite via SQLAlchemy (session state + turn log)
```

## Components

| Layer | Responsibility |
|---|---|
| **Orchestrator** | Core loop: load state → cache check → route → dispatch → update memory → persist. Emits a trace step + token cost per stage. |
| **Router** | Cheap LLM classifier (`policy` / `action` / `ambiguous`). Ambiguous defaults to policy, then prompts the user to confirm any action. |
| **Policy Agent** | Retrieves top-k chunks and answers *only* from them, with citations. Declines when retrieval is empty/below threshold — no invented policy. |
| **Action Agent** | Fills tool args from the message + remembered session facts, calls the HR API through the executor, formats the result. |
| **Tool Executor** | Exp. backoff (max 2 retries) on recoverable errors; unrecoverable errors skip retry and produce an LLM-generated user-facing message. |
| **Session Memory** | Structured facts (`employee_id`, `pending_action`, `last_query_topic`) + rolling summary — sent to the LLM instead of the full transcript. |

## Key design decisions (rationale in `README.md`)

- **Chunking:** paragraph + overlap — preserves semantic boundaries without cutting sentences.
- **Embeddings:** `text-embedding-3-small` — strong quality at low cost for a small corpus.
- **Grounding:** retrieval-gated answers; empty retrieval → refusal. Hallucinated policy is a hard failure, so the guard lives in code, not just the prompt.
- **Vector store:** in-memory cosine over a 2–3 page doc; behind a repository seam so Chroma/FAISS drops in later with no service changes.
- **State:** persisted to SQLite so conversations survive restarts; structured facts keep the context window lean.
- **LLM access** sits behind a thin adapter, so provider/model is a config value.

## Observability & cost

Each run produces a **trace** (agent, inputs, outputs, latency per step) and a
**cost meter** (tokens → $). Cost is reduced vs a naive all-LLM baseline via:
cheap router model, semantic cache (0 tokens on paraphrased repeats), facts +
summary instead of full history, and top-k context instead of the whole doc.
`scripts/benchmark_cost.py` runs a fixed conversation both ways and reports the
%. **Target: ≥20% token reduction.**

## Hardest trade-off

**Where grounding is enforced.** A prompt-only "answer only from context"
instruction is simpler but leaks hallucinations under pressure. Enforcing it in
code — refuse when retrieval is empty/low-confidence — costs some recall (borderline-relevant
questions get declined) but makes the no-hallucination guarantee testable and
deterministic. For an HR policy assistant, a wrong-but-confident answer is worse
than "I don't have that in policy," so the guard is code, not prose.

## At production scale

- Swap the in-memory store for a managed vector DB; move embeddings to a
  self-hosted model to keep sensitive HR data in-house.
- Real HR API integration behind the same tool schemas; per-tool auth, rate
  limits, and idempotency keys on write actions (e.g. apply-leave).
- Move session state + cache to Postgres/Redis; export traces and cost metrics
  to a proper observability backend with per-tenant dashboards.
- Add an eval harness (grounding accuracy, routing accuracy, tool-arg accuracy)
  gating deploys.
