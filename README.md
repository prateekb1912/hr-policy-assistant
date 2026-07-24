# Agentic HCM Workflow Engine

## Overview
A multi-agent conversational system that handles HR policy lookups and actions, routed through an orchestrator with persistent multi-turn state, cost-optimised LLM usage, and full observability.

---

## Design Decisions

### Chunking Strategy

    Chosen: Paragraph-based with overlap

Decided to go with paragraph chunking using line breaks etc to preserve semantic boundaries within a section with overlaps to prevent cutting off relevant sentences. 

### Embedding Model
    Chosen: OpenAI's text-embedding-3-small 

Has strong semantic quality at very low cost, more than sufficient for most RAG use-cases. 
Note: At a very large scale, a locally-hosted model (e.g. `all-MiniLM-L6-v2`) would be worth evaluating to ensure keeping sensitive info private. 

### Agent Routing
    GPT-4o-mini classifier (`policy_query` / `action_request` / `ambiguous`)
To handle routing based on user query, instead of rule-based routing, I choose to go ahead with using a cheap LLM classifier (preferrably gpt-4o-mini) and ambiguous queries default to policy lookup first, then prompt the user about taking an action.

### Agent Memory
    Structured session state dict + summarisation

The agent state tracks extracted facts (`employee_id`, `pending_action`, `last_query_topic`, `conversation_summary`) instead of passing the full growing message history every turn. Keeps the context window lean and fulfills the cost-optimisation requirement.

### Response caching
    Semantic cache
Cached prompts with associated semantic vectors help catch paraphrased repeat queries that an exact-match cache would miss. 

### Tool error handling
    Backoff + error classification + LLM-interpreted fallback

Recoverable errors get exponential backoff, max 2 retries. 

Unrecoverable errors skip retry and are passed to LLM to generate a natural user-facing message rather than a hardcoded string.
