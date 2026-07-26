"""Benchmark the optimised pipeline against a naive all-LLM baseline over a fixed
conversation, printing tokens / $ / % reduction.

Run from the repo root (needs OPENAI_API_KEY):
    python -m scripts.benchmark_cost
"""

from src.config import settings
from src.services.llm import get_llm
from src.services.observability import CostMeter
from src.services.orchestrator import Orchestrator
from src.services.rag import load_pdf_text

CONVERSATION = [
    "How many days of annual leave do I get?",
    "What is the parental leave policy?",
    "How many days of annual leave do I get?",         # exact repeat -> cache hit
    "Can I work from home, and how often?",
    "What is my annual leave entitlement per year?",   # paraphrase of #1 -> cache hit
]

_NAIVE_SYSTEM = """
You are an HR assistant. Answer the user's question using only the policy document below.
If it isn't covered, say you don't have that information.
"""


def run_naive() -> CostMeter:
    """Baseline: one LLM call per turn with the whole policy doc + full history stuffed in."""
    meter = CostMeter()
    llm = get_llm(meter)
    doc = load_pdf_text(settings.policy_doc_path)
    history: list[str] = []
    prev = 0
    print("Naive (whole doc + full history every turn)")
    for i, message in enumerate(CONVERSATION, start=1):
        context = f"Policy document:\n{doc}\n\nConversation so far:\n" + "\n".join(history)
        answer = llm.complete(_NAIVE_SYSTEM, f"{context}\n\nUser: {message}") or ""
        history += [f"User: {message}", f"Assistant: {answer}"]
        total = meter.snapshot().total_tokens
        print(f"  turn {i}  {total - prev:>6} tok")
        prev = total
    return meter


def run_optimised() -> tuple[int, float]:
    """The real pipeline: cheap router, top-k retrieval, rolling summary, semantic cache."""
    orchestrator = Orchestrator()
    tokens, usd = 0, 0.0
    print("\nOptimised (router · top-k RAG · rolling summary · semantic cache)")
    for i, message in enumerate(CONVERSATION, start=1):
        result = orchestrator.run(message, session_id="bench")
        tags = "+".join(step.agent.value for step in result.trace)
        print(f"  turn {i}  {result.cost.total_tokens:>6} tok  [{tags}]")
        tokens += result.cost.total_tokens
        usd += result.cost.usd
    return tokens, round(usd, 6)


def main() -> None:
    naive = run_naive().snapshot()
    opt_tokens, opt_usd = run_optimised()

    token_cut = (1 - opt_tokens / naive.total_tokens) * 100 if naive.total_tokens else 0.0
    cost_cut = (1 - opt_usd / naive.usd) * 100 if naive.usd else 0.0

    print("\n" + "-" * 50)
    print(f"Naive      {naive.total_tokens:>7} tok   ${naive.usd:.5f}")
    print(f"Optimised  {opt_tokens:>7} tok   ${opt_usd:.5f}")
    print(f"Reduction    tokens -{token_cut:.1f}%   cost -{cost_cut:.1f}%")


if __name__ == "__main__":
    main()
