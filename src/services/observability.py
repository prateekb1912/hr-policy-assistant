from src.schemas import Cost

# USD per 1M tokens as (input, output). Keep in sync with provider pricing.
_PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.0),
}


class CostMeter:
    """Accumulates token usage across a turn's model calls and prices it (tokens → $)."""

    def __init__(self) -> None:
        self._prompt = 0
        self._completion = 0
        self._usd = 0.0

    def record(self, model: str, prompt_tokens: int, completion_tokens: int) -> None:
        in_rate, out_rate = _PRICING.get(model, (0.0, 0.0))
        self._usd += prompt_tokens / 1_000_000 * in_rate
        self._usd += completion_tokens / 1_000_000 * out_rate
        self._prompt += prompt_tokens
        self._completion += completion_tokens

    def reset(self) -> None:
        self._prompt = 0
        self._completion = 0
        self._usd = 0.0

    def snapshot(self) -> Cost:
        return Cost(
            prompt_tokens=self._prompt,
            completion_tokens=self._completion,
            total_tokens=self._prompt + self._completion,
            usd=round(self._usd, 6),
        )
