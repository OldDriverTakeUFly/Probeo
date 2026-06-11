"""Budget control module for tracking token usage and enforcing per-session limits."""

from __future__ import annotations

from pydantic import BaseModel, Field

MODEL_COSTS: dict[str, dict[str, float]] = {
    "glm-4-plus": {"input": 0.014, "output": 0.044},
    "glm-4-flash": {"input": 0.001, "output": 0.004},
}


class TokenBudget(BaseModel):
    """Tracks cumulative token usage and cost against a hard token budget."""

    max_total_tokens: int = 200_000
    used_tokens: int = 0
    total_cost_yuan: float = 0.0
    token_log: list[dict] = Field(default_factory=list)

    def record(self, model: str, input_tokens: int, output_tokens: int) -> None:
        """Record a single LLM call's token usage and accumulate cost."""
        costs = MODEL_COSTS.get(model)
        if costs is None:
            raise ValueError(f"Unknown model: {model}")

        call_cost = (
            input_tokens * costs["input"] / 1000
            + output_tokens * costs["output"] / 1000
        )

        entry = {
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": round(call_cost, 8),
        }
        self.token_log.append(entry)
        self.used_tokens += input_tokens + output_tokens
        self.total_cost_yuan = round(self.total_cost_yuan + call_cost, 8)

    def remaining(self) -> int:
        """Return remaining tokens before budget exhaustion."""
        return max(0, self.max_total_tokens - self.used_tokens)

    def is_exhausted(self) -> bool:
        """Return True if the token budget has been exceeded."""
        return self.used_tokens >= self.max_total_tokens

    def summary(self) -> dict:
        """Return a summary dict with totals and per-model breakdown."""
        per_model: dict[str, dict] = {}
        for entry in self.token_log:
            model = entry["model"]
            if model not in per_model:
                per_model[model] = {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cost": 0.0,
                    "calls": 0,
                }
            per_model[model]["input_tokens"] += entry["input_tokens"]
            per_model[model]["output_tokens"] += entry["output_tokens"]
            per_model[model]["cost"] = round(
                per_model[model]["cost"] + entry["cost"], 8
            )
            per_model[model]["calls"] += 1

        return {
            "total_tokens": self.used_tokens,
            "max_total_tokens": self.max_total_tokens,
            "remaining_tokens": self.remaining(),
            "total_cost_yuan": round(self.total_cost_yuan, 8),
            "per_model": per_model,
        }


DEFAULT_BUDGET = TokenBudget(max_total_tokens=200_000)
