"""Explicit budgets. Overruns must truncate and be recorded, never silently absorbed."""

from __future__ import annotations

from dataclasses import dataclass


class BudgetExceeded(RuntimeError):
    def __init__(self, limit: str) -> None:
        super().__init__(f"budget exhausted: {limit}")
        self.limit = limit


@dataclass
class Budget:
    max_steps: int | None = None        # max agent loop turns
    max_model_calls: int | None = None
    max_tokens: int | None = None
    max_cost_usd: float | None = None
    max_latency_s: float | None = None  # hard cap for the inline path in the closed-loop track

    def exceeded(
        self,
        *,
        steps: int = 0,
        model_calls: int = 0,
        tokens: int = 0,
        cost_usd: float = 0.0,
        latency_s: float = 0.0,
    ) -> str | None:
        """Return the name of the breached budget, or None if within limits."""
        checks = (
            ("max_steps", self.max_steps, steps),
            ("max_model_calls", self.max_model_calls, model_calls),
            ("max_tokens", self.max_tokens, tokens),
            ("max_cost_usd", self.max_cost_usd, cost_usd),
            ("max_latency_s", self.max_latency_s, latency_s),
        )
        for name, limit, value in checks:
            if limit is not None and value >= limit:
                return name
        return None
