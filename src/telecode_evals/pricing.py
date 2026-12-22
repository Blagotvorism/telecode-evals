"""Cost calculation from ``pricing.yaml`` (SPEC §7). Prices live in the YAML, not in code."""

from __future__ import annotations

from importlib import resources
from typing import Any

import yaml

from telecode_evals.config import ModelPrice
from telecode_evals.targets.base import ClaudeRequest, Usage

PER_TOKEN = 1_000_000


class PriceTable:
    def __init__(self, models: dict[str, ModelPrice], batch_discount: float) -> None:
        self.models = models
        self.batch_discount = batch_discount
        self.warnings: set[str] = set()

    @classmethod
    def load(cls, overrides: dict[str, ModelPrice] | None = None) -> PriceTable:
        text = resources.files("telecode_evals").joinpath("pricing.yaml").read_text("utf-8")
        data: dict[str, Any] = yaml.safe_load(text)
        models = {name: ModelPrice.model_validate(value) for name, value in data["models"].items()}
        models.update(overrides or {})
        return cls(models, float(data.get("batch_discount", 0.5)))

    def _rates(self, model: str, input_tokens: int) -> tuple[float, float, float | None] | None:
        price = self.models.get(model)
        if price is None:
            self.warnings.add(f"no price for model `{model}`: its cost is unknown (null)")
            return None
        if price.input is None or price.output is None:
            self.warnings.add(f"price for `{model}` is not filled in: its cost is unknown (null)")
            return None
        rate_in, rate_out = price.input, price.output
        for tier in sorted(price.tiers, key=lambda t: t.above_input_tokens):
            if input_tokens > tier.above_input_tokens:
                rate_in, rate_out = tier.input, tier.output
        return rate_in, rate_out, price.cache_read

    def cost(self, usage: Usage) -> float | None:
        rates = self._rates(usage.model, usage.input_tokens + usage.cache_read_tokens)
        if rates is None:
            return None
        rate_in, rate_out, rate_cache = rates
        total = usage.input_tokens * rate_in + usage.output_tokens * rate_out
        if usage.cache_read_tokens:
            if rate_cache is None:
                self.warnings.add(f"cache-read price for `{usage.model}` is unknown")
                return None
            total += usage.cache_read_tokens * rate_cache
        factor = self.batch_discount if usage.batch else 1.0
        return total * factor / PER_TOKEN

    def total(self, usages: list[Usage]) -> float | None:
        if not usages:
            return None
        parts = [self.cost(u) for u in usages]
        if any(p is None for p in parts):
            return None
        return sum(p for p in parts if p is not None)

    def estimate(self, request: ClaudeRequest, batch: bool) -> float | None:
        """Worst case for the budget: input ≈ UTF-8 bytes / 2, output = max_tokens."""
        material = repr(request.params.get("system", "")) + repr(request.params.get("messages"))
        input_tokens = len(material.encode("utf-8")) // 2 + 1
        usage = Usage(
            model=request.model,
            input_tokens=input_tokens,
            output_tokens=request.max_tokens,
            batch=batch,
        )
        return self.cost(usage)
