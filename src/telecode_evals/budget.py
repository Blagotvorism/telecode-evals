"""Run budget ``max_cost_usd``: reserve the worst case before sending (SPEC §7.3, §7.4)."""

from __future__ import annotations

from dataclasses import dataclass, field


class BudgetUnknownPrice(ValueError):
    """A budget is set but the price of a model is unknown, so it cannot be enforced."""


@dataclass
class Budget:
    limit: float | None
    spent: float = 0.0
    reserved: float = 0.0
    exceeded: bool = False
    notes: list[str] = field(default_factory=list)

    def try_reserve(self, amount: float | None, model: str) -> bool:
        if self.limit is None:
            return True
        if amount is None:
            raise BudgetUnknownPrice(
                f"max_cost_usd is set, but the price of `{model}` is unknown — add it under "
                "`pricing:` in suite.yaml or remove the budget"
            )
        if self.spent + self.reserved + amount > self.limit + 1e-12:
            return False
        self.reserved += amount
        return True

    def mark_exceeded(self) -> None:
        """Some requests were not sent because of the budget."""
        self.exceeded = True

    def settle(self, reserved: float | None, actual: float | None) -> None:
        if self.limit is not None and reserved is not None:
            self.reserved = max(0.0, self.reserved - reserved)
        if actual is not None:
            self.spent += actual
