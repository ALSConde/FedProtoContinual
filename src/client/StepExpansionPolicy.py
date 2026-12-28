"""When (and how wide) the DER-like local branch grows.

The rule separates the three questions:

  WHEN   (novelty gate)   a module is added when the local data contains classes the local
                          branch does not own yet AND the newest module belongs to an earlier
                          step. Once per step, never per round. Freezing is what protects the
                          old classes, so a new step with new classes always gets a new module
                          (until the budget runs out).
  HOW MUCH (budget)       at most `max_modules` modules in total (each frozen module is a
                          permanent cost on the client, and the width cap bounds each one).
  HOW WIDE (interference) the width of the new block grows with the crowding of the new
                          classes against the old prototypes (`compute_interference`, a signal
                          that does not depend on the novelty of the labels): no crowding ->
                          base width; full crowding -> base width * max_width_mult. With the
                          default max_width_mult=1.0 the width is constant.

When the budget is exhausted the policy refuses to expand and says so; the caller then keeps
training the newest module (plastic fallback), which is no longer protected by freezing.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ExpansionDecision:
    expand: bool
    reason: str
    width: int


class StepExpansionPolicy:
    def __init__(
        self,
        max_modules: int = 4,
        base_width: int = 32,
        max_width_mult: float = 1.0,
        interference_floor: float = 0.5,
        width_multiple: int = 8,
    ) -> None:
        if max_width_mult < 1.0:
            raise ValueError("max_width_mult must be >= 1.0")
        self.max_modules = int(max_modules)
        self.base_width = int(base_width)
        self.max_width_mult = float(max_width_mult)
        self.interference_floor = float(interference_floor)
        self.width_multiple = max(int(width_multiple), 1)

    def width_for(self, interference: Optional[float]) -> int:
        if interference is None or self.max_width_mult <= 1.0:
            return self.base_width
        span = max(1.0 - self.interference_floor, 1e-6)
        s = min(max((interference - self.interference_floor) / span, 0.0), 1.0)
        width = self.base_width * (1.0 + s * (self.max_width_mult - 1.0))
        m = self.width_multiple
        return int(max(m, round(width / m) * m))

    def decide(
        self,
        *,
        num_modules: int,
        newest_step: Optional[int],
        step_id: int,
        num_unowned_local_classes: int,
        interference: Optional[float] = None,
    ) -> ExpansionDecision:
        if num_unowned_local_classes <= 0:
            return ExpansionDecision(False, "no_novelty", 0)
        if num_modules == 0:
            return ExpansionDecision(True, "first_module", self.width_for(interference))
        if newest_step is not None and newest_step == step_id:
            return ExpansionDecision(False, "same_step", 0)
        if num_modules >= self.max_modules:
            return ExpansionDecision(False, "budget_exhausted", 0)
        return ExpansionDecision(True, "new_step", self.width_for(interference))
