"""Random baseline: a uniform choice among the legal operations at every decision point."""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..instances import EventTrace, Instance
from ..sim import Simulator, run_policy


def make_random(rng: np.random.Generator) -> Callable[[Simulator, np.ndarray], int]:
    def choose(sim: Simulator, legal: np.ndarray) -> int:
        return int(legal[rng.integers(len(legal))])

    choose.__name__ = "Random"
    return choose


def run_random(inst: Instance, trace: EventTrace | None, rng: np.random.Generator) -> Simulator:
    return run_policy(inst, trace, make_random(rng))
