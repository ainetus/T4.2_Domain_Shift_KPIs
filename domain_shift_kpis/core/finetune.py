"""Fine-tuning loop shared by the KPIs that adapt an agent to the shifted domain."""
from __future__ import annotations

from typing import Any, Dict, Iterator, Mapping, Tuple

from .agent import AgentInterface
from .results import EvalResult


def fine_tune_iter(agent: AgentInterface,
                   train_env: Any,
                   eval_envs: Mapping[str, Any],
                   budget: int,
                   train_steps: int) -> Iterator[Tuple[int, Dict[str, EvalResult]]]:
    """Fine-tune ``agent`` by chunks of ``train_steps`` while ``steps_done < budget``.

    Yields ``(steps_done, {name: EvalResult})`` after each chunk, evaluated on
    ``eval_envs``; break out of the loop to stop early.
    """
    if train_steps <= 0:
        raise ValueError("train_steps must be a positive integer")
    steps = 0
    while steps < budget:
        agent.train(train_env, train_steps)
        steps += train_steps
        yield steps, {name: agent.evaluate(env) for name, env in eval_envs.items()}
