"""Domain-agnostic agent contract used by every KPI."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

from .results import EvalResult


class AgentInterface(ABC):
    """What a KPI needs from an agent, whatever the domain or RL library."""

    def load(self, path: str) -> None:
        """Restore the agent from a checkpoint (called by the KPIs given a ``model_path``)."""
        raise NotImplementedError(f"{type(self).__name__} cannot load checkpoints")

    @abstractmethod
    def train(self, env: Any, steps: int) -> None:
        """Continue training the agent on ``env`` for ``steps`` environment steps."""

    @abstractmethod
    def evaluate(self, env: Any) -> EvalResult:
        """Evaluate the current policy on ``env``."""


class FunctionalAgent(AgentInterface):
    """Adapter for the function-based contract of ``submission/powergrid_agent.py``::

        train_fn(model, env, **train_kwargs) -> model
        eval_fn(model, env, **eval_kwargs) -> EvalResult | (mean, std) | dict

    Parameters
    ----------
    model : Any
        The domain agent, with ``load(path)`` if the KPI gets a ``model_path``.
    train_fn, eval_fn : Callable
    train_kwargs, eval_kwargs : dict, optional
        Forwarded to ``train_fn`` and ``eval_fn``.
    steps_key : str
        ``train_fn`` keyword receiving the number of steps.
    """

    def __init__(self,
                 model: Any,
                 train_fn: Callable,
                 eval_fn: Callable,
                 train_kwargs: Optional[dict] = None,
                 eval_kwargs: Optional[dict] = None,
                 steps_key: str = "train_steps"):
        self.model = model
        self.train_fn = train_fn
        self.eval_fn = eval_fn
        self.train_kwargs = dict(train_kwargs or {})
        self.eval_kwargs = dict(eval_kwargs or {})
        self.steps_key = steps_key

    def load(self, path: str) -> None:
        self.model.load(path)

    def train(self, env: Any, steps: int) -> None:
        kwargs = dict(self.train_kwargs)
        kwargs[self.steps_key] = steps
        model = self.train_fn(self.model, env, **kwargs)
        if model is not None:
            self.model = model

    def evaluate(self, env: Any) -> EvalResult:
        return EvalResult.coerce(self.eval_fn(self.model, env, **dict(self.eval_kwargs)))
