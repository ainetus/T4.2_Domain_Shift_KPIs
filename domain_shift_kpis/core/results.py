"""Evaluation results exchanged between agents and KPIs."""
from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Number
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


@dataclass
class EvalResult:
    """Evaluation of an agent on one environment; KPIs select ``mean_reward`` or a ``metrics`` key."""
    mean_reward: float
    std_reward: float = 0.0
    episode_rewards: Optional[List[float]] = None
    episode_lengths: Optional[List[int]] = None
    metrics: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_episodes(cls,
                      rewards: Sequence[float],
                      lengths: Optional[Sequence[int]] = None,
                      **metrics: float) -> "EvalResult":
        rewards = np.asarray(rewards, dtype=float)
        return cls(mean_reward=float(rewards.mean()),
                   std_reward=float(rewards.std()),
                   episode_rewards=rewards.tolist(),
                   episode_lengths=None if lengths is None else [int(x) for x in lengths],
                   metrics={key: float(value) for key, value in metrics.items()})

    @classmethod
    def coerce(cls, value: Any) -> "EvalResult":
        """Build an ``EvalResult`` from whatever an evaluation function returned.

        Accepted: an ``EvalResult``, a ``(mean, std)`` tuple (the contract of
        ``domain_shift_kpis`` v1 and of the current submissions), a dict with
        ``mean_reward`` or ``episode_rewards`` (other keys become metrics), or a
        single number (the mean reward).
        """
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            value = dict(value)
            metrics = dict(value.pop("metrics", {}))
            rewards = value.pop("episode_rewards", None)
            lengths = value.pop("episode_lengths", None)
            if "mean_reward" in value:
                mean_reward = float(value.pop("mean_reward"))
                std_reward = float(value.pop("std_reward", 0.0))
            elif rewards is not None:
                mean_reward = float(np.mean(rewards))
                std_reward = float(np.std(rewards))
                value.pop("std_reward", None)
            else:
                raise ValueError("An evaluation dict must contain 'mean_reward' or 'episode_rewards'")
            metrics.update({key: float(val) for key, val in value.items()})
            return cls(mean_reward=mean_reward,
                       std_reward=std_reward,
                       episode_rewards=None if rewards is None else [float(x) for x in rewards],
                       episode_lengths=None if lengths is None else [int(x) for x in lengths],
                       metrics=metrics)
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return cls(mean_reward=float(value[0]), std_reward=float(value[1]))
        if isinstance(value, (Number, np.number)):
            return cls(mean_reward=float(value))
        raise TypeError(f"Cannot interpret evaluation output of type {type(value).__name__}; "
                        "return an EvalResult, a (mean, std) tuple, a dict or a number")

    def get(self, metric: str = "mean_reward") -> float:
        """Value of ``metric``: ``mean_reward``, ``std_reward`` or a key of ``metrics``."""
        if metric in ("mean_reward", "std_reward"):
            return getattr(self, metric)
        if metric not in self.metrics:
            available = ["mean_reward", "std_reward", *self.metrics]
            raise KeyError(f"Metric '{metric}' was not reported by the evaluation function; "
                           f"available metrics: {available}")
        return self.metrics[metric]

    def to_dict(self) -> dict:
        out = {"mean_reward": self.mean_reward, "std_reward": self.std_reward}
        if self.episode_rewards is not None:
            out["episode_rewards"] = self.episode_rewards
        if self.episode_lengths is not None:
            out["episode_lengths"] = self.episode_lengths
        if self.metrics:
            out["metrics"] = self.metrics
        return out
