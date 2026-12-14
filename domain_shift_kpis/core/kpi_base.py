"""Base class of the domain shift KPIs."""
from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Mapping, Optional

from ..utils.serialization import save_json
from .agent import AgentInterface
from .env import check_same_spaces
from .results import EvalResult

logger = logging.getLogger(__name__)

#: ``absolute``: threshold in units of the metric; ``relative``: fraction of the reference performance
THRESHOLD_MODES = ("absolute", "relative")


class DomainShiftKPI(ABC):
    """Base of the domain shift KPIs.

    ``compute()`` calls ``_start(params)`` (reloads ``model_path``, resets the
    history), ``_record(steps, evals)`` after each evaluation and
    ``_finish(results, save_path)``.

    Parameters
    ----------
    agent : AgentInterface
    env, env_shift : Any
        Original (training) and shifted environments.
    model_path : str, optional
        Checkpoint of the trained agent; if ``None``, the agent is used, and fine-tuned, in place.
    check_spaces : bool
        Check that both environments have the same observation and action spaces.
    """

    #: identifier, also the prefix of the saved files
    name: str = "kpi"

    def __init__(self,
                 agent: AgentInterface,
                 env: Any,
                 env_shift: Any,
                 model_path: Optional[str] = None,
                 check_spaces: bool = True):
        if check_spaces:
            check_same_spaces(env, env_shift)
        self.agent = agent
        self.env = env
        self.env_shift = env_shift
        self.model_path = model_path
        self.history: dict = {}
        self.results: dict = {}
        if model_path is None:
            logger.warning("No model_path given: the agent is supposed to be already trained "
                           "and successive computations will start from its current state.")

    @abstractmethod
    def compute(self, *args, save_path: Optional[str] = None, **kwargs) -> dict:
        """Compute the KPI and return its results as a JSON-serializable dict."""

    def save(self, save_path: str) -> None:
        """Write ``<name>_results.json`` and ``<name>_history.json`` in ``save_path``."""
        os.makedirs(save_path, exist_ok=True)
        save_json(self.results, os.path.join(save_path, f"{self.name}_results.json"))
        save_json(self.history, os.path.join(save_path, f"{self.name}_history.json"))

    def _start(self, params: Mapping[str, Any]) -> None:
        if self.model_path is not None:
            self.agent.load(self.model_path)
        self.history = {"kpi": self.name, "params": dict(params), "steps": [], "evaluations": {}}

    @staticmethod
    def _check_threshold_mode(threshold_mode: str) -> None:
        if threshold_mode not in THRESHOLD_MODES:
            raise ValueError(f"Unknown threshold_mode '{threshold_mode}'; available modes: {THRESHOLD_MODES}")

    def _acceptance_threshold(self, acceptance_threshold: float, threshold_mode: str, reference: float) -> float:
        """Effective threshold, recorded as ``threshold`` in the history.

        ``absolute``: ``acceptance_threshold``; ``relative``: ``acceptance_threshold * |reference|``,
        ``reference`` being the performance on the original domain before fine-tuning. A relative
        threshold is undefined for a reference of 0: ``acceptance_threshold`` is then used as is.
        """
        self._check_threshold_mode(threshold_mode)
        threshold = float(acceptance_threshold)
        if threshold_mode == "relative":
            if threshold < 0:
                raise ValueError("A relative acceptance_threshold must be non-negative")
            if reference == 0:
                logger.warning("The reference performance is 0: the relative acceptance threshold %s "
                               "is used as an absolute one.", threshold)
            else:
                threshold *= abs(reference)
        self.history["threshold"] = threshold
        return threshold

    def _record(self, steps: int, evals: Mapping[str, EvalResult]) -> None:
        """Append an evaluation round; entry ``i`` of each series matches ``history["steps"][i]``."""
        if not self.history["steps"] or self.history["steps"][-1] != steps:
            self.history["steps"].append(int(steps))
        for env_name, result in evals.items():
            self.history["evaluations"].setdefault(env_name, []).append(result.to_dict())

    def _finish(self, results: dict, save_path: Optional[str]) -> dict:
        self.results = results
        if save_path:
            self.save(save_path)
        return results
