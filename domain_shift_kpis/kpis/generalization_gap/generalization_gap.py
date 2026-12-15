import logging
import math
from typing import Any, Mapping, Optional

from ...core.agent import AgentInterface
from ...core.kpi_base import DomainShiftKPI
from ...core.results import EvalResult

logger = logging.getLogger(__name__)


class DsGeneralizationGap(DomainShiftKPI):
    """KPI-DF-053: absolute difference between the performance on the reference and on the shifted domain.

    gap = |R_ref - R_shift|, without any training on the shifted domain. The same gap
    is computed for each baseline, so that the agent's gap can be compared with the
    part of it that the shift itself causes.

    Parameters
    ----------
    agent, env, env_shift, model_path, check_spaces
        See :class:`DomainShiftKPI`.
    baselines : mapping, optional
        Name -> agent (e.g. a heuristic) evaluated on both domains; only ``evaluate`` is called.
    """
    name = "generalization_gap"

    def __init__(self,
                 agent: AgentInterface,
                 env: Any,
                 env_shift: Any,
                 model_path: Optional[str] = None,
                 check_spaces: bool = True,
                 baselines: Optional[Mapping[str, AgentInterface]] = None):
        super().__init__(agent, env, env_shift, model_path=model_path, check_spaces=check_spaces)
        self.baselines = dict(baselines or {})

    def compute(self,
                metric: str = "mean_reward",
                train_steps: int = 0,
                save_path: Optional[str] = None) -> dict:
        """Compute the generalization gap of the agent and of the baselines.

        Parameters
        ----------
        metric : str
            Metric to compare, higher is better. The ``*_reward`` values of the results are this metric.
        train_steps : int
            Training steps on the reference domain before the evaluations; 0: the agent
            (or the checkpoint of ``model_path``) is already trained.
        save_path : str, optional
            Folder of ``generalization_gap_{results,history}.json``.

        Returns
        -------
        dict
            ``agent`` and, per baseline, ``baselines[name]``: ``reference_reward``, ``shift_reward``,
            ``reward_drop`` = reference - shift (positive: worse on the shifted domain),
            ``generalization_gap`` = |reference - shift|, ``relative_gap`` = gap / |reference|
            (None if the reference reward is 0) and ``gap_std_error`` (None without per-episode values).
            ``agent_vs_baselines[name]``: ``gap_difference`` and ``relative_gap_difference``, agent minus
            baseline (positive: the agent is more sensitive to the shift than the baseline).
            Also ``metric`` and ``train_steps``.
        """
        self._start({"metric": metric, "train_steps": train_steps, "baselines": sorted(self.baselines)})
        if train_steps > 0:
            logger.info("Training the agent for %d steps on the reference domain", train_steps)
            self.agent.train(self.env, train_steps)

        agent = self._gap(self.agent, metric, prefix="")
        logger.info("Agent: generalization gap %.4f (reference %.4f, shift %.4f)",
                    agent["generalization_gap"], agent["reference_reward"], agent["shift_reward"])

        baselines, comparison = {}, {}
        for name, baseline in self.baselines.items():
            gap = baselines[name] = self._gap(baseline, metric, prefix=f"{name}/")
            relative = (None if agent["relative_gap"] is None or gap["relative_gap"] is None
                        else agent["relative_gap"] - gap["relative_gap"])
            comparison[name] = {"gap_difference": agent["generalization_gap"] - gap["generalization_gap"],
                                "relative_gap_difference": relative}
            logger.info("Baseline '%s': generalization gap %.4f (reference %.4f, shift %.4f); "
                        "agent minus baseline: gap %.4f, relative gap %s",
                        name, gap["generalization_gap"], gap["reference_reward"], gap["shift_reward"],
                        comparison[name]["gap_difference"],
                        "n/a" if relative is None else f"{relative:.4f}")

        return self._finish({"metric": metric,
                             "train_steps": int(train_steps),
                             "agent": agent,
                             "baselines": baselines,
                             "agent_vs_baselines": comparison},
                            save_path)

    def _gap(self, agent: AgentInterface, metric: str, prefix: str) -> dict:
        """Evaluate ``agent`` on both domains, record the evaluations and return its gap."""
        reference = agent.evaluate(self.env)
        shift = agent.evaluate(self.env_shift)
        self._record(0, {f"{prefix}reference": reference, f"{prefix}shift": shift})
        r_ref, r_shift = reference.get(metric), shift.get(metric)
        drop = r_ref - r_shift
        return {"reference_reward": float(r_ref),
                "shift_reward": float(r_shift),
                "reward_drop": float(drop),
                "generalization_gap": float(abs(drop)),
                "relative_gap": None if r_ref == 0 else float(abs(drop) / abs(r_ref)),
                "gap_std_error": _std_error(reference, shift, metric)}


def _std_error(reference: EvalResult, shift: EvalResult, metric: str) -> Optional[float]:
    """Standard error of R_ref - R_shift from the per-episode rewards (independent episodes).

    Only for ``mean_reward``, the metric the per-episode values are for, and with at least
    2 episodes on each domain; None otherwise.
    """
    if metric != "mean_reward":
        return None
    a, b = reference.episode_rewards, shift.episode_rewards
    if not a or not b or len(a) < 2 or len(b) < 2:
        return None

    def variance(x):
        mean = sum(x) / len(x)
        return sum((v - mean) ** 2 for v in x) / (len(x) - 1)

    return float(math.sqrt(variance(a) / len(a) + variance(b) / len(b)))
