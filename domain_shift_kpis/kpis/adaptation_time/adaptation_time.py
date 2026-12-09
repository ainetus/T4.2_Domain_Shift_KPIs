import logging
from typing import Optional

from ...core.finetune import fine_tune_iter
from ...core.kpi_base import DomainShiftKPI

logger = logging.getLogger(__name__)


class DsAdaptationTime(DomainShiftKPI):
    """KPI-DF-052: fine-tuning steps on the shifted domain until the performance drop
    max(0, original - shifted) is below ``acceptance_threshold``.

    The agent is fine-tuned by chunks of ``train_steps`` and re-evaluated on the
    shifted environment after each. With ``consecutive`` > 1, the drop must stay
    below the threshold that many evaluations in a row; the adaptation time is the
    first of them (the last is ``confirmed_at`` in the history).
    """
    name = "adaptation_time"

    def compute(self,
                acceptance_threshold: float,
                fine_tune_budget: int,
                train_steps: int = int(1e3),
                metric: str = "mean_reward",
                consecutive: int = 1,
                save_path: Optional[str] = None) -> dict:
        """Compute the adaptation time.

        Parameters
        ----------
        acceptance_threshold : float
            Drop below which the agent is adapted.
        fine_tune_budget : int
            Maximum fine-tuning steps.
        train_steps : int
            Fine-tuning steps between two evaluations.
        metric : str
            Metric to compare, higher is better.
        consecutive : int
            Evaluations in a row below the threshold during fine-tuning.
        save_path : str, optional
            Folder of ``adaptation_time_{results,history}.json``.

        Returns
        -------
        dict
            ``status`` (adapted within the budget), ``performance_drop`` (at the end),
            ``adaptation_time`` (fine-tuning steps used).
        """
        if int(consecutive) != consecutive or consecutive < 1:
            raise ValueError("consecutive must be a positive integer")
        consecutive = int(consecutive)
        self._start({"acceptance_threshold": acceptance_threshold,
                     "fine_tune_budget": fine_tune_budget,
                     "train_steps": train_steps,
                     "metric": metric,
                     "consecutive": consecutive})

        original = self.agent.evaluate(self.env)
        shift = self.agent.evaluate(self.env_shift)
        self._record(0, {"original": original, "shift": shift})
        reference = original.get(metric)

        performance_drop = max(0.0, reference - shift.get(metric))
        self.history["performance_drop"] = [performance_drop]
        logger.info("Performance drop of %.2f (%s) on the shifted domain", performance_drop, metric)
        adapted = performance_drop < acceptance_threshold
        adaptation_time = 0

        if adapted:
            logger.info("No adaptation required: the agent already performs well on the shifted domain.")
        else:
            run_start, run_length = None, 0  # current run of evaluations below the threshold
            for steps, evals in fine_tune_iter(self.agent, self.env_shift, {"shift": self.env_shift},
                                               budget=fine_tune_budget, train_steps=train_steps):
                adaptation_time = steps
                performance_drop = max(0.0, reference - evals["shift"].get(metric))
                self._record(steps, evals)
                self.history["performance_drop"].append(performance_drop)
                logger.info("After %d fine-tuning steps: performance drop of %.2f", steps, performance_drop)
                if performance_drop < acceptance_threshold:
                    run_start = steps if run_length == 0 else run_start
                    run_length += 1
                    if run_length >= consecutive:
                        adapted = True
                        adaptation_time = run_start
                        self.history["confirmed_at"] = int(steps)
                        break
                else:
                    run_length = 0

        if adapted:
            logger.info("The agent adapted its policy after %d steps (acceptance threshold %s).",
                        adaptation_time, acceptance_threshold)
        else:
            logger.warning("The agent could not adapt its policy to the domain shift after %d steps.",
                           adaptation_time)

        return self._finish({"status": bool(adapted),
                             "performance_drop": float(performance_drop),
                             "adaptation_time": int(adaptation_time)},
                            save_path)
