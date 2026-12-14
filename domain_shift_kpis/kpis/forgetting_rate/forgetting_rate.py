import logging
from typing import Optional

from ...core.finetune import fine_tune_iter
from ...core.kpi_base import DomainShiftKPI

logger = logging.getLogger(__name__)


class DsForgettingRate(DomainShiftKPI):
    """KPI-DF-090: share of the original performance lost when fine-tuning on the shifted domain.

    The agent is fine-tuned by chunks of ``train_steps``, evaluated on both
    environments after each, until the budget is spent or, with
    ``acceptance_threshold``, until it adapted. forgetting(k) = max(0, R_orig(0) - R_orig(k));
    forgetting rate = forgetting(K) / |R_orig(0)|.
    """
    name = "forgetting_rate"

    def compute(self,
                fine_tune_budget: int,
                train_steps: int = int(1e3),
                acceptance_threshold: Optional[float] = None,
                metric: str = "mean_reward",
                threshold_mode: str = "absolute",
                save_path: Optional[str] = None) -> dict:
        """Compute the forgetting rate.

        Parameters
        ----------
        fine_tune_budget : int
            Maximum fine-tuning steps.
        train_steps : int
            Fine-tuning steps between two evaluations.
        acceptance_threshold : float, optional
            Stop once max(0, R_orig(0) - R_shift(k)) is below it; ``None``: whole budget.
        metric : str
            Metric to compare, higher is better.
        threshold_mode : str
            ``"absolute"`` or ``"relative"`` (``acceptance_threshold`` as a fraction of R_orig(0));
            the effective threshold is ``threshold`` in the history.
        save_path : str, optional
            Folder of ``forgetting_rate_{results,history}.json``.

        Returns
        -------
        dict
            ``forgetting_rate`` (None if R_orig(0) is 0), ``forgetting``, ``max_forgetting``,
            ``original_before/after``, ``shift_before/after``, ``fine_tune_steps`` (K),
            ``adapted`` (None without ``acceptance_threshold``).
        """
        self._check_threshold_mode(threshold_mode)
        self._start({"fine_tune_budget": fine_tune_budget,
                     "train_steps": train_steps,
                     "acceptance_threshold": acceptance_threshold,
                     "threshold_mode": threshold_mode,
                     "metric": metric})

        original = self.agent.evaluate(self.env)
        shift = self.agent.evaluate(self.env_shift)
        self._record(0, {"original": original, "shift": shift})
        reference = original.get(metric)
        shift_before = shift.get(metric)
        self.history["forgetting"] = [0.0]

        adapted, threshold = None, None
        if acceptance_threshold is not None:
            threshold = self._acceptance_threshold(acceptance_threshold, threshold_mode, reference)
            adapted = max(0.0, reference - shift_before) < threshold
        fine_tune_steps = 0

        if adapted:
            logger.info("No fine-tuning required: the agent already performs well on the shifted domain.")
        else:
            for steps, evals in fine_tune_iter(self.agent, self.env_shift,
                                               {"original": self.env, "shift": self.env_shift},
                                               budget=fine_tune_budget, train_steps=train_steps):
                fine_tune_steps = steps
                original, shift = evals["original"], evals["shift"]
                forgetting = max(0.0, reference - original.get(metric))
                self._record(steps, evals)
                self.history["forgetting"].append(forgetting)
                logger.info("After %d fine-tuning steps: %s original=%.2f, shift=%.2f, forgetting=%.2f",
                            steps, metric, original.get(metric), shift.get(metric), forgetting)
                if threshold is not None and max(0.0, reference - shift.get(metric)) < threshold:
                    adapted = True
                    break

        forgetting = self.history["forgetting"][-1]
        if reference == 0:
            logger.warning("The original performance is 0: the relative forgetting rate is undefined.")
            forgetting_rate = None
        else:
            forgetting_rate = forgetting / abs(reference)
        logger.info("Forgetting rate: %s (forgetting of %.2f after %d steps)",
                    forgetting_rate, forgetting, fine_tune_steps)

        return self._finish({"forgetting_rate": None if forgetting_rate is None else float(forgetting_rate),
                             "forgetting": float(forgetting),
                             "max_forgetting": float(max(self.history["forgetting"])),
                             "original_before": float(reference),
                             "original_after": float(original.get(metric)),
                             "shift_before": float(shift_before),
                             "shift_after": float(shift.get(metric)),
                             "fine_tune_steps": int(fine_tune_steps),
                             "adapted": adapted},
                            save_path)
