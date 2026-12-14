import os
from typing import Optional, Union

import numpy as np

from .serialization import load_json


def plot_history(history: Union[str, dict],
                 metric: str = "mean_reward",
                 save_path: Optional[str] = None,
                 show: bool = True):
    """Evaluations of a KPI history against the fine-tuning steps.

    One curve per environment (+/- std for ``mean_reward``); one evaluated only
    once is a horizontal line.

    Parameters
    ----------
    history : str or dict
        A ``<kpi>_history.json`` path or the ``history`` attribute of a KPI.
    metric : str
        ``mean_reward`` or any metric reported in the evaluations.
    """
    from matplotlib import pyplot as plt

    if isinstance(history, str):
        if not os.path.exists(history):
            raise FileNotFoundError(f"No history file at {history}")
        history = load_json(history)

    steps = np.asarray(history["steps"])
    fig, ax = plt.subplots(figsize=(8, 6))
    for env_name, evals in history["evaluations"].items():
        values = np.array([_metric(e, metric) for e in evals])
        if len(values) == 1 and len(steps) > 1:
            ax.axhline(values[0], linestyle="--", label=f"{env_name} (before fine-tuning)")
            continue
        x = steps[:len(values)]
        line, = ax.plot(x, values, marker="o", label=env_name)
        if metric == "mean_reward":
            std = np.array([e["std_reward"] for e in evals])
            ax.fill_between(x, values - std, values + std, alpha=0.2, color=line.get_color())
    ax.set_xlabel("Fine-tuning steps")
    ax.set_ylabel(metric)
    ax.set_title(history.get("kpi", ""))
    ax.grid()
    ax.legend()
    if save_path is not None:
        fig.savefig(save_path)
    if show:
        plt.show()
    return fig


def _metric(evaluation: dict, metric: str) -> float:
    if metric in evaluation:
        return evaluation[metric]
    return evaluation["metrics"][metric]
