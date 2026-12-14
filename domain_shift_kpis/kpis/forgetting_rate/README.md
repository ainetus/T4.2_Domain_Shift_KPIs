# Description
The share of its performance on the original (source) domain that an agent loses when its policy is fine-tuned on a shifted (target) domain. It measures the catastrophic forgetting caused by the adaptation to a domain shift.

# Objective
Adapting an RL agent to a shifted domain, e.g. by fine-tuning it on the new conditions, should not make it unable to operate in the conditions it was originally trained for: the original domain usually remains the nominal situation, and the system may come back to it at any time. An agent which adapts quickly (see the [adaptation time](../adaptation/README.md)) but forgets the original domain in the process cannot be deployed safely. The forgetting rate complements the adaptation time by quantifying this side effect of the adaptation.

This KPI contributes to evaluating the Reliability of the AI-based assistant when dealing with real-world conditions which may differ from the source domain, as part of Task 4.2 evaluation objectives, and O4 main project objective.

# Formula
Let $R_{orig}(k)$ and $R_{shift}(k)$ be the performance (mean episode reward by default, or any other higher-is-better metric) of the agent on the original and shifted domains after $k$ fine-tuning steps on the shifted domain. The forgetting after $k$ steps is:

$F(k) = \max(0, R_{orig}(0) - R_{orig}(k))$

and the forgetting rate at the end of fine-tuning, after $K$ steps, is:

$FR = \frac{F(K)}{|R_{orig}(0)|}$

$K$ is either the whole fine-tuning budget or, if an acceptance threshold $\epsilon$ is given, the first $k$ for which the agent has adapted to the shift, i.e. $\max(0, R_{orig}(0) - R_{shift}(k)) < \epsilon$ (same criterion as the adaptation time). In the latter case $K$ is the adaptation time and $FR$ the forgetting caused by the adaptation. As for the adaptation time, $\epsilon$ is in units of the metric or, with `threshold_mode="relative"`, a fraction of $R_{orig}(0)$; the effective value is recorded in the history (`threshold`).

The KPI also reports $F(K)$ in units of the metric, the largest forgetting observed during fine-tuning $\max_k F(k)$, and the performances on both domains before and after fine-tuning. The whole curves $R_{orig}(k)$, $R_{shift}(k)$ and $F(k)$ are saved in `forgetting_rate_history.json` and can be plotted with `domain_shift_kpis.utils.plot_history`.

# Unit of the measurement
A ratio without unit: 0 means that the agent keeps its whole performance on the original domain, 1 means that it loses all of it. It is undefined when $R_{orig}(0) = 0$.

# Usage
```python
from domain_shift_kpis import DsForgettingRate

kpi = DsForgettingRate(agent, env, env_shift, model_path="trained_models/PPO_SB3/PPO_SB3.zip")
results = kpi.compute(fine_tune_budget=100_000, train_steps=5_000, acceptance_threshold=200., save_path="results")
print(results["forgetting_rate"])
```
or, from a configuration file: `python -m domain_shift_kpis --config configs/case14_forgetting_rate.ini`.
