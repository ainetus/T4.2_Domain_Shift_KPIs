# Description
The absolute difference between the performance (e.g., rewards) of an agent in the training (source) domain and in a shifted (target) domain. This metric quantifies the extent of performance loss due to a domain shift.

# Objective
An agent trained on a source domain is deployed in conditions that may differ from it: a configuration of the environment that was not observed during training, or a perturbation of the source domain. The generalization gap measures, without any adaptation, how much of the agent's performance carries over to such a target domain. Comparing it with the gap of simple baselines (e.g. a do-nothing or a shortest-path policy) tells whether the gap comes from the agent or from the target domain itself, which may be harder or easier for any policy.

This KPI contributes to evaluating the Reliability of the AI-based assistant when dealing with real-world conditions which may differ from the source domain, as part of Task 4.2 evaluation objectives, and O4 main project objective.

# Formula
Let $R_{ref}$ and $R_{shift}$ be the performance (mean episode reward by default, or any other metric) of the agent, trained on the reference domain, evaluated on the reference and shifted domains. The generalization gap is:

$GG = |R_{ref} - R_{shift}|$

The same quantities are computed for each baseline $b$ (e.g. do-nothing), and the agent is compared with it by:

$GG - GG_b \quad \text{and} \quad \frac{GG}{|R_{ref}|} - \frac{GG_b}{|R_{ref,b}|}$

A positive difference means that the agent is more sensitive to the shift than the baseline. The relative difference is the fairer comparison when the agent and the baseline have very different reward levels.

The agent is loaded from `model_path` and, if `train_steps > 0`, first trained on the reference domain. Every evaluation is saved in `generalization_gap_history.json`.

# Results
| Key | Meaning |
|---|---|
| `agent`, `baselines.<name>` | Values of the agent (from `[agent]` and `model_path`), and of each baseline (from `[baselines]`, never trained) |
| ↳ `reference_reward`, `shift_reward` | $R_{ref}$, $R_{shift}$ (value of `metric`) |
| ↳ `reward_drop` | $R_{ref} - R_{shift}$: positive if worse on the shifted domain |
| ↳ `generalization_gap` | $GG = \lvert R_{ref} - R_{shift} \rvert$, **the KPI** |
| ↳ `relative_gap` | $GG / \lvert R_{ref} \rvert$, None if $R_{ref} = 0$ |
| ↳ `gap_std_error` | standard error of $R_{ref} - R_{shift}$ from the episode rewards (mean reward, ≥ 2 episodes per domain) |
| `agent_vs_baselines.<name>` | `gap_difference` $= GG - GG_b$, `relative_gap_difference`; positive: the agent is more sensitive to the shift than the baseline |
| `metric`, `train_steps` | settings of the run |

# Unit of the measurement
Same unit as the metric (reward units by default); the relative gap has no unit.

# Usage
```python
from domain_shift_kpis import DsGeneralizationGap

kpi = DsGeneralizationGap(agent, env, env_shift, model_path="trained_models/PPO_SB3/PPO_SB3.zip",
                          baselines={"do_nothing": do_nothing_agent})
results = kpi.compute(metric="mean_reward", save_path="results")
print(results["agent"]["generalization_gap"], results["agent_vs_baselines"])
```
or, from a configuration file, with the baselines of the domain (`make_baselines`) listed in a `[baselines]` section:
```bash
python -m domain_shift_kpis --config configs/railway_generalization_gap.ini
python -m domain_shift_kpis --config configs/ai4realnet_small_generalization_gap.ini
```
Baselines: railway `shortest_path`, `do_nothing`; power grid `do_nothing`.
