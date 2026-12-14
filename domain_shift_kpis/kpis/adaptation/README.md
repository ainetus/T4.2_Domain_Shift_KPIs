# DsAdaptation
`DsAdaptation` (formerly `DsAdaptationTime`) fine-tunes the agent on the shifted domain once and reports, from that run:
- KPI-DF-052 `adaptation_time` (below);
- KPI-DF-057 `performance_drop`, the drop on the shifted domain at the end of fine-tuning (`initial_performance_drop`: before it);
- `forgetting`, the performance lost on the original domain (last section).

# Description 
The time or number of episodes required for the agent to regain a specific level of performance in the shifted domain after the domain shift has occurred. It can be used to evaluate how quickly an agent can adapt to new environmental conditions.  

# Objective
Domain adaptation (DA) is a sub-field of transfer learning. DA can be defined as the capability to deploy a model trained in one or more source domains into a different target domain. We consider that the source and target domains have the same feature space. In this sense, it is important for RL based agents to have a reasonable adaptation time to a new domain which may present a slight shift from the source domain. However, the adaptation time should also consider the performance drop into its computation, as a high performance drop after the adaptation could not be tolerated.  

This KPI contributes to evaluating Reliability of the AI-based assistant when dealing with real-world conditions which may be slightly different from source domain, as part of Task 4.2 evaluation objectives, and O4 main project objective. 

# Formula
The adaptation time could be computed as the sum of episodes required for an agent to regain a specific level of performance in the shifted domain after the domain shift has occurred. It could be presented schematically as follows:

![domain shift adaptation time](../../../imgs/ds_adapatation_time.png)

In term of formula, we can compute it as: 

$\sum_{t=t_{shift}}^T 1 \{R_{t_{shift}-1} - R_t > \epsilon\}$ 

Where 1 is indicator function and becomes one when the difference between the reward computed before the occurrence of the domain shift (
$t_{shift}-1$) and the reward at the time steps after the domain shift ($[t_{shift};T]$) is higher than a threshold $\epsilon$. The value of the threshold could be dependent to the domain and the sensitivity.  

In `DsAdaptation.compute`, the parameter `consecutive` (1 by default) asks for the drop to stay below the threshold for that many evaluations in a row during fine-tuning, so that one favourable evaluation of a noisy metric does not end the adaptation. The adaptation time is then the fine-tuning time at the first evaluation of that run, and the time at which it was confirmed is recorded in the history (`confirmed_at`).

The threshold $\epsilon$ is given in units of the metric (`threshold_mode="absolute"`, default) or as a fraction of the performance on the original domain before fine-tuning (`threshold_mode="relative"`, e.g. `acceptance_threshold=0.2` for 20 % of $R_{orig}$), which does not depend on the scale of the reward. The effective threshold is recorded in the history (`threshold`). The results report the performance drop both before fine-tuning (`initial_performance_drop`) and at the end of it (`performance_drop`).

Once fine-tuning ends, the agent is evaluated again on the original domain: `forgetting` $= \max(0, R_{orig}^{before} - R_{orig}^{after})$ is the performance it lost on the original domain by adapting to the shift (0 when no fine-tuning was needed). The full forgetting curve, measured at every evaluation, is available separately with [`DsForgettingRate`](../forgetting_rate/README.md).

# Unit of the measurement
Time in terms of number of time steps or number of episodes required for an agent to adapt its policy to domain shift. The performance drops and the forgetting are in units of the metric (the mean episode reward by default).