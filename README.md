[![cov](imgs/coverage.svg)](https://github.com/AI4REALNET/T4.2_Domain_Shift_KPIs/actions)
# T4.2_Domain_Shift_KPIs
The repository provides a list of functions to compute the domain shift KPIs introduced in D4.1 of the project.

## The list of KPIs
- [x] KPI-DF-052 Domain shift adaptation time, KPI-DF-057 performance drop and the forgetting, from one fine-tuning run: [`DsAdaptation`](domain_shift_kpis/kpis/adaptation/README.md)

- [x] KPI-DF-053 [Domain shift generalization gap](domain_shift_kpis/kpis/generalization_gap/README.md) (compared with do-nothing / shortest-path baselines)
- [ ] KPI-DF-054 Domain shift out of domain detection accuracy
- [ ] KPI-DF-055 Domain shift policy robustness
- [ ] KPI-DF-056 Domain shift robustness to domain parameters
- [x] KPI-DF-090 [Domain shift forgetting rate](domain_shift_kpis/kpis/forgetting_rate/README.md) (full forgetting curve; the forgetting after fine-tuning is also reported by `DsAdaptation`)

## Installation guide
Create an environment using Conda (recommended)
```bash
conda create -n env_name python=3.8
conda activate env_name
```

Create a virtual environment
```bash
cd my-project-folder
pip3 install -U virtualenv
python3 -m virtualenv my_env
source my_env/bin/activate
```

Install the dependencies for a spcific use case
```bash
pip install -U ".[<use_case>]"
```

To contribute
```bash
pip3 install -e ".[<use_case>]"
```

The `<use_case>` could be one of the the following:
- `powergrid`: Already implemented. Provides the dependencies for power grid digital environment (grid2Op).
- `railway`: Provides the dependencies for railway digital environment (flatland), see [domains/railway](domain_shift_kpis/domains/railway/README.md) and `envs/railway.yml`.
- `atm`: TO BE IMPLEMENTED. It will provide the dependencies for air traffic management digital environment (BlueSky).

## Package structure
The package `domain_shift_kpis` is generic over the use cases: the KPIs (`kpis/`) only see an agent and two environments, and everything simulator-specific lives in `domains/<use_case>` (`power_grid`, `railway`, `atm`). See [domain_shift_kpis/README.md](domain_shift_kpis/README.md) for the details.

Everything from before this version is archived in [`old/`](old/README.md): the former package (`old/domain_shift_kpis_bkp`), its scripts (`main*.py`, `train_*.py`, `eval_*.py`, ...) and configurations, and all the results produced so far (`old/results`). `domain_shift_kpis` does not depend on it. New results are written to `results/` and the configurations are in `configs/`.

## Requirements
Two major requirements for these KPIs are:
1. **Agent**: an object implementing `AgentInterface` (`load(path)`, `train(env, steps)`, `evaluate(env)`). An existing agent with a `load` function and two functions for its training and evaluation is wrapped with `FunctionalAgent`:

```python
from domain_shift_kpis import DsAdaptation, FunctionalAgent
from submission.powergrid_agent import make_agent, train, evaluate

agent = FunctionalAgent(make_agent(name, env, env_gym), train, evaluate, train_kwargs=train_kwargs, eval_kwargs=eval_kwargs)
kpi = DsAdaptation(agent, env, env_shift, model_path="path_to_weights")
results = kpi.compute(acceptance_threshold=200., fine_tune_budget=int(15e3), train_steps=int(1e3))
```

2. **Environments**: two gym-like environments simulating the normal (`env`) and the shifted (`env_shift`) distributions. Each domain builds them with `make_env_pair`; for the power grid domain, the shifted environment is either the same grid with an opponent disconnecting power lines (`shift="opponent"`) or another Grid2Op dataset (`shift="dataset"`, e.g. `ai4realnet_small_shift`), see [envs.py](domain_shift_kpis/domains/power_grid/envs.py).

## A working example
Adaptation time of a PPO agent on `l2rpn_case14_sandbox` with an opponent in the shifted environment:

```python
from domain_shift_kpis import DsAdaptation
from domain_shift_kpis.domains.power_grid import make_env_pair, make_agent

envs = make_env_pair(env_name="l2rpn_case14_sandbox", shift="opponent", seed=42,
                     reward_class="LinesCapacityReward",
                     obs_attr_to_keep=["rho"], act_to_keep=["set_bus"])

model_path = "trained_models/PPO_SB3/PPO_SB3.zip"
agent = make_agent(envs, name="PPO_SB3",
                   train_kwargs={"load_path": model_path,
                                 "save_path": "trained_models/PPO_SB3_FINETUNE",
                                 "save_freq": 5000,
                                 "norm_obs": False},  # PPO_SB3.zip was trained without VecNormalize
                   eval_kwargs={"n_eval_episodes": 10, "deterministic": True})

kpi = DsAdaptation(agent, envs.env, envs.env_shift, model_path=model_path)
results = kpi.compute(acceptance_threshold=200.,
                      fine_tune_budget=int(15e3),
                      train_steps=int(1e3),
                      save_path="results/case14/adaptation_time")
```

The same computation from a configuration file: `python -m domain_shift_kpis --config configs/case14_adaptation_time.ini`.

The output variable representing the results of the KPI (`results`) is a dictionary with the following keys:
- `status`: A boolean that becomes `True` if the agent were able to adapt its strategy, i.e., the difference of performance between original and shifted distribution is less than an `acceptance_threshold`. This threshold is set to $200$ in the above example.
- `performance_drop`: The drop in performance when the agent is evaluated on the shifted distribution in comparison to the original one, at the end of the adaptation period (its evolution is stored in the history).
- `initial_performance_drop`: The same drop, before fine-tuning.
- `adaptation_time`: The number of fine-tuning steps required by the agent to adapt its strategy. When `status` is `False`, this shows only the number of steps that the agent tried without success to adapt its strategy.
- `forgetting`: The performance the agent lost on the original distribution by fine-tuning on the shifted one (0 when no fine-tuning was needed).

`DsAdaptationTime` and `kpi = adaptation_time` in the configurations are still accepted as former names of `DsAdaptation`.

## Power grid: evaluate your agent under domain shift
Shift ai4realnet_small -> ai4realnet_small_shift (see [run_domain_shift.py](scripts/power_grid/run_domain_shift.py)).

1. Install the power grid environment: `pip install -e ".[powergrid]"`.
2. Copy [submission/powergrid_agent.py](submission/powergrid_agent.py) and replace the default agent by yours in `make_agent`, `train` and `act` (keep `evaluate`). Your agent should be trained on ai4realnet_small.
3. Check that it plugs in, then run the experiment:
```bash
python scripts/power_grid/run_domain_shift.py --agent path/to/my_agent.py --quick
python scripts/power_grid/run_domain_shift.py --agent path/to/my_agent.py --model-path path/to/checkpoint --name my_agent
```
The adaptation time and forgetting rate are written to `results/ai4realnet_small/domain_shift/my_agent/`.

## Railway: evaluate your agent under domain shift
The railway domain (Flatland) comes with four shifted distributions of the reference one
(ECML 2026 scene_1, 10 trains): `scene_2`, `random_30x30`, `traffic_20_trains` and
`disruptions_malf100` (see [run_domain_shift.py](scripts/railway/run_domain_shift.py)).

1. Install the railway environment: `conda env create -f envs/railway.yml && conda activate ds_railway && pip install -e . --no-deps`.
2. Copy [submission/railway_agent.py](submission/railway_agent.py) and replace the default agent by yours in `make_agent`, `train` and `act_many` (keep `evaluate`). Your agent should be trained on the reference distribution.
3. Check that it plugs in (a few minutes), then run the experiment:
```bash
python scripts/railway/run_domain_shift.py --agent path/to/my_agent.py --quick
python scripts/railway/run_domain_shift.py --agent path/to/my_agent.py --model-path path/to/checkpoint --name my_agent
```
The adaptation time and forgetting rate of each shift are written to `results/railway/domain_shift/my_agent/`. A full run takes hours per shift and KPI: split it with `--shifts` and `--kpis` (e.g. one job per shift on a cluster).

## Performance visualization
Once the KPI computed, the history of the agent's performance trying to adapt its policy to domains shift is stored in `<kpi>_history.json` (here `adaptation_history.json`) in `save_path`. This history could be visualized easily using the plotting capabilities provided as follows:
```python
from domain_shift_kpis.utils import plot_history

plot_history("results/case14/adaptation_time/adaptation_history.json")
```
![an image](./imgs/visualization_example.png)

As can be seen in this image, the considered agent were not able to adapt its strategy to domain shift, and the performance (rewards) remains enough below its performance on original distribution.
