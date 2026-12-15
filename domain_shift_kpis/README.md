# domain_shift_kpis

Domain shift KPIs for RL agents, generic over the use cases (power grid, railway, ATM). The package is self-contained: the power grid environments, agents and training functions of the former package now live in `domains/power_grid`. The former package is archived, unchanged apart from its name, as `old/domain_shift_kpis_bkp` with its scripts; nothing here imports it.

## KPIs
- [`DsAdaptation`](kpis/adaptation/README.md) (formerly `DsAdaptationTime`): KPI-DF-052 adaptation time, KPI-DF-057 performance drop and the forgetting, from one fine-tuning run. The adaptation time has the same algorithm and results as the former `domain_shift_kpis_bkp.adaptation_time` (checked by `tests/test_kpis.py::test_adaptation_time_matches_v1`, skipped once `old/` is removed).
- KPI-DF-053 [Domain shift generalization gap](kpis/generalization_gap/README.md): new, compared with the baselines of the domain (`make_baselines`, `[baselines]` section of the configuration).
- KPI-DF-090 [Domain shift forgetting rate](kpis/forgetting_rate/README.md): new.

## Structure
```
domain_shift_kpis/
├── core/                    # independent of any simulator
│   ├── agent.py             # AgentInterface (load / train(env, steps) / evaluate(env)) + FunctionalAgent
│   ├── results.py           # EvalResult: mean/std reward, per-episode values, domain metrics
│   ├── env.py               # EnvPair (original + shifted env), space compatibility check
│   ├── kpi_base.py          # DomainShiftKPI: agent reload, history, saving
│   └── finetune.py          # fine-tuning loop shared by the KPIs
├── kpis/                    # one sub-package per KPI, registered in kpis.KPIS
│   ├── adaptation/
│   ├── forgetting_rate/
│   └── generalization_gap/
├── domains/                 # make_env_pair() + make_agent() per use case, imported lazily
│   ├── power_grid/          # Grid2Op
│   │   ├── envs.py, agents.py   # make_env_pair(), make_agent(), make_baselines(), evaluate()
│   │   ├── utils.py             # env builders, MinimalInterventionRewardWrapper, ASSETS
│   │   ├── custom_agent.py      # CustomAgent (SB3 PPO), train / evaluate
│   │   ├── base_agent.py        # BaseAgent ABC (base of CustomAgent)
│   │   └── assets/              # discrete action spaces (*.npz)
│   ├── railway/             # Flatland, see domains/railway/README.md
│   └── atm/                 # BlueSky (to implement)
├── utils/                   # config parsing, JSON, plotting
├── run.py                   # python -m domain_shift_kpis --config <file.ini>
└── tests/
```

The KPIs only see an `AgentInterface` and two environments, so the same KPI code runs on the three use cases; everything simulator-specific lives in `domains/<use_case>`.

## Differences with the former package
| | `domain_shift_kpis_bkp` | `domain_shift_kpis` |
|---|---|---|
| Agent contract | `train_fun`/`eval_fun` + kwargs passed to `compute()` | `AgentInterface` given to the KPI; `FunctionalAgent` wraps the same `train`/`evaluate` functions |
| Evaluation output | `(mean, std)` tuple | `EvalResult` (tuples still accepted), any metric selectable with `metric=` |
| Model loading | in `__init__` | at the start of each `compute()`: KPIs run one after the other all start from the checkpoint |
| Fine-tuning chunk | `min_train_steps`, overridden by `train_kwargs["train_steps"]` | `train_steps` argument of `compute()` |
| Saved files | `kpi_results.json`, `history.json` | `<kpi>_results.json`, `<kpi>_history.json` (no overwrite between KPIs) |
| History | reward lists | steps + every evaluation per environment, readable by `utils.plot_history` |
| Configuration | `eval()` of dicts in `[DEFAULT]` | one section per step, values parsed with `ast.literal_eval` |
| Entry point | `old/main.py`, Grid2Op and adaptation time only | `python -m domain_shift_kpis`, any KPI and domain |

## Usage
```bash
python -m domain_shift_kpis --config configs/case14_adaptation_time.ini
python -m domain_shift_kpis --config configs/case14_forgetting_rate.ini
python -m domain_shift_kpis --config configs/ai4realnet_small_forgetting_rate.ini
python -m domain_shift_kpis --config configs/ai4realnet_small_generalization_gap.ini
# railway (conda env envs/railway.yml), see domains/railway/README.md
python -m domain_shift_kpis --config configs/railway_adaptation_time.ini
python -m domain_shift_kpis --config configs/railway_generalization_gap.ini
```
Submissions (`make_agent`, `train`, `evaluate`, see [submission/powergrid_agent.py](../submission/powergrid_agent.py) and [submission/railway_agent.py](../submission/railway_agent.py)) are supported with `module = submission.powergrid_agent` in the `[agent]` section.

From Python:
```python
from domain_shift_kpis import DsForgettingRate
from domain_shift_kpis.domains import get_domain

domain = get_domain("power_grid")
envs = domain.make_env_pair(env_name="l2rpn_case14_sandbox", shift="opponent")
agent = domain.make_agent(envs, eval_kwargs={"n_eval_episodes": 10})
kpi = DsForgettingRate(agent, envs.env, envs.env_shift, model_path="trained_models/PPO_SB3/PPO_SB3.zip")
results = kpi.compute(fine_tune_budget=100_000, train_steps=5_000, acceptance_threshold=200.)
```

## Adding a KPI
1. Create `kpis/<kpi_name>/` with a subclass of `DomainShiftKPI` defining `name` and `compute()`; use `_start`, `_record`, `_finish` and, if it fine-tunes the agent, `fine_tune_iter`.
2. Register it in `kpis/__init__.py` (`KPIS`).
3. Add a README (description, objective, formula, unit) and tests with the fakes of `tests/fakes.py`.

## Adding a domain
Implement `make_env_pair(**kwargs) -> EnvPair` and `make_agent(env_pair, train_kwargs, eval_kwargs, **kwargs) -> AgentInterface` in `domains/<domain>/__init__.py` (see `railway` for a complete example and the `atm` stub). A domain outside this package can also be used by giving its module path as `domain` in the configuration.

## Tests
```bash
python -m pytest domain_shift_kpis/tests
```
The tests use scripted agents and do not need any simulator, except `test_railway.py`, skipped without flatland-rl.

## Former package (`old/domain_shift_kpis_bkp`)
The former package and its scripts are archived in `old/` (see `old/README.md`). It can be deleted once these scripts are no longer needed; the tests of this package then skip the v1/v2 equivalence check.
