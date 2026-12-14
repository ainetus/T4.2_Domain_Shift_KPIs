# Railway domain (Flatland)

Domain shift KPIs on Flatland with a classic RL agent: the actor-critic of the
[ECML 2026 starterkit](https://github.com/flatland-association/ecml2026-starterkit)
(`reinforcement_learning/`), fine-tuned with a masked PPO.

## Environment
```bash
conda env create -f envs/railway.yml      # flatland-rl 4.2.6, torch 2.9.1 (CPU)
conda activate ds_railway
pip install -e . --no-deps
python -m pytest domain_shift_kpis/tests   # includes tests/test_railway.py
```

## Workflow
```bash
# 1. is there a gap worth measuring? policies x candidate domains
python scripts/railway/gap_check.py --n-eval 20 --out results/railway/gap_check
# 2. reference agent: PPO on the reference domain only (best.pt = model_path of the KPI)
python scripts/railway/train_reference.py --config configs/railway_adaptation_time.ini \
    --init starterkit --steps 1000000 --out trained_models/railway/scene_1_starterkit_seed0
# 3. KPI
python -m domain_shift_kpis --config configs/railway_adaptation_time.ini
```
Set `OMP_NUM_THREADS=1` when running several of them in parallel: the network is small
and the time goes into stepping Flatland. On a SLURM cluster, the same steps run as job
arrays (domains of the gap check, inits x seeds of the training and of the KPI), see
[scripts/railway/hpc/README.md](../../../scripts/railway/hpc/README.md).

## Domains
A KPI environment is a `RailwayScenarios`: a distribution of scenarios with
disjoint seeds for training (`0, 1, ...`, a new scenario per episode) and for
evaluation (`100000...`, the same `n_eval_episodes` scenarios at every evaluation).
Each episode runs on a fresh copy of the environment, so a seed always gives the
same scenario, malfunctions included.

| `source` | Scenarios | Shift parameters |
|---|---|---|
| `ecml2026` (default) | ECML 2026 competition topology (150 x 120, 25 cities, 5 scenes), lines and timetables re-sampled by the starterkit `sampling_env_generator` | `scene`, `line_length`, `n_agents` (int or `[lo, hi]`), `speed_ratios`, `malfunction_interval`, `malfunction_duration` |
| `generator` | random sparse maps of `flatland.env_generation.env_generator` | all `env_generator` arguments (`n_agents`, `x_dim`, `n_cities`, `malfunction_interval`, `speed_ratios`...) |
| `files` | persisted environments, e.g. the [Zenodo set](https://zenodo.org/records/17182258) of KPI-PF-026 | `train_files` / `eval_files` (glob patterns under `root`), malfunction overrides |

Default pair: reference `scene_1`, shift `scene_2`, 10 trains, no intermediate stop.
With `shift_source`, the shift comes from another source than the reference, e.g.
`configs/railway_adaptation_time_random.ini`: reference `scene_1` of `ecml2026`, shift
on random 30 x 30 `generator` maps with the parameters of Zenodo `Test_00`.

Gap check of the 6 reference agents trained on scene_1 (1M steps, 0.58-0.63 on scene_1):
the gain of training transfers fully to scene_2/scene_3 (no drop, adaptation time 0), the
other ECML 2026 variants are harder for every policy (shortest_path included), while on
random maps (shortest_path as good as on scene_1) the gain does not transfer: that is the
shift of `railway_adaptation_time_random.ini`.
Scenes overlap: scene_4 = scene_1 + scene_3 and scene_5 contains all stations, while
scene_1 and scene_2 share a single station, so nearly all shifted routes are new.
In the Zenodo set, `Test_00` and `Test_01` are identical files; with only 10 maps per
Test, keep separate levels for training and evaluation (e.g. `Level_[0-6]` / `Level_[7-9]`).

## Agent and metrics
- Observation: `FastTreeObsBuilder` of the starterkit (36 normalized features + 5-action
  mask), independent of the map size and number of trains, so both domains share their
  spaces. One network is shared by all trains.
- `make_agent(checkpoint="starterkit")` starts from the starterkit checkpoint
  (`assets/ecml2026/starterkit_checkpoint.pt`, training data not documented upstream);
  the KPIs reload `model_path` anyway.
- PPO (`ppo.py`, parameters in the `[train]` section): transitions at the steps where a
  train needs an action and has a choice; reward = ECML2026 reward / `max_episode_steps`
  + progress towards the next stop + arrival bonus. The rollout continues across the
  `train_steps` chunks of the KPI. `train_steps` / `fine_tune_budget` count environment steps.
- Evaluation (greedy): `mean_reward` is the official ECML 2026 normalized score (in
  [0, 1], 1 = every train on time); `metrics` hold `success_rate` (fraction of trains
  arrived), `raw_reward` and `mean_episode_length`.

## Vendored files
`observation.py`, `sampling.py`, `policy.py` and `assets/ecml2026/` come from the
ECML 2026 starterkit (MIT, Flatland Association, commit `54edacd`), see the header of
each file for the changes.
