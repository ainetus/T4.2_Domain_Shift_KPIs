"""Power grid agent plugged into the domain shift KPIs (template).

Copy this file and replace the default agent (PPO of ``CustomAgent`` on ai4realnet_small)
by yours in ``make_agent``, ``train`` and ``act``; keep ``evaluate``, which runs the same
episodes for every agent. Run it with ``scripts/power_grid/run_domain_shift.py``.

The environments are Grid2Op ``GymEnv`` built from the ``[env]`` section of
``configs/ai4realnet_small_*.ini``: observation of the listed attributes, discrete
``set_bus`` actions of ``ai4realnet_small_whole_action_space_merged.npz``. With
``--model-path``, the agent needs a ``load(path)`` method, called before each KPI.
"""
from domain_shift_kpis.domains.power_grid import custom_agent
from domain_shift_kpis.domains.power_grid.agents import evaluate_on_scenarios, pick_scenarios
from domain_shift_kpis.domains.power_grid.utils import make_agent_ai4realnet_small


def make_agent(name, env, env_gym):
    """The agent, before training or loading.

    Parameters
    ----------
    name : str
        Agent name, also the file name of its checkpoints.
    env : grid2op.Environment
        Reference (normal) environment.
    env_gym : GymEnv
        Its gym version, whose spaces the agent observes and acts in.
    """
    return make_agent_ai4realnet_small(name=name, env=env, env_gym=env_gym)


def train(agent, env, train_steps, **kwargs):
    """Train ``agent`` on ``env`` for ``train_steps`` more steps and return it.

    Called repeatedly during the fine-tuning on the shifted environment. ``kwargs``:
    the ``[train]`` section (``load_path``, ``save_path``, ``save_freq``, ...).
    """
    return custom_agent.train(agent, env, train_steps=train_steps, **kwargs)


def act(agent, gym_obs):
    """Index of the action of ``agent`` for the gym observation ``gym_obs``."""
    if agent.vec_normalize is not None:
        gym_obs = agent.vec_normalize.normalize_obs(gym_obs)
    action, _ = agent.nn_model.predict(gym_obs, deterministic=True)
    return int(action)


class _Policy:
    """``predict`` interface of :func:`evaluate_on_scenarios` around :func:`act`."""

    def __init__(self, agent):
        self.agent = agent

    def predict(self, obs, deterministic=True):
        return act(self.agent, obs), None


def evaluate(agent, env, n_eval_episodes=5, scenarios=None, scenario_seed=0, **kwargs):
    """Mean reward of ``agent`` on the same ``n_eval_episodes`` chronics of ``env`` at every call."""
    if scenarios is None:
        scenarios = pick_scenarios(env, n_eval_episodes, scenario_seed)
    return evaluate_on_scenarios(_Policy(agent), env, scenarios, seed=scenario_seed)
