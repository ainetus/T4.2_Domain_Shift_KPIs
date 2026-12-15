"""Power grid agents, wrapped into the domain-agnostic ``AgentInterface``."""
import importlib
import logging
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
from stable_baselines3.common.evaluation import evaluate_policy

from ...core.agent import AgentInterface, FunctionalAgent
from ...core.env import EnvPair
from ...core.results import EvalResult
from . import custom_agent
from .utils import make_agent as make_default_agent
from .utils import make_agent_ai4realnet_small

logger = logging.getLogger(__name__)

BUILDERS = {
    "default": make_default_agent,
    "ai4realnet_small": make_agent_ai4realnet_small,
}


def make_agent(env_pair: EnvPair,
               name: str = "PPO_SB3",
               module: Optional[str] = None,
               builder: str = "default",
               builder_kwargs: Optional[dict] = None,
               train_kwargs: Optional[dict] = None,
               eval_kwargs: Optional[dict] = None) -> FunctionalAgent:
    """Build a power grid agent.

    Parameters
    ----------
    env_pair : EnvPair
    name : str
        Agent name, also the file name of its checkpoints.
    module : str, optional
        Submission module (e.g. ``submission.powergrid_agent``) with ``make_agent(name, env, env_gym)``,
        ``train`` and ``evaluate``; default: ``CustomAgent`` with ``custom_agent.train`` and :func:`evaluate`.
    builder : str
        Without ``module``: ``"default"`` or ``"ai4realnet_small"`` (see ``utils``).
    builder_kwargs : dict, optional
        Arguments of the builder, e.g. ``tensorboard_log``.
    train_kwargs, eval_kwargs : dict, optional
        Forwarded to the training and evaluation functions.
    """
    env, env_gym = env_pair.extras["g2op_env"], env_pair.env
    if module is not None:
        submission = importlib.import_module(module)
        model = submission.make_agent(name=name, env=env, env_gym=env_gym)
        train_fn, eval_fn = submission.train, submission.evaluate
    else:
        if builder not in BUILDERS:
            raise ValueError(f"Unknown builder '{builder}'; available builders: {sorted(BUILDERS)}")
        model = BUILDERS[builder](name=name, env=env, env_gym=env_gym, **(builder_kwargs or {}))
        train_fn, eval_fn = custom_agent.train, evaluate
    return PowerGridAgent(model, train_fn, eval_fn, train_kwargs=train_kwargs, eval_kwargs=eval_kwargs)


class PowerGridAgent(FunctionalAgent):
    """``FunctionalAgent`` whose reload also resets the observation normalization."""

    def load(self, path: str) -> None:
        # CustomAgent.load sets vec_normalize only if the checkpoint has one
        if hasattr(self.model, "vec_normalize"):
            self.model.vec_normalize = None
        # keep our tensorboard_log, not the one saved in the checkpoint
        tensorboard_log = getattr(getattr(self.model, "nn_model", None), "tensorboard_log", None)
        self.model.load(path)
        if tensorboard_log is not None and getattr(self.model, "nn_model", None) is not None:
            self.model.nn_model.tensorboard_log = tensorboard_log



class DoNothingModel:
    """Stands for an SB3 model in :func:`evaluate`: always plays the gym action ``action``."""

    def __init__(self, action: int):
        self.action = int(action)
        self.vec_normalize = None

    @property
    def nn_model(self):
        return self

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        obs = np.asarray(obs)
        if obs.ndim > 1:  # VecEnv: one action per environment
            return np.full(obs.shape[0], self.action), state
        return self.action, state


def do_nothing_index(env) -> int:
    """Index of the do-nothing action in the discrete action space of a (wrapped) Grid2Op gym environment.

    Grid2Op adds it at index 0 only when it builds the action list itself, not for a given list.
    """
    do_nothing = _grid2op_env(env).action_space({})
    space = env.action_space
    for index in range(space.n):
        if space.from_gym(index) == do_nothing:
            return index
    raise ValueError("The discrete action space has no do-nothing action")


class DoNothingAgent(AgentInterface):
    """Do-nothing baseline: plays the do-nothing action of each environment, evaluated by :func:`evaluate`."""

    def __init__(self, eval_kwargs: Optional[dict] = None):
        self.eval_kwargs = dict(eval_kwargs or {})
        self._actions: Dict[int, int] = {}

    def train(self, env, steps: int) -> None:
        raise NotImplementedError("The do_nothing baseline is not trainable")

    def evaluate(self, env) -> EvalResult:
        if id(env) not in self._actions:
            self._actions[id(env)] = do_nothing_index(env)
        return evaluate(DoNothingModel(self._actions[id(env)]), env, **self.eval_kwargs)


BASELINES = {"do_nothing": DoNothingAgent}


def make_baselines(env_pair: EnvPair,
                   names: Sequence[str] = ("do_nothing",),
                   eval_kwargs: Optional[dict] = None) -> Dict[str, AgentInterface]:
    """Baselines of the KPIs that compare the agent with them (e.g. the generalization gap).

    Parameters
    ----------
    names : sequence of str
        ``do_nothing``.
    eval_kwargs : dict, optional
        Arguments of :func:`evaluate`, as for the agent (same episodes with ``fixed_scenarios``).
    """
    unknown = sorted(set(names) - set(BASELINES))
    if unknown:
        raise ValueError(f"Unknown baselines {unknown}; available baselines: {sorted(BASELINES)}")
    return {name: BASELINES[name](eval_kwargs=eval_kwargs) for name in names}


def evaluate(agent, env, scenarios: Optional[Sequence] = None, fixed_scenarios: bool = False,
             scenario_seed: int = 0, **kwargs) -> EvalResult:
    """``custom_agent.evaluate`` with per-episode values and the ``mean_episode_length`` metric.

    By default, each call continues through the chronics of ``env``. With
    ``scenarios`` or ``fixed_scenarios``, every call runs the same episodes, for
    episode-by-episode comparisons (see :func:`evaluate_on_scenarios`).

    Parameters
    ----------
    scenarios : sequence, optional
        Chronics (names or indices), one episode each.
    fixed_scenarios : bool
        Without ``scenarios``: ``n_eval_episodes`` chronics drawn with ``scenario_seed``.
    scenario_seed : int
        Seed of the draw and of the episodes.
    **kwargs
        Arguments of ``evaluate_policy`` (``n_eval_episodes``, ``deterministic``).
    """
    vec_normalize = getattr(agent, "vec_normalize", None)
    # nothing to apply with norm_obs=False
    if vec_normalize is not None and not vec_normalize.norm_obs:
        vec_normalize = None
    if scenarios is not None or fixed_scenarios:
        if scenarios is None:
            scenarios = pick_scenarios(env, kwargs.get("n_eval_episodes", 10), scenario_seed)
        return evaluate_on_scenarios(agent.nn_model, env, scenarios, seed=scenario_seed,
                                     vec_normalize=vec_normalize,
                                     deterministic=kwargs.get("deterministic", True))
    if vec_normalize is not None:
        env = custom_agent._rewrap_with_normalization_stats(vec_normalize, custom_agent._as_vec_env(env))
    kwargs["return_episode_rewards"] = True
    rewards, lengths = evaluate_policy(agent.nn_model, env, **kwargs)
    return EvalResult.from_episodes(rewards, lengths, mean_episode_length=float(np.mean(lengths)))


def chronics_names(env) -> List[str]:
    """Names of the chronics (scenarios) of a Grid2Op gym environment, sorted."""
    real_data = _grid2op_env(env).chronics_handler.real_data
    if not hasattr(real_data, "available_chronics"):
        raise TypeError(f"{type(real_data).__name__} has no list of chronics to pick scenarios from")
    return sorted(os.path.basename(os.path.normpath(path)) for path in real_data.available_chronics())


def pick_scenarios(env, n: int, seed: int = 0) -> List[str]:
    """``n`` chronics of ``env`` drawn with ``seed``; datasets with the same chronic names get the same ones."""
    names = chronics_names(env)
    if n > len(names):
        raise ValueError(f"Cannot pick {n} scenarios among the {len(names)} chronics of the environment")
    picked = np.random.default_rng(seed).choice(len(names), size=n, replace=False)
    return [names[i] for i in sorted(picked)]


def evaluate_on_scenarios(model, env, scenarios: Sequence, seed: int = 0, vec_normalize=None,
                          deterministic: bool = True) -> EvalResult:
    """One episode per chronic of ``scenarios``, each with a seed derived from ``seed`` (same opponent attacks).

    ``env`` is a (wrapped) Grid2Op ``GymEnv``, not a VecEnv. Its random state is
    then reseeded from itself, so that the training that follows does not replay
    the evaluation seeds.
    """
    if hasattr(env, "num_envs"):
        raise TypeError("evaluate_on_scenarios expects a single gym environment, not a VecEnv")
    g2op_env = _grid2op_env(env)
    restore_seed = int(g2op_env.space_prng.randint(np.iinfo(np.int32).max))
    rewards, lengths = [], []
    try:
        for i, scenario in enumerate(scenarios):
            obs, _ = env.reset(seed=int(seed) * 100_003 + i, options={"time serie id": scenario})
            total, length, done = 0.0, 0, False
            while not done:
                if vec_normalize is not None:
                    obs = vec_normalize.normalize_obs(obs)
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, _ = env.step(int(action))
                total += float(reward)
                length += 1
                done = terminated or truncated
            unwrapped = env.unwrapped
            if hasattr(unwrapped, "episode_steps"):  # GymEnvWithRecoDN: every Grid2Op step
                total, length = unwrapped.episode_reward, unwrapped.episode_steps
            rewards.append(total)
            lengths.append(length)
    finally:
        g2op_env.seed(restore_seed)
    logger.info("Evaluated on scenarios %s: rewards %s", list(scenarios), [round(r, 1) for r in rewards])
    return EvalResult.from_episodes(rewards, lengths, mean_episode_length=float(np.mean(lengths)))


def _grid2op_env(env):
    """The Grid2Op environment behind a (wrapped) ``GymEnv``."""
    g2op_env = getattr(env.unwrapped, "init_env", None)
    if g2op_env is None:
        raise TypeError(f"{type(env).__name__} does not wrap a Grid2Op GymEnv")
    return g2op_env
