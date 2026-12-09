"""Power grid (Grid2Op) environment pairs, built with ``utils``."""
from typing import Optional, Sequence

from grid2op import Reward

from .utils import (
    MinimalInterventionRewardWrapper, create_env, create_env_ai4realnet_small, create_env_op)

from ...core.env import EnvPair

SHIFTS = ("opponent", "dataset")


def make_env_pair(env_name: str,
                  shift: str = "opponent",
                  shift_env_name: Optional[str] = None,
                  seed: int = 42,
                  reward_class: str = "LinesCapacityReward",
                  obs_attr_to_keep: Sequence[str] = ("rho",),
                  act_to_keep: Sequence[str] = ("set_bus",),
                  chronics_filter: Optional[str] = ".*0$",
                  shift_chronics_filter: Optional[str] = None,
                  action_space_path: Optional[str] = None,
                  min_intervention_wrapper: bool = False,
                  heuristics: Optional[dict] = None) -> EnvPair:
    """Build the original and shifted Grid2Op environments.

    Parameters
    ----------
    env_name : str
        Name of the Grid2Op environment, e.g. ``l2rpn_case14_sandbox``.
    shift : str
        ``"opponent"``: the same grid with a ``RandomLineOpponent`` in the shifted env;
        ``"dataset"``: two datasets, ``env_name`` and ``shift_env_name`` (default ``env_name + "_shift"``).
    reward_class : str
        Name of a class of ``grid2op.Reward``.
    chronics_filter, shift_chronics_filter : str, optional
        Regex on the chronics names of each environment (``"opponent"`` only).
    action_space_path : str, optional
        Action list in ``assets`` (``"dataset"`` only); default: built from ``act_to_keep``.
    min_intervention_wrapper : bool
        Wrap both environments in ``MinimalInterventionRewardWrapper``.
    heuristics : dict, optional
        Arguments of ``GymEnvWithRecoDN`` (``"dataset"`` only): the agent acts only in
        stressed states, lines are reconnected automatically.
    """
    if shift not in SHIFTS:
        raise ValueError(f"Unknown shift '{shift}'; available shifts: {SHIFTS}")
    if heuristics is not None and shift != "dataset":
        raise ValueError("heuristics are only available with shift='dataset'")
    reward = getattr(Reward, reward_class)
    obs_attr_to_keep = list(obs_attr_to_keep)
    act_to_keep = list(act_to_keep)

    if shift == "opponent":
        env, env_gym = create_env(env_name,
                                  reward_class=reward,
                                  obs_attr_to_keep=obs_attr_to_keep,
                                  act_to_keep=act_to_keep,
                                  chronics_filter=chronics_filter,
                                  seed=seed)
        env_shift, env_gym_shift = create_env_op(env_name,
                                                 reward_class=reward,
                                                 seed=seed,
                                                 obs_attr_to_keep=obs_attr_to_keep,
                                                 act_to_keep=act_to_keep,
                                                 chronics_filter=shift_chronics_filter)
        if min_intervention_wrapper:
            env_gym = _wrap_min_intervention(env_gym)
            env_gym_shift = _wrap_min_intervention(env_gym_shift)
    else:
        kwargs = dict(seed=seed, reward_class=reward_class, obs_attr_to_keep=obs_attr_to_keep,
                      act_to_keep=act_to_keep, action_space_path=action_space_path,
                      min_intervention_wrapper=min_intervention_wrapper, heuristics=heuristics)
        env, env_gym = make_env(env_name, **kwargs)
        env_shift, env_gym_shift = make_env(shift_env_name or f"{env_name}_shift", **kwargs)

    return EnvPair(env=env_gym, env_shift=env_gym_shift,
                   extras={"g2op_env": env, "g2op_env_shift": env_shift})


def make_env(env_name: str,
             seed: int = 42,
             reward_class: str = "LinesCapacityReward",
             obs_attr_to_keep: Sequence[str] = ("rho",),
             act_to_keep: Sequence[str] = ("set_bus",),
             action_space_path: Optional[str] = None,
             min_intervention_wrapper: bool = False,
             heuristics: Optional[dict] = None):
    """``(g2op_env, gym_env)`` of one dataset, as each side of ``make_env_pair(shift="dataset")``."""
    env, env_gym = create_env_ai4realnet_small(
        env_name,
        reward_class=getattr(Reward, reward_class),
        obs_attr_to_keep=list(obs_attr_to_keep),
        act_to_keep=list(act_to_keep),
        action_space_strategy="from_list" if action_space_path is None else "read_from_file",
        action_space_path=action_space_path,
        seed=seed,
        heuristics=heuristics)
    if min_intervention_wrapper:
        env_gym = _wrap_min_intervention(env_gym)
    return env, env_gym


def _wrap_min_intervention(env_gym):
    rho = rho_slice(env_gym.observation_space)
    return MinimalInterventionRewardWrapper(env_gym, rho_extractor=lambda obs: obs[rho])


def rho_slice(obs_space) -> slice:
    """Position of ``rho`` in a ``BoxGymObsSpace`` vector (attributes in the space's own order)."""
    start = 0
    for name in obs_space._attr_to_keep:
        length = len(obs_space._dict_properties[name][0])
        if name == "rho":
            return slice(start, start + length)
        start += length
    raise ValueError("'rho' must be among the observation attributes to use the minimal intervention wrapper")
