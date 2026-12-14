import os
import re
from typing import Optional
import numpy as np
import gymnasium as gym
import grid2op
from grid2op.Environment import Environment
from grid2op.Chronics import (
    GridStateFromFileWithForecasts,
    GridStateFromFileWithForecastsWithMaintenance,
    GridStateFromFileWithForecastsWithoutMaintenance)
from grid2op.gym_compat import GymEnv, BoxGymObsSpace, DiscreteActSpaceGymnasium

# for oponnent line disconnection
from grid2op.Action import PowerlineSetAction
from grid2op.Opponent import RandomLineOpponent, BaseActionBudget

from lightsim2grid import LightSimBackend
from stable_baselines3.ppo import MlpPolicy

from l2rpn_baselines.PPO_SB3.utils import remove_non_usable_attr

from .custom_agent import CustomAgent
from .heuristics import GymEnvWithRecoDN

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


class MinimalInterventionRewardWrapper(gym.Wrapper):
    """Penalize any action other than do-nothing while the grid is safe (max rho below ``safe_max_rho``).

    ``rho_extractor`` gets rho from the observation (the observation itself by
    default); do-nothing is the action ``donothing_gym_action`` (0 in this repo).
    """
    def __init__(self, env, safe_max_rho=0.95, penalty=0.01,
                donothing_gym_action=0, rho_extractor=lambda obs: obs):
        super().__init__(env)
        self.safe_max_rho = safe_max_rho
        self.penalty = penalty
        self.donothing_gym_action = donothing_gym_action
        self.rho_extractor = rho_extractor
        self._last_obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        rho_before = float(np.max(self.rho_extractor(self._last_obs))) \
            if self._last_obs is not None else 0.0
        obs, reward, terminated, truncated, info = self.env.step(action)
        if action != self.donothing_gym_action and rho_before < self.safe_max_rho:
            reward = float(reward) - self.penalty
        self._last_obs = obs
        return obs, reward, terminated, truncated, info


def make_gymenv(env: Environment,
                obs_attr_to_keep=["rho"], 
                act_to_keep=("set_bus",)):
    """Create a gymnasium environment from grid2op

    Parameters
    ----------
    env : `Environment`
        A grid2op.env
    obs_attr_to_keep : list, optional
        the list of attributes to keep for an observation, by default ["rho"]
    act_to_keep : tuple, optional
        the list of action types to include in the gym environment action space, by default ("set_bus",)

    Returns
    -------
    _type_
        _description_
    """    
    act_attr_to_keep = remove_non_usable_attr(env, act_to_keep)
    # print("****************", act_attr_to_keep)
    env_gym = GymEnv(env)
    env_gym.observation_space.close()
    env_gym.observation_space = BoxGymObsSpace(env.observation_space,
                                               attr_to_keep=obs_attr_to_keep)
    env_gym.action_space.close()
    env_gym.action_space = DiscreteActSpaceGymnasium(env.action_space,
                                                     attr_to_keep=act_attr_to_keep)
    
    return env_gym

def create_env(env_name: str,
               reward_class = None,
               obs_attr_to_keep=["rho"], 
               act_to_keep=("set_bus",),
               chronics_filter: str=".*0$",
               seed=1234
               ):
    env = grid2op.make(env_name, 
                       backend=LightSimBackend(), 
                       reward_class=reward_class)
    env.seed(seed)
    env.chronics_handler.real_data.set_filter(lambda x: re.match(chronics_filter, x) is not None)
    env.chronics_handler.real_data.reset()
    
    env_gym = make_gymenv(env, obs_attr_to_keep, act_to_keep)
    return env, env_gym

def create_env_op(env_name,
                  reward_class,
                  seed,
                  obs_attr_to_keep=["rho"],
                  act_to_keep=("set_bus",),
                  chronics_filter: Optional[str]=None):
    """Create the opponent environment with line attacks

    It is used to evaluate the capability of the agent when encountering data drift

    Parameters
    ----------
    env_name : _type_
        _description_
    seed : _type_
        _description_
    chronics_filter : str, optional
        regex applied to the chronics names via `set_filter`, by default None
        (no filtering, all chronics available). Pass the same value used for
        `create_env`'s `chronics_filter` if you want `env`/`env_shift` to be
        sampling from the same chronic subset, so comparisons between them
        aren't confounded by also comparing different chronic selections.

    Returns
    -------
    _type_
        _description_
    """
    kwargs_opponent={"lines_attacked": ["1_3_3", "1_4_4", "3_6_15", "9_10_12", "11_12_13", "12_13_14"]}

    env = grid2op.make(env_name,
                       backend=LightSimBackend(),
                       # chronics_class=ChangeNothing
                       # chronics_class=ChangeNothing,
                       opponent_attack_cooldown=12*24, # 12 time stamps per hour (every 5 minutes), 1 attack per day is authorized
                       opponent_attack_duration=12*4, # 4 hours the delay to be able to reconnect the line
                       opponent_action_class=PowerlineSetAction,
                       opponent_class=RandomLineOpponent,
                       opponent_budget_class=BaseActionBudget,
                       opponent_budget_per_ts=0.5, # The higher this number, the faster the the opponent will regenerate its budget.
                       opponent_init_budget=0,  # It is set to 0 to “give” the agent a bit of time before the opponent is triggered.
                       kwargs_opponent=kwargs_opponent,
                       reward_class=reward_class
                      )
    env.seed(seed=seed)
    if chronics_filter is not None:
        env.chronics_handler.real_data.set_filter(lambda x: re.match(chronics_filter, x) is not None)
        env.chronics_handler.real_data.reset()

    env_gym = make_gymenv(env,
                          obs_attr_to_keep=obs_attr_to_keep,
                          act_to_keep=act_to_keep)

    return env, env_gym

def make_gymenv_ai4realnet_small(env: Environment, 
                                 obs_attr_to_keep: list=["rho"],
                                 action_space_strategy: str="read_from_file",
                                 action_space_path: Optional[str]="whole_action_space.npz",
                                 act_to_keep=("set_bus",),
                                 shuffle_chronics=True,
                                 heuristics: Optional[dict]=None):
    """Create a gymnasium environment from grid2op

    ``heuristics``: arguments of ``GymEnvWithRecoDN`` (e.g. ``{"safe_max_rho": 0.95}``)
    to let heuristics play the safe steps; ``None`` for a plain ``GymEnv``.

    Parameters
    ----------
    env : `Environment`
        A grid2op.env
    obs_attr_to_keep : list, optional
        the list of attributes to keep for an observation, by default ["rho"]
    act_to_keep : tuple, optional
        the list of action types to include in the gym environment action space, by default ("set_bus",)

    Returns
    -------
    _type_
        _description_
    """
    # act_attr_to_keep = remove_non_usable_attr(env, act_to_keep)
    # print("****************", act_attr_to_keep)
    if heuristics is None:
        env_gym = GymEnv(env, shuffle_chronics=shuffle_chronics)
    else:
        env_gym = GymEnvWithRecoDN(env, shuffle_chronics=shuffle_chronics, **heuristics)
    env_gym.observation_space.close()
    env_gym.observation_space = BoxGymObsSpace(env.observation_space,
                                               attr_to_keep=obs_attr_to_keep)
    env_gym.action_space.close()
    if action_space_strategy=="from_list":
        env_gym.action_space = DiscreteActSpaceGymnasium(env.action_space,
                                                         attr_to_keep=act_to_keep)
    else:
        if action_space_path is None:
            raise Exception("The action space path should be indicated.")
        act_space_data = np.load(os.path.join(ASSETS, action_space_path), allow_pickle=True)["action_space"]
        act_space = DiscreteActSpaceGymnasium(env.action_space, action_list=act_space_data)
        env_gym.action_space = act_space
        
    return env_gym

def create_env_ai4realnet_small(env_name: str,
                                reward_class = None,
                                obs_attr_to_keep=["rho"], 
                                action_space_strategy: str="read_from_file",
                                action_space_path: Optional[str]="whole_action_space.npz",
                                act_to_keep=("set_bus",),
                                seed=1234,
                                heuristics: Optional[dict]=None):
    """create an environment for ai4realnet_small
    
    This function creates an environment without opponent and without maintenance operations

    Parameters
    ----------
    env_name : str
        _description_
    reward_class : _type_, optional
        _description_, by default None
    obs_attr_to_keep : list, optional
        _description_, by default ["rho"]
    act_to_keep : tuple, optional
        _description_, by default ("set_bus",)
    chronics_filter : str, optional
        _description_, by default ".*0$"
    seed : int, optional
        _description_, by default 1234

    Returns
    -------
    _type_
        _description_
    """
    # kwargs_no_opp = grid2op.Opponent.get_kwargs_no_opponent()
    env = grid2op.make(env_name,
                    #    data_feeding_kwargs={"gridvalueClass": GridStateFromFileWithForecastsWithoutMaintenance},
                       reward_class=reward_class,
                       backend=LightSimBackend())
                    #    **kwargs_no_opp)

    # DC forecasts: AC simulate() diverged on most stressed states (a few % with DC); set before reset()
    param = env.parameters
    param.FORECAST_DC = True
    env.change_parameters(param)

    env.seed(seed)
    # env.chronics_handler.real_data.set_filter(lambda x: re.match(chronics_filter, x) is not None)
    # env.chronics_handler.real_data.reset()
    env.reset()
    
    env_gym = make_gymenv_ai4realnet_small(env=env, 
                                           obs_attr_to_keep=obs_attr_to_keep, 
                                           action_space_strategy=action_space_strategy,
                                           action_space_path=action_space_path,
                                           act_to_keep=act_to_keep,
                                           heuristics=heuristics)
    return env, env_gym

# def create_env_opponent_ai4realnet_small(env_name, 
#                                          reward_class, 
#                                          seed,
#                                          action_space_strategy: str="read_from_file",
#                                          action_space_path: Optional[str]="whole_action_space.npz",
#                                          obs_attr_to_keep=["rho"], 
#                                          act_to_keep=("set_bus",)):
    
#     env = grid2op.make(env_name, 
#                     #    data_feeding_kwargs={"gridvalueClass": GridStateFromFileWithForecastsWithMaintenance},
#                        reward_class=reward_class,
#                        backend=LightSimBackend()
#                        )
#     env.seed(seed=seed)
#     env.reset()
    
#     env_gym = make_gymenv_ai4realnet_small(env=env, 
#                                            obs_attr_to_keep=obs_attr_to_keep, 
#                                            action_space_strategy=action_space_strategy,
#                                            action_space_path=action_space_path,
#                                            act_to_keep=act_to_keep)
    
#     return env, env_gym

def build_substation_action_index(env, verbose=True):
    """All unitary topology actions, grouped by substation: ``{sub_id: [actions]}``."""
    if verbose:
        print("Building full single-substation action space (one-time cost)...")
    all_actions = env.action_space.get_all_unitary_topologies_set(env.action_space)
    by_sub = {}
    for action in all_actions:
        modif_subs = action.as_dict().get("set_bus_vect", {}).get("modif_subs_id", [])
        for sub_id in modif_subs:
            by_sub.setdefault(int(sub_id), []).append(action)
    if verbose:
        print(f"  {len(all_actions)} total actions across {len(by_sub)} substations")
    return by_sub


def relevant_substations(env, obs, top_n_lines=3):
    """Substations at the ends of the ``top_n_lines`` most loaded lines."""
    top_lines = np.argsort(-obs.rho)[:top_n_lines]
    subs = set()
    for line_id in top_lines:
        subs.add(int(env.line_or_to_subid[line_id]))
        subs.add(int(env.line_ex_to_subid[line_id]))
    return subs


def build_redispatch_candidates(env, action_space, ramp_fractions=(1.0, 0.5, 0.25)):
    """Single-generator redispatch actions of ``+fraction * max_ramp_up`` and
    ``-fraction * max_ramp_down`` for each redispatchable generator and fraction.
    """
    candidates = []
    for gen_id in np.flatnonzero(env.gen_redispatchable):
        up = env.gen_max_ramp_up[gen_id]
        down = env.gen_max_ramp_down[gen_id]
        for frac in ramp_fractions:
            if up > 0:
                candidates.append(action_space({"redispatch": [(int(gen_id), float(frac * up))]}))
            if down > 0:
                candidates.append(action_space({"redispatch": [(int(gen_id), float(-frac * down))]}))
    return candidates


def simulate_best(obs, candidates, rng, max_candidates=300):
    """``(best_rho, best_action)`` among at most ``max_candidates`` simulated candidates, ``(None, None)`` if none is legal."""
    if len(candidates) > max_candidates:
        idx = rng.choice(len(candidates), size=max_candidates, replace=False)
        candidates = [candidates[i] for i in idx]

    best_rho, best_action = None, None
    for candidate in candidates:
        _obs, _rew, _done, _info = obs.simulate(candidate, time_step=1)
        if _info["exception"]:
            continue
        candidate_rho = _obs.rho.max()
        if best_rho is None or candidate_rho < best_rho:
            best_rho, best_action = candidate_rho, candidate
    return best_rho, best_action


def make_agent(name, env, env_gym):
    """make a PPO agent from environment

    Parameters
    ----------
    env : `Environment`
        grid2op.Environment
    env_gym : `GymEnv`
        A gym environment corresponding to the grid2op environment
    """    
    logs_dir = "model_logs"
    if logs_dir is not None:
        if not os.path.exists(logs_dir):
            os.mkdir(logs_dir)
        model_path = os.path.join(logs_dir, "PPO_SB3")
    
    net_arch=[200, 200, 200]
    policy_kwargs = {}
    policy_kwargs["net_arch"] = net_arch
    
    nn_kwargs = {
            "policy": MlpPolicy,
            "env": env_gym,
            "verbose": True,
            "learning_rate": 3e-4,
            "tensorboard_log": model_path,
            "policy_kwargs": policy_kwargs,
            "device": "auto"
    }
        
    agent = CustomAgent(name=name,
                        g2op_action_space=env.action_space,
                        gym_act_space=env_gym.action_space,
                        gym_obs_space=env_gym.observation_space,
                        nn_kwargs=nn_kwargs
                        )

    return agent


def make_agent_ai4realnet_small(name, env, env_gym,
                                net_arch=(512, 512, 512),
                                learning_rate=3e-4,
                                learning_rate_final=1e-5,
                                gamma=0.98,
                                clip_range=0.2,
                                batch_size=256,
                                ent_coef=0.01,
                                tensorboard_log="model_logs"):
    """PPO agent for ai4realnet_small, trained from scratch.

    Larger network than :func:`make_agent`, decaying learning rate and entropy
    bonus for the larger observation and action spaces. ``tensorboard_log`` is
    relative to the working directory.
    """
    model_path = os.path.join(tensorboard_log, name or "PPO_SB3")
    os.makedirs(model_path, exist_ok=True)

    policy_kwargs = {"net_arch": list(net_arch)}

    def lr_schedule(progress_remaining):
        return learning_rate_final + (learning_rate - learning_rate_final) * progress_remaining

    nn_kwargs = {
        "policy": MlpPolicy,
        "env": env_gym,
        "verbose": True,
        "learning_rate": lr_schedule,
        "n_steps": 2048,
        "batch_size": batch_size,
        "gamma": gamma,
        "clip_range": clip_range,
        # a float: PPO does not accept a schedule for ent_coef
        "ent_coef": ent_coef,
        "max_grad_norm": 0.5,
        # without it, approx_kl reached 0.09-0.15 per update and destabilized the value function
        "target_kl": 0.03,
        "tensorboard_log": model_path,
        "policy_kwargs": policy_kwargs,
        "device": "auto",
    }

    agent = CustomAgent(name=name,
                        g2op_action_space=env.action_space,
                        gym_act_space=env_gym.action_space,
                        gym_obs_space=env_gym.observation_space,
                        nn_kwargs=nn_kwargs
                        )

    return agent
