import os
import sys
import copy
import pickle
from typing import Optional
import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.ppo import MlpPolicy
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, BaseCallback
from stable_baselines3.common.callbacks import StopTrainingOnRewardThreshold, StopTrainingOnNoModelImprovement
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, sync_envs_normalization

from grid2op.Observation import BaseObservation
from grid2op.Action import BaseAction
from grid2op.Reward import LinesCapacityReward
from grid2op.gym_compat import GymEnv
from l2rpn_baselines.PPO_SB3.utils import SB3Agent

from .base_agent import BaseAgent

class CustomAgent(SB3Agent, BaseAgent):
    def __init__(self,
                 name: str,
                 g2op_action_space,
                 gym_act_space,
                 gym_obs_space,
                 nn_type=PPO,
                 nn_path=None,
                 nn_kwargs=None,
                 custom_load_dict=None,
                 gymenv=None,
                 iter_num=None,
                 device="cpu"):
        if name is None:
            name = "PPO_SB3"

        SB3Agent.__init__(self, g2op_action_space, gym_act_space, gym_obs_space,
                          nn_type, nn_path, nn_kwargs, custom_load_dict,
                          gymenv, iter_num)
        BaseAgent.__init__(self, name)
        
        self._loaded = False
        self.device = device
        # observation normalization of the checkpoint, applied by act()
        self.vec_normalize = None
        if nn_path is not None:
            self.load(path=nn_path)
            self._loaded = True

    def load(self, path: Optional[str]=None):
        if path is None:
            if self._nn_path is None:
                raise Exception("The path variable should be set before loading the model.")
        else:
            self._nn_path = path

        super().load()

        self._loaded = True

        # normalization statistics saved next to the checkpoint by train()
        vecnorm_path = os.path.join(os.path.dirname(self._nn_path), "vecnormalize.pkl")
        if os.path.exists(vecnorm_path):
            _register_selective_vecnormalize_for_unpickling()
            with open(vecnorm_path, "rb") as f:
                self.vec_normalize = pickle.load(f)
            self.vec_normalize.training = False
            self.vec_normalize.norm_reward = False

    def act(self,
            observation: BaseObservation,
            reward: float,
            done: bool=False,
            top_k: int=10,
            safe_max_rho: float=0.95)-> BaseAction:
        donothing = self.action_space({})

        # reconnect a disconnected line when legal: the set_bus action space
        # cannot do it and grid2op never does it automatically
        reconnectable = np.flatnonzero(
            (~observation.line_status) & (observation.time_before_cooldown_line == 0))
        for line_id in reconnectable:
            candidate = self.action_space({"set_line_status": [(int(line_id), 1)]})
            _obs, _rew, _done, _info = observation.simulate(candidate, time_step=1)
            if not _info["exception"]:
                return candidate

        # safe grid: do nothing
        if observation.rho.max() < safe_max_rho:
            return donothing

        gym_obs = self._gym_obs_space.to_gym(observation)
        if self.vec_normalize is not None:
            gym_obs = self.vec_normalize.normalize_obs(gym_obs)
        input = torch.from_numpy(gym_obs).reshape((1, len(gym_obs))).to(self.device)
        distribution = self.nn_model.policy.get_distribution(input)
        logits = distribution.distribution.logits
        act_id = torch.topk(logits, k=top_k)[1].cpu().numpy()[0]
        # return multiple actions from agent top predictions
        rl_action = [self._gym_act_space.from_gym(_act) for _act in act_id]
        # return only one action from agent
        # rl_action = self._gym_act_space.from_gym(act_id[0])

        # candidates: the policy's top actions and the reverts of substations to their
        # reference topology; keep the one (do-nothing included) with the lowest simulated max(rho)
        candidates = rl_action if isinstance(rl_action, list) else [rl_action]

        try:
            candidates.extend(self.action_space.get_back_to_ref_state(observation).get("substation", []))
        except Exception:
            pass

        best_action = donothing
        _obs_dn, _rew_dn, _done_dn, _info_dn = observation.simulate(donothing, time_step=1)
        best_rho = _obs_dn.rho.max() if not _info_dn["exception"] else float("inf")
        for candidate in candidates:
            _obs, _rew, _done, _info = observation.simulate(candidate, time_step=1)
            if _info["exception"]:
                continue
            candidate_rho = _obs.rho.max()
            if candidate_rho < best_rho:
                best_rho = candidate_rho
                best_action = candidate

        return best_action


class FixedBudgetDecayCallback(BaseCallback):
    """Linear decay of the learning rate and/or ent_coef over ``total_budget`` steps.

    Progress is computed from ``model.num_timesteps``, so the schedules continue
    across resumed ``learn()`` calls (SB3's ``progress_remaining`` restarts at
    each call). ``ent_coef`` is set at each rollout (PPO uses it as a float);
    the learning rate through ``model.lr_schedule``.
    """
    def __init__(self, total_budget, lr_initial=None, lr_final=None,
                ent_coef_initial=None, ent_coef_final=None, verbose=0):
        super().__init__(verbose)
        self.total_budget = total_budget
        self.lr_initial = lr_initial
        self.lr_final = lr_final
        self.ent_coef_initial = ent_coef_initial
        self.ent_coef_final = ent_coef_final
        # the schedule is pickled with the model: it must not close over self.model
        self._num_timesteps_box = [0]

    def _on_training_start(self):
        if self.lr_initial is None:
            return
        total_budget = self.total_budget
        lr_initial, lr_final = self.lr_initial, self.lr_final
        num_timesteps_box = self._num_timesteps_box

        def _schedule(_ignored_progress_remaining):
            progress_remaining = max(0.0, 1.0 - num_timesteps_box[0] / total_budget)
            return lr_final + (lr_initial - lr_final) * progress_remaining

        self.model.lr_schedule = _schedule

    def _on_rollout_start(self):
        self._num_timesteps_box[0] = self.model.num_timesteps
        if self.ent_coef_initial is None:
            return
        progress_remaining = max(0.0, 1.0 - self.model.num_timesteps / self.total_budget)
        self.model.ent_coef = self.ent_coef_final + (self.ent_coef_initial - self.ent_coef_final) * progress_remaining

    def _on_step(self):
        return True


def _as_vec_env(env):
    """``env`` as a VecEnv (a 1-env DummyVecEnv around the same instance)."""
    if hasattr(env, "num_envs"):
        return env
    return DummyVecEnv([lambda: env])


# continuous attributes; z-scoring categorical, binary, counter or cyclic ones distorts them
DEFAULT_ATTRS_TO_NORMALIZE = frozenset({"rho", "prod_p", "load_p"})


def compute_normalize_indices(obs_space, attrs_to_normalize=DEFAULT_ATTRS_TO_NORMALIZE):
    """Indices of ``attrs_to_normalize`` in the vector of a ``BoxGymObsSpace``.

    Follows the space's own attribute order (``_attr_to_keep``), which may differ
    from the order given at construction.
    """
    indices = []
    start = 0
    for name in obs_space._attr_to_keep:
        length = len(obs_space._dict_properties[name][0])
        if name in attrs_to_normalize:
            indices.extend(range(start, start + length))
        start += length
    return np.array(indices, dtype=np.int64)


class SelectiveVecNormalize(VecNormalize):
    """VecNormalize applied to ``normalize_indices`` only (statistics kept for all)."""
    def __init__(self, venv, normalize_indices, **kwargs):
        super().__init__(venv, **kwargs)
        self.normalize_indices = np.asarray(normalize_indices, dtype=np.int64)

    def normalize_obs(self, obs):
        if not self.norm_obs:
            return obs
        normed = super().normalize_obs(obs)
        out = np.array(obs, dtype=np.float32, copy=True)
        out[..., self.normalize_indices] = normed[..., self.normalize_indices]
        return out


def _register_selective_vecnormalize_for_unpickling():
    """Let pickle find ``SelectiveVecNormalize`` in files saved by a script run as ``__main__``."""
    main_module = sys.modules.get("__main__")
    if main_module is not None and not hasattr(main_module, "SelectiveVecNormalize"):
        setattr(main_module, "SelectiveVecNormalize", SelectiveVecNormalize)


def _rewrap_with_normalization_stats(source_vec_normalize, venv):
    """New (Selective)VecNormalize around ``venv`` with the observation statistics of ``source_vec_normalize``.

    Built with the constructor: re-pickling a VecNormalize loaded from disk
    (never attached to a venv) fails. Plain VecNormalize for older checkpoints.
    """
    normalize_indices = getattr(source_vec_normalize, "normalize_indices", None)
    if normalize_indices is None:
        fresh = VecNormalize(venv, norm_obs=True, norm_reward=False, training=False)
    else:
        fresh = SelectiveVecNormalize(venv, normalize_indices=normalize_indices,
                                      norm_obs=True, norm_reward=False, training=False)
    fresh.obs_rms = copy.deepcopy(source_vec_normalize.obs_rms)
    return fresh


def train(agent, env, **kwargs):
    load_path = kwargs.get("load_path", None)
    # resume a training with its saved hyperparameters (load_path: fine-tuning)
    resume_path = kwargs.get("resume_path", None)
    save_path = kwargs.get("save_path", None)
    save_freq = kwargs.get("save_freq", None)
    train_steps = kwargs.get("train_steps", int(1e3))
    # fine-tuning hyperparameters (load_path only), gentler to avoid a policy collapse
    fine_tune_lr = kwargs.get("fine_tune_lr", 1e-5)
    fine_tune_ent_coef = kwargs.get("fine_tune_ent_coef", 0.01)
    target_kl = kwargs.get("target_kl", 0.03)
    # rewards not normalized, to keep the weight of the minimal intervention penalty
    norm_obs = kwargs.get("norm_obs", True)
    norm_reward = kwargs.get("norm_reward", False)

    if save_path is None:
        save_path = os.path.join("logs", agent.name)
    else:
        if not os.path.exists(save_path):
            os.makedirs(save_path, exist_ok=True)

    # when resuming or fine-tuning, start from the statistics of the checkpoint
    env = _as_vec_env(env)
    vecnorm_source_path = kwargs.get("vecnormalize_path", None)
    if vecnorm_source_path is None:
        checkpoint_path = resume_path if resume_path is not None else load_path
        if checkpoint_path is not None:
            candidate = os.path.join(os.path.dirname(checkpoint_path), "vecnormalize.pkl")
            if os.path.exists(candidate):
                vecnorm_source_path = candidate
    if vecnorm_source_path is not None:
        _register_selective_vecnormalize_for_unpickling()
        env = VecNormalize.load(vecnorm_source_path, env)
    else:
        env = SelectiveVecNormalize(env, normalize_indices=compute_normalize_indices(env.observation_space),
                                    norm_obs=norm_obs, norm_reward=norm_reward)
    env.training = True

    # PPO.load(path, env=...) rather than set_env(), which requires the same number of envs
    if resume_path is not None and not agent._loaded:
        agent.nn_model = PPO.load(path=resume_path, env=env,
                                  custom_objects={"observation_space": env.observation_space,
                                                  "action_space": env.action_space})
        agent._loaded = True
    elif load_path is not None and not agent._loaded:
        agent.nn_model = PPO.load(path=load_path, env=env,
                                  custom_objects={"observation_space" : env.observation_space,
                                                  "action_space": env.action_space},
                                  learning_rate=fine_tune_lr,
                                  ent_coef=fine_tune_ent_coef,
                                  target_kl=target_kl)
        agent._loaded=True
    elif agent.nn_model.n_envs != env.num_envs and agent._nn_path is not None:
        # already loaded with another number of envs: reload with env=
        agent.nn_model = PPO.load(path=agent._nn_path, env=env,
                                  custom_objects={"observation_space": env.observation_space,
                                                  "action_space": env.action_space},
                                  tensorboard_log=agent.nn_model.tensorboard_log)
    else:
        agent.nn_model.set_env(env)

    # save_freq/eval_freq are in total steps; the callbacks count vectorized steps
    n_envs = env.num_envs

    callbacks = []
    if save_freq is not None:
        callbacks.append(CheckpointCallback(save_freq=max(save_freq // n_envs, 1),
                                            save_path=save_path,
                                            name_prefix=agent.name,
                                            save_vecnormalize=True))

    # keeps the best evaluated checkpoint; without eval_env, evaluates on the training env
    eval_env_kwarg = kwargs.get("eval_env", None)
    if eval_env_kwarg is None:
        eval_env = env
    else:
        eval_env = _as_vec_env(eval_env_kwarg)
        eval_env = SelectiveVecNormalize(eval_env, normalize_indices=compute_normalize_indices(eval_env.observation_space),
                                         norm_obs=norm_obs, norm_reward=False, training=False)
        sync_envs_normalization(env, eval_env)
    # default: ~20 evaluations per run
    eval_freq_requested = kwargs.get("eval_freq", max(train_steps // 20, 500))
    eval_freq = max(eval_freq_requested // n_envs, 1)
    n_eval_episodes = kwargs.get("n_eval_episodes", 5)
    best_model_save_path = os.path.join(save_path, "best_model")
    callbacks.append(EvalCallback(eval_env,
                                  best_model_save_path=best_model_save_path,
                                  eval_freq=eval_freq,
                                  n_eval_episodes=n_eval_episodes,
                                  deterministic=True,
                                  verbose=1))

    # optional decays over total_budget (see FixedBudgetDecayCallback)
    ent_coef_final = kwargs.get("ent_coef_final", None)
    lr_initial = kwargs.get("lr_initial", None)
    if ent_coef_final is not None or lr_initial is not None:
        ent_coef_initial = kwargs.get("ent_coef_initial", agent.nn_model.ent_coef) \
            if ent_coef_final is not None else None
        callbacks.append(FixedBudgetDecayCallback(
            total_budget=kwargs.get("total_budget", train_steps),
            lr_initial=lr_initial,
            lr_final=kwargs.get("lr_final", None),
            ent_coef_initial=ent_coef_initial,
            ent_coef_final=ent_coef_final))

    # Train the model
    agent.nn_model.learn(total_timesteps=train_steps,
                         reset_num_timesteps=False,
                         progress_bar=True,
                         callback=CallbackList(callbacks))
    
    
    # save the model
    agent.nn_model.save(os.path.join(save_path, agent.name))

    # normalization statistics next to the checkpoint, and on the agent for act()
    vecnormalize_path = os.path.join(save_path, "vecnormalize.pkl")
    env.save(vecnormalize_path)
    with open(vecnormalize_path, "rb") as f:
        agent.vec_normalize = pickle.load(f)
    agent.vec_normalize.training = False
    agent.vec_normalize.norm_reward = False

    return agent

def evaluate(agent, env, **kwargs):
    # a new normalization wrapper per call (e.g. normal and shifted envs)
    if agent.vec_normalize is not None:
        env = _rewrap_with_normalization_stats(agent.vec_normalize, _as_vec_env(env))

    mean_reward, _ = evaluate_policy(agent.nn_model,
                                     env,
                                     **kwargs)

    return np.mean(mean_reward), np.std(mean_reward)
