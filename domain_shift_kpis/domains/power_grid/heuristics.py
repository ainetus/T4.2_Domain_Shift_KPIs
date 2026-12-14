"""Grid2Op gym environment where heuristics play the steps that need no decision.

The agent is only asked to act when the grid is under stress: between two of its
decisions, the environment reconnects lines (when a simulation shows it is safe)
and does nothing while max(rho) stays below ``safe_max_rho``. These are the rules
of ``CustomAgent.act``, applied during training and evaluation alike.
"""
from typing import Optional

import numpy as np
from grid2op.Exceptions import EnvError
from grid2op.gym_compat import GymEnv


class GymEnvWithRecoDN(GymEnv):
    """``GymEnv`` with automatic line reconnection and do-nothing in safe states.

    The reward of a step is the sum of the Grid2Op rewards from the agent's action
    to its next decision (plus, at the first step, those played during ``reset``), so
    that the rewards of an episode sum to its Grid2Op reward. ``episode_reward`` and
    ``episode_steps`` count every Grid2Op step. An episode ended by the heuristics
    during ``reset`` is reported by the next ``step`` (terminated, the action ignored).

    Parameters
    ----------
    safe_max_rho : float
        The agent acts only when max(rho) is at least this value.
    """

    def __init__(self, env_init, safe_max_rho: float = 0.95, **kwargs):
        super().__init__(env_init, with_forecast=True, **kwargs)  # simulate() for reconnections
        self.safe_max_rho = float(safe_max_rho)
        self.episode_reward = 0.0
        self.episode_steps = 0
        self._ended_at_reset = False
        self._reset_reward = 0.0
        self._last_obs = None

    def reset(self, *, seed: Optional[int] = None, options=None):
        gym_obs, info = super().reset(seed=seed, options=options)
        self.episode_reward, self.episode_steps = 0.0, 0
        g2op_obs = self.init_env.get_obs(_do_copy=False)
        g2op_obs, self._reset_reward, done, _ = self._play_heuristics(g2op_obs)
        self._ended_at_reset = done
        self._last_obs = g2op_obs
        return self.observation_space.to_gym(g2op_obs), info

    def step(self, gym_action):
        pending, self._reset_reward = self._reset_reward, 0.0
        if self._ended_at_reset:
            return self.observation_space.to_gym(self._last_obs), pending, True, False, {"grid_steps": 0}
        g2op_obs, reward, done, info = self._g2op_step(self.action_space.from_gym(gym_action))
        reward += pending
        steps = 1
        if not done:
            g2op_obs, extra, done, n = self._play_heuristics(g2op_obs)
            reward += extra
            steps += n
        self._last_obs = g2op_obs
        info = dict(info, grid_steps=steps)
        return self.observation_space.to_gym(g2op_obs), float(reward), bool(done), False, info

    def close(self):
        # copies of this environment share Grid2Op's simulation environment, which
        # refuses to be closed twice when the copies are garbage-collected
        try:
            super().close()
        except EnvError as error:
            if "closed already" not in str(error):
                raise

    def _g2op_step(self, action):
        obs, reward, done, info = self.init_env.step(action)
        self.episode_reward += float(reward)
        self.episode_steps += 1
        return obs, float(reward), done, info

    def _play_heuristics(self, obs):
        """Step with the heuristic actions until the agent must decide or the episode ends."""
        total, steps, done = 0.0, 0, False
        while True:
            action = self.heuristic_action(obs)
            if action is None:
                return obs, total, done, steps
            obs, reward, done, _ = self._g2op_step(action)
            total += reward
            steps += 1
            if done:
                return obs, total, done, steps

    def heuristic_action(self, obs):
        """A safe reconnection, do-nothing in a safe state, or ``None`` to let the agent act."""
        reconnectable = np.flatnonzero((~obs.line_status) & (obs.time_before_cooldown_line == 0))
        current = float(obs.rho.max())
        for line_id in reconnectable:
            action = self.init_env.action_space({"set_line_status": [(int(line_id), 1)]})
            sim_obs, _, sim_done, sim_info = obs.simulate(action, time_step=1)
            if not sim_done and not sim_info["exception"] and sim_obs.rho.max() <= max(current, self.safe_max_rho):
                return action
        if current < self.safe_max_rho:
            return self.init_env.action_space({})
        return None
