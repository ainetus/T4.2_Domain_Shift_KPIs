"""Masked PPO for the starterkit ``ActorCritic``, one network shared by all trains.

A transition is stored only when the train must act and has more than one valid
action; its reward accumulates until the train's next decision (semi-MDP): the env
reward / ``max_episode_steps``, plus optional progress shaping and arrival bonus.
The rollout persists across :meth:`PPOTrainer.train` calls, so fine-tuning by
chunks continues the current episode.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.distributions import Categorical

from .policy import ActorCritic, arrived

logger = logging.getLogger(__name__)

DISTANCE_FEATURE = 30
SERVED_FEATURE = 34
DONE_FEATURE = 6


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 256
    #: environment steps between two PPO updates
    rollout_steps: int = 512
    #: weight of the decrease of the normalised distance to the next waypoint
    progress_coef: float = 1.0
    #: reward given to a train when it reaches its target
    arrival_bonus: float = 1.0
    #: multiplies the environment reward, after its scaling by 1 / max_episode_steps
    env_reward_coef: float = 1.0

    @classmethod
    def from_kwargs(cls, **kwargs) -> "PPOConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(kwargs) - names
        if unknown:
            raise TypeError(f"Unknown PPO parameters {sorted(unknown)}; available: {sorted(names)}")
        return cls(**kwargs)


class _Pending:
    """Decision of a train whose reward is still being accumulated."""
    __slots__ = ("obs", "action", "logp", "value", "reward")

    def __init__(self, obs, action, logp, value):
        self.obs, self.action, self.logp, self.value = obs, action, logp, value
        self.reward = 0.0


class PPOTrainer:
    """Trains an :class:`ActorCritic` on the scenarios of a :class:`RailwayScenarios`."""

    def __init__(self, policy: ActorCritic, config: Optional[PPOConfig] = None, seed: int = 0):
        self.policy = policy
        self.config = config or PPOConfig()
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=self.config.learning_rate, eps=1e-5)
        # Categorical.sample takes no generator: action sampling is seeded by torch.manual_seed
        torch.manual_seed(seed)
        self.generator = torch.Generator().manual_seed(seed)
        self.np_random = np.random.default_rng(seed)
        self.stats: Dict[str, float] = {}
        self.total_steps = 0
        self.reset_rollout()

    # ------------------------------------------------------------------
    # Rollout state
    # ------------------------------------------------------------------

    def reset_rollout(self) -> None:
        """Forget the current episode, e.g. after the policy was reloaded."""
        self._scenarios = None
        self._env = None
        self._obs: Dict[int, np.ndarray] = {}
        self._pending: Dict[int, _Pending] = {}
        self._chains: Dict[int, list] = {}
        self._closed: List[list] = []
        self._buffer_steps = 0

    def reset_optimizer(self) -> None:
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.config.learning_rate, eps=1e-5)

    def _new_episode(self) -> None:
        self._env, self._obs = self._scenarios.sample_train()
        self._pending, self._chains = {}, {h: [] for h in self._env.get_agent_handles()}

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, scenarios, steps: int) -> Dict[str, float]:
        """Run ``steps`` environment steps on ``scenarios`` and update the policy every ``rollout_steps``."""
        if scenarios is not self._scenarios:
            self.reset_rollout()
            self._scenarios = scenarios
        if self._env is None:
            self._new_episode()
        episodes, arrivals, trains = 0, 0, 0
        for _ in range(int(steps)):
            done = self._env_step()
            self._buffer_steps += 1
            self.total_steps += 1
            if done:
                episodes += 1
                arrivals += sum(arrived(a) for a in self._env.agents)
                trains += self._env.get_num_agents()
                self._new_episode()
            if self._buffer_steps >= self.config.rollout_steps:
                self._update()
        if self._buffer_steps > 0:
            self._update()
        self.stats.update(train_episodes=episodes,
                          train_success_rate=arrivals / trains if trains else float("nan"))
        return dict(self.stats)

    def _shaping(self, prev_obs: np.ndarray, obs: np.ndarray) -> float:
        """Progress towards the next waypoint between two observations of a train."""
        if self.config.progress_coef == 0.0:
            return 0.0
        if obs[DONE_FEATURE] == 1 or obs[SERVED_FEATURE] != prev_obs[SERVED_FEATURE]:
            # arrived, or reached a waypoint: the distance now refers to the next stop
            progress = prev_obs[DISTANCE_FEATURE]
        else:
            progress = prev_obs[DISTANCE_FEATURE] - obs[DISTANCE_FEATURE]
        return self.config.progress_coef * float(progress)

    @torch.no_grad()
    def _env_step(self) -> bool:
        env, cfg = self._env, self.config
        handles = list(env.get_agent_handles())
        obs_batch = np.stack([np.asarray(self._obs[h], dtype=np.float32) for h in handles])
        logits, values = self.policy.masked_forward(torch.as_tensor(obs_batch))
        dist = Categorical(logits=logits)
        actions = dist.sample()
        logps = dist.log_prob(actions)

        required = self._action_required(env, handles)
        mask = obs_batch[:, self.policy.obs_size: self.policy.obs_size + self.policy.n_actions] > 0.5
        n_valid = mask.sum(axis=1)

        for i, h in enumerate(handles):
            if required[h] and n_valid[i] > 1:
                # a new decision closes the previous one of this train
                self._close(h, next_value=float(values[i]), terminal=False, next_obs=obs_batch[i])
                self._pending[h] = _Pending(obs_batch[i], int(actions[i]), float(logps[i]), float(values[i]))

        action_dict = {h: int(actions[i]) for i, h in enumerate(handles)}
        next_obs, rewards, dones, _ = env.step(action_dict)
        max_steps = max(1, env._max_episode_steps)
        for h in handles:
            if h in self._pending:
                self._pending[h].reward += cfg.env_reward_coef * float(rewards.get(h, 0.0)) / max_steps
        self._obs = next_obs

        episode_done = bool(dones["__all__"])
        for i, h in enumerate(handles):
            has_arrived = arrived(env.agents[h])
            if h in self._pending and (has_arrived and dones.get(h, False) or episode_done):
                if has_arrived:
                    self._pending[h].reward += cfg.arrival_bonus
                self._close(h, next_value=0.0, terminal=True, next_obs=np.asarray(next_obs[h], dtype=np.float32))
        if episode_done:
            for h in handles:
                if self._chains.get(h):
                    self._closed.append(self._chains[h])
                self._chains[h] = []
        return episode_done

    @staticmethod
    def _action_required(env, handles) -> Dict[int, bool]:
        info = env.get_info_dict() if hasattr(env, "get_info_dict") else {}
        required = info.get("action_required")
        if required is None:
            return {h: True for h in handles}
        return {h: bool(required.get(h, True)) for h in handles}

    def _close(self, handle: int, next_value: float, terminal: bool, next_obs: np.ndarray) -> None:
        pending = self._pending.pop(handle, None)
        if pending is None:
            return
        pending.reward += self._shaping(pending.obs, next_obs)
        self._chains.setdefault(handle, []).append(
            (pending.obs, pending.action, pending.logp, pending.value, pending.reward, next_value, terminal))
        if terminal:
            self._closed.append(self._chains[handle])
            self._chains[handle] = []

    def _truncate_open_chains(self) -> List[list]:
        """Chains still open at update time, bootstrapped with the value of their last decision.

        The pending decisions keep accumulating reward and are trained on at the next update.
        """
        chains = []
        for h, chain in self._chains.items():
            if chain:
                chains.append(chain)
                self._chains[h] = []
        return chains

    def _update(self) -> None:
        chains = self._closed + self._truncate_open_chains()
        self._closed = []
        self._buffer_steps = 0
        if not chains:
            return
        cfg = self.config
        obs, actions, logps, values, advantages = [], [], [], [], []
        for chain in chains:
            adv = 0.0
            chain_adv = [0.0] * len(chain)
            for t in reversed(range(len(chain))):
                _, _, _, value, reward, next_value, terminal = chain[t]
                delta = reward + cfg.gamma * next_value * (1.0 - terminal) - value
                adv = delta + cfg.gamma * cfg.gae_lambda * (1.0 - terminal) * adv
                chain_adv[t] = adv
            for (o, a, lp, v, *_), ad in zip(chain, chain_adv):
                obs.append(o), actions.append(a), logps.append(lp), values.append(v), advantages.append(ad)

        obs = torch.as_tensor(np.stack(obs))
        actions = torch.as_tensor(actions, dtype=torch.long)
        old_logps = torch.as_tensor(logps, dtype=torch.float32)
        old_values = torch.as_tensor(values, dtype=torch.float32)
        advantages = torch.as_tensor(advantages, dtype=torch.float32)
        returns = advantages + old_values

        n = len(actions)
        clip_fracs, pg_losses, v_losses, entropies = [], [], [], []
        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(n, generator=self.generator)
            for start in range(0, n, cfg.minibatch_size):
                idx = perm[start:start + cfg.minibatch_size]
                logits, new_values = self.policy.masked_forward(obs[idx])
                dist = Categorical(logits=logits)
                new_logps = dist.log_prob(actions[idx])
                ratio = (new_logps - old_logps[idx]).exp()
                adv = advantages[idx]
                if len(idx) > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                pg_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
                v_loss = 0.5 * (new_values - returns[idx]).pow(2).mean()
                entropy = dist.entropy().mean()
                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                clip_fracs.append(float(((ratio - 1).abs() > cfg.clip_coef).float().mean()))
                pg_losses.append(float(pg_loss)), v_losses.append(float(v_loss)), entropies.append(float(entropy))
        self.stats = {"transitions": n, "pg_loss": float(np.mean(pg_losses)), "v_loss": float(np.mean(v_losses)),
                      "entropy": float(np.mean(entropies)), "clip_frac": float(np.mean(clip_fracs)),
                      "mean_return": float(returns.mean())}
        logger.debug("PPO update: %s", self.stats)

    def state(self) -> dict:
        return {"config": asdict(self.config), "total_steps": self.total_steps}
