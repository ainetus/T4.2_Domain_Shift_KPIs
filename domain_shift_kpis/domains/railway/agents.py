"""Railway agents: the ECML 2026 starterkit actor-critic, fine-tuned with masked PPO.

:func:`evaluate` replays the held-out scenarios greedily:

- ``mean_reward``: official normalized score (``DefaultRewards.normalize``, in [0, 1]);
- ``metrics``: ``success_rate`` (trains at their target), ``raw_reward`` (sum of
  ``ECML2026Rewards``, <= 0), ``mean_episode_length``.
"""
from __future__ import annotations

import importlib
import logging
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
import torch

from ...core.agent import AgentInterface
from ...core.env import EnvPair
from ...core.results import EvalResult
from .envs import RailwayScenarios
from .policy import ActorCritic, arrived
from .ppo import PPOConfig, PPOTrainer

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Rollouts
# ----------------------------------------------------------------------

def run_episode(env, obs: Dict, act_many: Callable, max_steps: Optional[int] = None) -> Dict[str, float]:
    """Run one episode with ``act_many(env, handles, obs_list) -> {handle: action}``."""
    handles = list(env.get_agent_handles())
    totals = {h: 0.0 for h in handles}
    steps = 0
    limit = max_steps or env._max_episode_steps
    done = False
    while not done and steps < limit:
        actions = act_many(env, handles, [obs[h] for h in handles])
        obs, rewards, dones, _ = env.step(actions)
        for h in handles:
            totals[h] += float(rewards.get(h, 0.0))
        steps += 1
        done = bool(dones["__all__"])
    n = len(handles)
    per_train = [totals[h] for h in handles]
    normalized = env.rewards.normalize(*per_train, num_agents=n, max_episode_steps=env._max_episode_steps)
    n_arrived = sum(arrived(agent) for agent in env.agents)
    return {"normalized_reward": float(normalized), "success_rate": n_arrived / n if n else 0.0,
            "raw_reward": float(sum(per_train)), "length": steps, "n_agents": n}


def evaluate_policy(act_many_factory: Callable[[], Callable], scenarios: RailwayScenarios) -> EvalResult:
    """Evaluate a policy on the evaluation scenarios of ``scenarios``.

    ``act_many_factory`` returns a fresh ``act_many`` callable per episode, so that
    policies with per-episode state (e.g. ``ShortestPathPolicy``) start clean.
    """
    episodes = [run_episode(env, obs, act_many_factory()) for _, env, obs in scenarios.eval_episodes()]
    return EvalResult.from_episodes(
        [e["normalized_reward"] for e in episodes],
        [e["length"] for e in episodes],
        success_rate=float(np.mean([e["success_rate"] for e in episodes])),
        raw_reward=float(np.mean([e["raw_reward"] for e in episodes])),
        mean_episode_length=float(np.mean([e["length"] for e in episodes])),
        mean_n_agents=float(np.mean([e["n_agents"] for e in episodes])),
    )


def evaluate(agent: "RailwayAgent", env: RailwayScenarios, **kwargs) -> EvalResult:
    """Greedy evaluation of a :class:`RailwayAgent` (``eval_fn`` of the domain)."""
    policy = agent.policy if isinstance(agent, RailwayAgent) else agent
    policy.eval()
    return evaluate_policy(lambda: (lambda _env, handles, obs: policy.act_many(handles, obs)), env)


def baseline_act_many(name: str) -> Callable[[], Callable]:
    """``act_many`` factories of the heuristic baselines: ``shortest_path`` and ``do_nothing``."""
    if name == "do_nothing":
        return lambda: (lambda env, handles, obs: {h: 0 for h in handles})
    if name == "shortest_path":
        from flatland.envs.rail_env_policies import ShortestPathPolicy

        def factory():
            policy = ShortestPathPolicy()  # caches paths per train: one per episode
            return lambda env, handles, obs: {h: int(getattr(a, "value", a)) for h, a in
                                              policy.act_many(handles, [env] * len(handles)).items()}
        return factory
    raise ValueError(f"Unknown baseline '{name}'; available baselines: shortest_path, do_nothing")


class BaselineAgent(AgentInterface):
    """A heuristic baseline (see :func:`baseline_act_many`) as an agent that can only be evaluated."""

    def __init__(self, name: str):
        self.name = name
        self.act_many_factory = baseline_act_many(name)

    def train(self, env: RailwayScenarios, steps: int) -> None:
        raise NotImplementedError(f"The '{self.name}' baseline is not trainable")

    def evaluate(self, env: RailwayScenarios) -> EvalResult:
        return evaluate_policy(self.act_many_factory, env)


def make_baselines(env_pair: EnvPair,
                   names: Sequence[str] = ("shortest_path", "do_nothing"),
                   eval_kwargs: Optional[dict] = None) -> Dict[str, AgentInterface]:
    """Baselines of the KPIs that compare the agent with them (e.g. the generalization gap).

    Parameters
    ----------
    names : sequence of str
        ``shortest_path`` (no conflict handling) and/or ``do_nothing`` (no train departs).
    eval_kwargs : dict, optional
        Unused: the baselines are evaluated on the evaluation scenarios of each domain, like the agent.
    """
    return {name: BaselineAgent(name) for name in names}


# ----------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------

class RailwayAgent(AgentInterface):
    """Starterkit :class:`ActorCritic` trained with :class:`PPOTrainer`; ``load`` also resets the trainer."""

    def __init__(self, policy: Optional[ActorCritic] = None, ppo: Optional[dict] = None, seed: int = 0):
        self.policy = policy or ActorCritic()
        self.ppo_config = PPOConfig.from_kwargs(**(ppo or {}))
        self.seed = seed
        self.trainer = PPOTrainer(self.policy, self.ppo_config, seed=seed)

    def load(self, path: str) -> None:
        self.policy.load(path)
        self.trainer = PPOTrainer(self.policy, self.ppo_config, seed=self.seed)

    def save(self, path: str) -> None:
        self.policy.save(path, extra={"ppo": self.trainer.state()})

    def train(self, env: RailwayScenarios, steps: int) -> None:
        self.policy.train()
        stats = self.trainer.train(env, steps)
        logger.info("PPO on '%s': %d steps, %s", getattr(env, "name", env), steps,
                    {k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()})

    def evaluate(self, env: RailwayScenarios) -> EvalResult:
        return evaluate(self, env)


def make_agent(env_pair: EnvPair,
               module: Optional[str] = None,
               checkpoint: Optional[str] = None,
               policy_kwargs: Optional[dict] = None,
               seed: int = 0,
               train_kwargs: Optional[dict] = None,
               eval_kwargs: Optional[dict] = None) -> AgentInterface:
    """Build a railway agent.

    Parameters
    ----------
    env_pair : EnvPair
        Output of :func:`make_env_pair`.
    module : str, optional
        Submission module with ``make_agent(env_pair)``, ``train`` and ``evaluate``.
    checkpoint : str, optional
        Initial weights; ``"starterkit"`` for the starterkit checkpoint.
    policy_kwargs : dict, optional
        Arguments of :class:`ActorCritic` (``hidden_size``, ``num_hidden_layers``).
    train_kwargs : dict, optional
        PPO parameters (see :class:`PPOConfig`).
    eval_kwargs : dict, optional
        Unused by the default agent.
    """
    if module is not None:
        from ...core.agent import FunctionalAgent
        submission = importlib.import_module(module)
        return FunctionalAgent(submission.make_agent(env_pair), submission.train, submission.evaluate,
                               train_kwargs=train_kwargs, eval_kwargs=eval_kwargs)
    if checkpoint == "starterkit":
        from .envs import ASSETS
        checkpoint = str(ASSETS / "starterkit_checkpoint.pt")
    torch.manual_seed(seed)  # initial weights
    policy = ActorCritic(**(policy_kwargs or {}))
    if checkpoint:
        policy.load(checkpoint)
    return RailwayAgent(policy, ppo=train_kwargs, seed=seed)
