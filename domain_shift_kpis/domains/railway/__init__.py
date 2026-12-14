"""Railway domain, based on Flatland (``envs/railway.yml`` environment).

``make_env_pair``: two :class:`RailwayScenarios` (see :mod:`.envs`); ``make_agent``:
the ECML 2026 starterkit actor-critic fine-tuned with masked PPO (see :mod:`.agents`).
``mean_reward`` is the ECML 2026 normalized score; metrics: ``success_rate``,
``raw_reward``, ``mean_episode_length``.
"""
from .agents import RailwayAgent, baseline_act_many, evaluate, evaluate_policy, make_agent
from .envs import RailwayScenarios, make_env_pair, make_scenarios
from .policy import ActorCritic

__all__ = ["make_env_pair", "make_agent", "make_scenarios", "evaluate", "evaluate_policy",
           "baseline_act_many", "RailwayScenarios", "RailwayAgent", "ActorCritic"]
