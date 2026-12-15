"""Railway domain, based on Flatland (``envs/railway.yml`` environment).

``make_env_pair``: two :class:`RailwayScenarios` (see :mod:`.envs`); ``make_agent``:
the ECML 2026 starterkit actor-critic fine-tuned with masked PPO (see :mod:`.agents`);
``make_baselines``: the ``shortest_path`` and ``do_nothing`` heuristics.
``mean_reward`` is the ECML 2026 normalized score; metrics: ``success_rate``,
``raw_reward``, ``mean_episode_length``.
"""
from .agents import (BaselineAgent, RailwayAgent, baseline_act_many, evaluate, evaluate_policy, make_agent,
                     make_baselines)
from .envs import RailwayScenarios, make_env_pair, make_scenarios
from .policy import ActorCritic

__all__ = ["make_env_pair", "make_agent", "make_baselines", "make_scenarios", "evaluate", "evaluate_policy",
           "baseline_act_many", "BaselineAgent", "RailwayScenarios", "RailwayAgent", "ActorCritic"]
