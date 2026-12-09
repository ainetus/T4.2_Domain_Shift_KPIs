"""Railway agent for the domain shift experiment (scripts/railway/run_domain_shift.py).

Copy this file and replace the default agent (the ECML 2026 starterkit actor-critic,
fine-tuned with masked PPO) by yours, keeping the three functions and their signatures:

- ``make_agent(env_pair)``: build the agent. If ``--model-path`` is given, the agent
  must have ``load(path)``: the experiment reloads it before each KPI.
- ``train(agent, env, train_steps, **kwargs)``: continue training on ``env`` for
  ``train_steps`` environment steps (the fine-tuning on the shifted distribution).
- ``act_many(agent, rail_env, handles, observations)``: the actions of all trains at one
  step. ``evaluate`` uses it to compute the official ECML 2026 score; keep ``evaluate``
  as is, so that every agent is scored the same way.

``env`` is a ``RailwayScenarios`` (domain_shift_kpis/domains/railway/envs.py):
``env.sample_train()`` returns ``(rail_env, observations)``, a new training scenario
(a reset Flatland ``RailEnv``). The evaluation scenarios are held out from training.
``observations`` come from ``FastTreeObsBuilder``; an agent with its own observations
can compute them from ``rail_env``.
"""
from domain_shift_kpis.domains.railway import ActorCritic, RailwayAgent, evaluate_policy
from domain_shift_kpis.domains.railway.envs import ASSETS
from domain_shift_kpis.domains.railway.ppo import PPOConfig, PPOTrainer


def make_agent(env_pair):
    """Default: the ECML 2026 starterkit actor-critic."""
    policy = ActorCritic()
    policy.load(str(ASSETS / "starterkit_checkpoint.pt"))
    return RailwayAgent(policy, seed=0)


def train(agent, env, train_steps, **kwargs):
    """Default: masked PPO; ``kwargs`` are the [train] parameters of the configuration (PPOConfig)."""
    if kwargs and not getattr(agent, "_configured", False):
        agent.ppo_config = PPOConfig.from_kwargs(**kwargs)
        agent.trainer = PPOTrainer(agent.policy, agent.ppo_config, seed=agent.seed)
        agent._configured = True
    agent.train(env, train_steps)
    return agent


def act_many(agent, rail_env, handles, observations):
    """Default: greedy actions of the actor-critic, ``{handle: action}``."""
    return agent.policy.act_many(handles, observations)


def evaluate(agent, env, **kwargs):
    """Official ECML 2026 normalized score on the held-out scenarios of ``env`` (keep as is)."""
    if hasattr(agent, "policy"):
        agent.policy.eval()
    return evaluate_policy(lambda: (lambda rail_env, handles, obs: act_many(agent, rail_env, handles, obs)), env)
