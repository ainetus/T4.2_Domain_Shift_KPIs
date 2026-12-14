"""Simulator-free environments and agents for the tests."""
import numpy as np
from gymnasium import spaces

from domain_shift_kpis.core.agent import AgentInterface
from domain_shift_kpis.core.results import EvalResult


class FakeEnv:
    """Only carries a name and the spaces checked by the KPIs."""
    def __init__(self, name, n_obs=3, n_actions=2):
        self.name = name
        self.observation_space = spaces.Box(low=0., high=1., shape=(n_obs,), dtype=np.float32)
        self.action_space = spaces.Discrete(n_actions)


class ScriptedAgent(AgentInterface):
    """Agent whose performance on each environment is a function of the steps trained.

    ``performance`` maps an environment name to ``f(trained_steps) -> mean reward``.
    """
    def __init__(self, performance):
        self.performance = performance
        self.trained_steps = 0
        self.train_calls = []
        self.loaded_from = []

    def load(self, path):
        self.loaded_from.append(path)
        self.trained_steps = 0

    def train(self, env, steps):
        self.train_calls.append((env.name, steps))
        self.trained_steps += steps

    def evaluate(self, env):
        return EvalResult(mean_reward=float(self.performance[env.name](self.trained_steps)), std_reward=1.)
