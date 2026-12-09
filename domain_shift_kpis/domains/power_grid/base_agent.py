"""Minimal base class of the power grid agents (``CustomAgent``, submissions)."""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union


class BaseAgent(ABC):
    def __init__(self, name):
        super().__init__()
        self.name = name

    @abstractmethod
    def load(self, path: Union[str, Path]):
        pass

    def train(self, **kwargs):
        pass

    def evaluate(self, **kwargs):
        pass
