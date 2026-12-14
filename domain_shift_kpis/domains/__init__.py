"""Domains: modules exposing::

    make_env_pair(**env_kwargs) -> EnvPair
    make_agent(env_pair, train_kwargs=None, eval_kwargs=None, **agent_kwargs) -> AgentInterface

Imported lazily (the core needs no simulator); any module with this contract can
be given as a dotted path.
"""
import importlib
from types import ModuleType

DOMAINS = {
    "power_grid": f"{__name__}.power_grid",
    "railway": f"{__name__}.railway",
    "atm": f"{__name__}.atm",
}


def get_domain(name: str) -> ModuleType:
    """Domain module from its name (``power_grid``, ``railway``, ``atm``) or dotted path."""
    module = importlib.import_module(DOMAINS.get(name, name))
    for function in ("make_env_pair", "make_agent"):
        if not callable(getattr(module, function, None)):
            raise AttributeError(f"Domain module '{module.__name__}' does not define {function}()")
    return module


__all__ = ["DOMAINS", "get_domain"]
