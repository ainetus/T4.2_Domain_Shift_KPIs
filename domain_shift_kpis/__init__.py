"""Domain shift KPIs for RL agents, generic over the use cases (power grid, railway, ATM).

Self-contained; the former package is archived as ``old/domain_shift_kpis_bkp``.
See ``README.md`` in this folder.
"""
__version__ = "0.1.0.dev0"

from .core import AgentInterface, DomainShiftKPI, EnvPair, EvalResult, FunctionalAgent
from .kpis import KPIS, DsAdaptation, DsAdaptationTime, DsForgettingRate, DsGeneralizationGap, get_kpi

__all__ = ["AgentInterface", "DomainShiftKPI", "EnvPair", "EvalResult", "FunctionalAgent",
           "KPIS", "DsAdaptation", "DsAdaptationTime", "DsForgettingRate", "DsGeneralizationGap",
           "get_kpi"]
