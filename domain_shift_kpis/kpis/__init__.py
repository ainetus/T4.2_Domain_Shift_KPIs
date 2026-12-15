"""The domain shift KPIs, one sub-package per KPI."""
from typing import Dict, Type

from ..core.kpi_base import DomainShiftKPI
from .adaptation import DsAdaptation, DsAdaptationTime
from .forgetting_rate import DsForgettingRate
from .generalization_gap import DsGeneralizationGap

KPIS: Dict[str, Type[DomainShiftKPI]] = {
    DsAdaptation.name: DsAdaptation,
    DsForgettingRate.name: DsForgettingRate,
    DsGeneralizationGap.name: DsGeneralizationGap,
}

#: former KPI names, still accepted by get_kpi
ALIASES: Dict[str, str] = {
    "adaptation_time": DsAdaptation.name,
}


def get_kpi(name: str) -> Type[DomainShiftKPI]:
    """KPI class from its name, e.g. ``"adaptation"``."""
    name = ALIASES.get(name, name)
    if name not in KPIS:
        raise KeyError(f"Unknown KPI '{name}'; available KPIs: {sorted(KPIS)}")
    return KPIS[name]


__all__ = ["KPIS", "ALIASES", "get_kpi", "DsAdaptation", "DsAdaptationTime", "DsForgettingRate",
           "DsGeneralizationGap"]
